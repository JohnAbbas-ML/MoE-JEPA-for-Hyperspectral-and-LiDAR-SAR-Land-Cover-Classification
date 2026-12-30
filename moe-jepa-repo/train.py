#!/usr/bin/env python
"""Train and evaluate MoE-JEPA for one (protocol, dataset, seed).

The checkpoint is selected on validation accuracy; the test set is evaluated once, after training.
"""
import argparse
import copy
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from moejepa.data import prepare, Sampler, augment
from moejepa.metrics import compute_metrics
from moejepa.model import MoEJEPA

# epochs, batch size, learning rate, early-stopping patience, LR-plateau patience
DEFAULTS = {'Augsburg': (40, 512, 2e-3, 8, 3), 'Trento': (80, 256, 1.5e-3, 12, 4),
            'Houston2013': (100, 128, 1e-3, 15, 5)}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--dataset', required=True, choices=sorted(DEFAULTS))
    ap.add_argument('--split', default='disjoint', choices=['random', 'disjoint'])
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--data_root', default=None, help='default: $MOEJEPA_DATA or ./data')
    ap.add_argument('--out', default='runs')
    ap.add_argument('--epochs', type=int)
    ap.add_argument('--bs', type=int)
    ap.add_argument('--lr', type=float)
    ap.add_argument('--wd', type=float, default=0.05)
    ap.add_argument('--jepa_w', type=float, default=1.0, help='latent-prediction weight (0 disables it)')
    a = ap.parse_args()
    epochs, bs, lr0, patience, lr_patience = DEFAULTS[a.dataset]
    epochs, bs, lr0 = a.epochs or epochs, a.bs or bs, a.lr or lr0

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    torch.cuda.manual_seed_all(a.seed)
    dev = torch.device('cuda:0')
    run = os.path.join(a.out, a.split, a.dataset, f'seed{a.seed}')
    os.makedirs(run, exist_ok=True)

    D = prepare(a.dataset, a.seed, split=a.split, device=dev, root=a.data_root)
    S = Sampler(D)
    tr, va, te = D['tr'], D['va'], D['te']
    model = MoEJEPA(D['ch'], D['cx'], D['nc'], dim=64, P=D['P']).to(dev)
    target = None
    if a.jepa_w > 0:
        target = copy.deepcopy(model).eval()
        for p in target.parameters():
            p.requires_grad_(False)
    nparams = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'train/val/test = {len(tr)}/{len(va)}/{len(te)} | params {nparams / 1e6:.3f}M', flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=lr0, weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, 'max', factor=0.5, patience=lr_patience,
                                                       min_lr=1e-5)
    scaler = torch.amp.GradScaler()
    spe = max(1, len(tr) // bs)
    total_steps = epochs * spe
    step = 0

    @torch.no_grad()
    def evaluate(idx):
        model.eval()
        logits = []
        for i in range(0, len(idx), 1024):
            h, x, _ = S.get(idx[i:i + 1024])
            with torch.autocast('cuda', dtype=torch.float16):
                logits.append(model(h, x)[0].float())
        logits = torch.cat(logits)
        y = D['y'][idx]
        return logits, F.cross_entropy(logits, y).item(), (logits.argmax(1) == y).float().mean().item() * 100

    hist = []
    best = dict(acc=-1, loss=1e9, ep=0)
    bad = 0
    ckpt = os.path.join(run, 'best.pt')
    start = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        perm = tr[torch.randperm(len(tr), device=dev)]
        m = dict(loss=0., ce=0., jepa=0., acc=0.)
        lam = a.jepa_w * min(1.0, ep / 10)          # linear warm-up of the latent-prediction weight
        for i in range(spe):
            h, x, y = S.get(perm[i * bs:(i + 1) * bs])
            h, x = augment(h, x)
            with torch.autocast('cuda', dtype=torch.float16):
                logits, _ = model(h, x)
                ce = F.cross_entropy(logits.float(), y, label_smoothing=0.1)
                loss = ce + 0.01 * model.aux_loss()  # expert load balancing
                jl = torch.zeros((), device=dev)
                if target is not None:
                    jl = model.jepa_loss(h, x, target)
                    loss = loss + lam * jl
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            mom = 1 - (1 - 0.99) * (np.cos(np.pi * step / total_steps) + 1) / 2   # EMA 0.99 -> 1.0
            step += 1
            if target is not None:
                with torch.no_grad():
                    for pt, po in zip(target.parameters(), model.parameters()):
                        pt.mul_(mom).add_(po.detach(), alpha=1 - mom)
                    for bt, bo in zip(target.buffers(), model.buffers()):
                        bt.copy_(bo)
            m['loss'] += loss.item()
            m['ce'] += ce.item()
            m['jepa'] += jl.item()
            m['acc'] += (logits.argmax(1) == y).float().mean().item() * 100
        m = {k: v / spe for k, v in m.items()}
        _, vl, vacc = evaluate(va)
        lr = opt.param_groups[0]['lr']
        sched.step(vacc)
        if vacc > best['acc'] or (vacc == best['acc'] and vl < best['loss']):
            best = dict(acc=vacc, loss=vl, ep=ep)
            bad = 0
            torch.save(model.state_dict(), ckpt)
        else:
            bad += 1
        hist.append(dict(epoch=ep, lr=lr, train_loss=m['loss'], train_ce=m['ce'], train_jepa=m['jepa'],
                         train_acc=m['acc'], val_loss=vl, val_acc=vacc))
        print(f"ep {ep:03d} lr {lr:.1e} | train ce {m['ce']:.3f} jepa {m['jepa']:.3f} acc {m['acc']:.2f} "
              f"| val loss {vl:.4f} acc {vacc:.2f} | best {best['acc']:.2f}@{best['ep']}", flush=True)
        if bad >= patience:
            break
    train_time = time.time() - start

    model.load_state_dict(torch.load(ckpt, map_location=dev))
    logits, _, _ = evaluate(te)
    res = compute_metrics(D['y'][te].cpu().numpy(), logits.argmax(1).cpu().numpy(), D['nc'])
    res.update(split=a.split, dataset=a.dataset, seed=a.seed, jepa_w=a.jepa_w, params=nparams,
               n_train=len(tr), n_val=len(va), n_test=len(te), best_epoch=best['ep'],
               best_val_acc=best['acc'], epochs_run=len(hist), train_time_s=train_time, class_names=D['names'])
    with open(os.path.join(run, 'metrics.json'), 'w') as f:
        json.dump(res, f)
    with open(os.path.join(run, 'history.json'), 'w') as f:
        json.dump(hist, f)
    print(f"TEST OA {res['OA']:.2f} AA {res['AA']:.2f} Kappa {res['Kappa']:.2f} | {train_time / 60:.1f} min")


if __name__ == '__main__':
    main()
