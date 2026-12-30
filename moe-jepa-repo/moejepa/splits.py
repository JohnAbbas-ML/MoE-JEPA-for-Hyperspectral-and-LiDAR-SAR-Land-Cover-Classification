"""Train/val/test split generation (70/15/15) and the on-disk split-coordinate format."""
import gzip
import io
import os

import numpy as np
from sklearn.model_selection import train_test_split

BLOCK = {'Augsburg': 32, 'Houston2013': 24, 'Trento': 20}
PATCH = 11
SPLIT_NAMES = ('train', 'val', 'test')


def random_split(y, seed):
    """Stratified random pixel split. Input windows of different splits overlap."""
    idx = np.arange(len(y))
    tr, rest = train_test_split(idx, test_size=0.30, stratify=y, random_state=seed)
    va, te = train_test_split(rest, test_size=0.50, stratify=y[rest], random_state=seed)
    return tr, va, te


def disjoint_split(shape, ys, xs, y, seed, P, bs, ratios=(0.70, 0.15, 0.15), tries=100, refine=4000):
    """Spatially disjoint split. The image is cut into bs x bs blocks and whole blocks are assigned to
    train/val/test. A labelled pixel is kept only if its P x P window lies inside blocks of one split, so no
    input pixel is shared between splits. Block assignments are chosen (random restarts + hill climbing) to
    approach the target ratios and per-class coverage; only labels and positions are used, never features."""
    H, W = shape
    nc = int(y.max()) + 1
    r = P // 2
    if bs < P:
        raise ValueError('block size must be at least the patch size (the 4-corner test relies on it)')
    nby, nbx = -(-H // bs), -(-W // bs)
    nb = nby * nbx
    rng = np.random.RandomState(seed)
    cy = [np.clip(ys + d, 0, H - 1) // bs for d in (-r, r)]
    cx = [np.clip(xs + d, 0, W - 1) // bs for d in (-r, r)]
    corners = np.stack([a * nbx + b for a in cy for b in cx], 1)
    own = (ys // bs) * nbx + (xs // bs)
    ratios = np.asarray(ratios)

    def evaluate(asg):
        sp = asg[own]
        keep = (asg[corners] == sp[:, None]).all(1)
        cnt = np.stack([np.bincount(y[keep & (sp == s)], minlength=nc) for s in range(3)]).astype(float)
        tot = cnt.sum(1)
        if tot.min() == 0:
            return 1e9, keep, sp
        cls_frac = cnt / np.maximum(cnt.sum(0, keepdims=True), 1)
        score = np.abs(tot / tot.sum() - ratios).sum() + np.abs(cls_frac - ratios[:, None]).mean() \
            + (12.0 * (cnt[0] < 20).sum() + 4.0 * (cnt[1] < 8).sum() + 4.0 * (cnt[2] < 8).sum()) / nc
        return score, keep, sp

    cand = None
    for _ in range(tries):
        asg = rng.choice(3, size=nb, p=ratios)
        sc = evaluate(asg)
        if cand is None or sc[0] < cand[0]:
            cand = (sc[0], asg, sc[1], sc[2])
    cur, asg = cand[0], cand[1].copy()
    occupied = np.unique(own)
    for _ in range(refine):
        b = rng.choice(occupied)
        old = asg[b]
        asg[b] = rng.choice([k for k in range(3) if k != old])
        sc = evaluate(asg)
        if sc[0] < cur:
            cur = sc[0]
            cand = (sc[0], asg.copy(), sc[1], sc[2])
        else:
            asg[b] = old
    _, _, keep, sp = cand
    return tuple(np.nonzero(keep & (sp == s))[0] for s in range(3))


def make_split(protocol, dataset, lab, seed, P=PATCH):
    """lab: H x W ground truth, 0 = unlabelled. Returns index arrays (tr, va, te) into the labelled
    pixels taken in row-major order, plus their coordinates."""
    ys, xs = np.nonzero(lab > 0)
    y = lab[ys, xs] - 1
    if protocol == 'random':
        tr, va, te = random_split(y, seed)
    elif protocol == 'disjoint':
        tr, va, te = disjoint_split(lab.shape, ys, xs, y, seed, P, BLOCK[dataset])
    else:
        raise ValueError(protocol)
    return (tr, va, te), ys, xs


def split_path(root, protocol, dataset, seed):
    return os.path.join(root, protocol, dataset, f'seed{seed}.csv.gz')


def save_split(path, idx, ys, xs):
    """CSV with one row per labelled pixel: row,col (0-based), split in {train,val,test,discarded}."""
    name = np.full(len(ys), 'discarded', dtype=object)
    for n, i in zip(SPLIT_NAMES, idx):
        name[i] = n
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'wb') as f, gzip.GzipFile(filename='', mode='wb', fileobj=f, mtime=0) as gz:
        with io.TextIOWrapper(gz, newline='\n') as t:   # mtime=0: byte-identical on regeneration
            t.write('row,col,split\n')
            t.writelines(f'{r},{c},{n}\n' for r, c, n in zip(ys, xs, name))


def load_split(path):
    a = np.loadtxt(path, delimiter=',', skiprows=1, dtype=str)
    return a[:, 0].astype(int), a[:, 1].astype(int), a[:, 2]
