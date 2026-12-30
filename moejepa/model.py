"""MoE-JEPA network.

A compact transformer over the P x P tokens of a multimodal patch. Each block's feed-forward layer is a
set of E experts; a router sees [token ; context summary] and keeps the top-k experts per token. The online
encoder is trained for classification and, jointly, to predict the EMA target encoder's latents of masked
blocks (I-JEPA style, no pixel reconstruction).

Note: the construction order of the sub-modules fixes the seeded initialisation; do not reorder it.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def cba(i, o, k=1, s=1, g=1):
    return nn.Sequential(nn.Conv2d(i, o, k, s, k // 2, groups=g, bias=False), nn.BatchNorm2d(o), nn.GELU())


def to_tokens(f):  # (B,D,H,W) -> (B,HW,D)
    return f.flatten(2).transpose(1, 2)


def stem_h(c, d):
    return nn.Sequential(cba(c, d, 1), cba(d, d, 3, g=d), cba(d, d, 1))


def stem_x(c, d):
    return nn.Sequential(cba(c, d, 3), cba(d, d, 3, g=d), cba(d, d, 1))


class MLP(nn.Module):
    def __init__(s, d, hid, drop=0.1):
        super().__init__()
        s.f1 = nn.Linear(d, hid)
        s.f2 = nn.Linear(hid, d)
        s.dp = nn.Dropout(drop)

    def forward(s, x):
        return s.dp(s.f2(s.dp(F.gelu(s.f1(x)))))


class Attn(nn.Module):
    def __init__(s, d, h, drop=0.0):
        super().__init__()
        s.h = h
        s.qkv = nn.Linear(d, 3 * d)
        s.proj = nn.Linear(d, d)
        s.drop = drop

    def forward(s, x):
        B, N, D = x.shape
        q, k, v = s.qkv(x).view(B, N, 3, s.h, D // s.h).permute(2, 0, 3, 1, 4)
        o = F.scaled_dot_product_attention(q, k, v, dropout_p=s.drop if s.training else 0.0)
        return s.proj(o.transpose(1, 2).reshape(B, N, D))


class Block(nn.Module):
    def __init__(s, d, h, ffn=None, ratio=2, drop=0.1):
        super().__init__()
        s.n1 = nn.LayerNorm(d)
        s.attn = Attn(d, h, drop)
        s.n2 = nn.LayerNorm(d)
        s.ffn = ffn if ffn is not None else MLP(d, d * ratio, drop)
        s.dp = nn.Dropout(drop)

    def forward(s, x):
        x = x + s.dp(s.attn(s.n1(x)))
        return x + s.dp(s.ffn(s.n2(x)))


class MoEFFN(nn.Module):
    """Sparsely gated experts. The *output* is sparse (top-k of E per token); all E experts are still
    evaluated on every token, so sparsity does not reduce the FLOP count of this implementation."""

    def __init__(s, d, E=4, k=2, drop=0.1):
        super().__init__()
        s.E, s.k = E, k
        s.router = nn.Linear(2 * d, E)
        s.experts = nn.ModuleList([MLP(d, 2 * d, drop) for _ in range(E)])
        s.ctx = None   # context summary, set by the encoder before each call
        s.aux = 0.0    # load-balancing loss of the last call

    def forward(s, x):
        B, N, D = x.shape
        pr = F.softmax(s.router(torch.cat([x, s.ctx[:, None].expand(B, N, D)], -1)).float(), -1)
        tv, ti = pr.topk(s.k, -1)
        tv = tv / tv.sum(-1, keepdim=True)
        w = torch.zeros_like(pr).scatter(-1, ti, tv)
        out = sum(w[..., e:e + 1].to(x.dtype) * s.experts[e](x) for e in range(s.E))
        s.aux = s.E * ((w > 0).float().mean((0, 1)) / s.k * pr.mean((0, 1))).sum()
        return out


class MoEJEPA(nn.Module):
    mask_blocks = 3          # number of target blocks
    block_sz = (3, 5)        # min / max block side, in tokens

    def __init__(s, ch, cx, nc, dim=64, P=11, depth=3, heads=4, pdepth=2, drop=0.1, experts=4, topk=2):
        super().__init__()
        N = P * P
        s.nc, s.dim, s.P, s.N = nc, dim, P, N
        s.center = (P // 2) * P + P // 2
        s.pos = nn.Parameter(torch.randn(1, N, dim) * 0.02)
        # These placeholder blocks are replaced below; they are built first so that the random number
        # stream (hence the initialisation) matches the runs reported in the manuscript.
        s.blocks = nn.ModuleList([Block(dim, heads, drop=drop) for _ in range(depth)])
        s.norm = nn.LayerNorm(dim)
        # latent predictor
        s.pred_in = nn.Linear(dim, dim)
        s.pred_mask = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
        s.pred_pos = nn.Parameter(torch.randn(1, N, dim) * 0.02)
        s.pred_blocks = nn.ModuleList([Block(dim, heads, drop=0.0) for _ in range(pdepth)])
        s.pred_norm = nn.LayerNorm(dim)
        s.pred_out = nn.Linear(dim, dim)
        # classifier: attentive pooling + centre-pixel token
        s.q = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
        s.pool = nn.MultiheadAttention(dim, heads, batch_first=True)
        s.hn = nn.LayerNorm(2 * dim)
        s.fc = nn.Sequential(nn.Dropout(0.2), nn.Linear(2 * dim, nc))
        # modality stems, fusion, and expert blocks
        s.sh, s.sx = stem_h(ch, dim), stem_x(cx, dim)
        s.mix = nn.Sequential(nn.Conv2d(2 * dim, dim, 1), nn.BatchNorm2d(dim), nn.GELU())
        s.blocks = nn.ModuleList([Block(dim, heads, ffn=MoEFFN(dim, experts, topk)) for _ in range(depth)])

    def tokenize(s, h, x):
        return to_tokens(s.mix(torch.cat([s.sh(h), s.sx(x)], 1))) + s.pos

    def encode(s, t, keep=None):
        if keep is not None:
            t = t[:, keep]
        ctx = t.mean(1)   # summary of the *visible* tokens only
        for b in s.blocks:
            b.ffn.ctx = ctx
            t = b(t)
        return s.norm(t)

    def forward(s, h, x):
        z = s.encode(s.tokenize(h, x))
        a, _ = s.pool(s.q.expand(z.shape[0], -1, -1), z, z)
        feat = s.hn(torch.cat([a[:, 0], z[:, s.center]], -1))
        return s.fc(feat), feat

    def aux_loss(s):
        return sum(b.ffn.aux for b in s.blocks) / len(s.blocks)

    # ---- latent prediction -----------------------------------------------------
    def sample_mask(s):
        P, dev = s.P, s.pos.device
        m = torch.zeros(P, P, dtype=torch.bool)
        for _ in range(s.mask_blocks):
            bh, bw = (int(torch.randint(s.block_sz[0], s.block_sz[1] + 1, (1,))) for _ in range(2))
            y0, x0 = int(torch.randint(0, P - bh + 1, (1,))), int(torch.randint(0, P - bw + 1, (1,)))
            m[y0:y0 + bh, x0:x0 + bw] = True
        flags = m.flatten().to(dev)
        if flags.sum() == 0:
            flags[torch.randint(0, s.N, (1,))] = True
        if flags.all():
            flags[torch.randint(0, s.N, (1,))] = False
        return (~flags).nonzero().flatten(), flags.nonzero().flatten()

    def jepa_loss(s, h, x, target):
        with torch.no_grad():
            tz = target.encode(target.tokenize(h, x)).float()
            tz = F.layer_norm(tz, (tz.shape[-1],))
        keep, tgt = s.sample_mask()
        c = s.encode(s.tokenize(h, x), keep)
        B = c.shape[0]
        z = torch.cat([s.pred_in(c) + s.pred_pos[:, keep],
                       s.pred_mask.expand(B, len(tgt), -1) + s.pred_pos[:, tgt]], 1)
        for b in s.pred_blocks:
            z = b(z)
        z = s.pred_out(s.pred_norm(z[:, -len(tgt):]))
        return F.smooth_l1_loss(z.float(), tz[:, tgt])
