"""Dataset loading, train-only preprocessing and an on-GPU patch sampler."""
import os

import numpy as np
import scipy.io as sio
import torch
from sklearn.decomposition import PCA

from .splits import make_split, load_split, split_path, SPLIT_NAMES

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASETS = {
    'Augsburg': dict(dir='data_augsburg', x=['LiDAR_data', 'SAR_data'], shape=(332, 485),
        names=['Forest', 'Residential', 'Industrial', 'Low plants', 'Allotment', 'Commercial', 'Water']),
    'Houston2013': dict(dir='data_Houston2013', x=['LiDAR_data'], shape=(349, 1905),
        names=['Healthy grass', 'Stressed grass', 'Synthetic grass', 'Trees', 'Soil', 'Water', 'Residential',
               'Commercial', 'Road', 'Highway', 'Railway', 'Parking lot 1', 'Parking lot 2', 'Tennis court',
               'Running track']),
    'Trento': dict(dir='data_trento', x=['LiDAR_data'], shape=(166, 600),
        names=['Apple trees', 'Buildings', 'Ground', 'Woods', 'Vineyard', 'Roads']),
}


def data_root(root=None):
    return root or os.environ.get('MOEJEPA_DATA') or os.path.join(REPO, 'data')


def _mat(path, key):
    return sio.loadmat(path)[key]


def load_labels(name, root=None):
    d = os.path.join(data_root(root), DATASETS[name]['dir'])
    return _mat(f'{d}/All_Label.mat', 'All_Label').astype(np.int64)


def load_raw(name, root=None):
    c = DATASETS[name]
    d = os.path.join(data_root(root), c['dir'])
    hsi = _mat(f'{d}/HSI_data.mat', 'HSI_data').astype(np.float32)
    xs = []
    for k in c['x']:
        a = _mat(f'{d}/{k}.mat', k).astype(np.float32)
        xs.append(a[..., None] if a.ndim == 2 else a)
    return hsi, np.concatenate(xs, -1), load_labels(name, root)


def check_against_published(protocol, name, seed, idx, ys, xs):
    """Fail if the regenerated split differs from the coordinates shipped in splits/."""
    path = split_path(os.path.join(REPO, 'splits'), protocol, name, seed)
    if not os.path.exists(path):
        return False
    r, c, s = load_split(path)
    mine = np.full(len(ys), 'discarded', dtype=s.dtype)
    for n, i in zip(SPLIT_NAMES, idx):
        mine[i] = n
    if not (np.array_equal(r, ys) and np.array_equal(c, xs) and np.array_equal(s, mine)):
        raise RuntimeError(f'split does not match {path}: check the data files and package versions')
    return True


def prepare(name, seed, split='random', P=11, ncomp=48, device='cuda', root=None):
    hsi, x, lab = load_raw(name, root)
    H, W, C = hsi.shape
    (tr, va, te), ys, xs_ = make_split(split, name, lab, seed, P)
    check_against_published(split, name, seed, (tr, va, te), ys, xs_)
    y = lab[ys, xs_] - 1
    # HSI: standardise + PCA, statistics from training centre pixels only
    tr_sp = hsi[ys[tr], xs_[tr]]
    mu, sd = tr_sp.mean(0), tr_sp.std(0) + 1e-6
    k = min(ncomp, C)
    pca = PCA(n_components=k, whiten=True, random_state=seed).fit((tr_sp - mu) / sd)
    h = pca.transform((hsi.reshape(-1, C) - mu) / sd).astype(np.float32).reshape(H, W, k)
    h = np.clip(h, -5, 5)
    # LiDAR/SAR: clip to the training 1-99 percentiles, then z-score
    tr_x = x[ys[tr], xs_[tr]]
    lo, hi = np.percentile(tr_x, 1, 0), np.percentile(tr_x, 99, 0)
    x = np.clip(x, lo, hi)
    m, s = np.clip(tr_x, lo, hi).mean(0), np.clip(tr_x, lo, hi).std(0) + 1e-6
    x = ((x - m) / s).astype(np.float32)
    r = P // 2
    hp = np.pad(h, ((r, r), (r, r), (0, 0)), mode='reflect').transpose(2, 0, 1)
    xp = np.pad(x, ((r, r), (r, r), (0, 0)), mode='reflect').transpose(2, 0, 1)
    dev = torch.device(device)
    t = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(dev)
    return dict(h=t(hp), x=t(xp), ys=t(ys), xs=t(xs_), y=t(y), tr=t(tr), va=t(va), te=t(te),
                nc=int(y.max()) + 1, ch=k, cx=x.shape[-1], P=P, names=DATASETS[name]['names'])


class Sampler:
    """Gathers P x P patches for labelled-pixel indices directly on the device."""

    def __init__(self, D):
        self.D = D
        self.ar = torch.arange(D['P'], device=D['h'].device)

    def get(self, idx):
        D = self.D
        rows = (D['ys'][idx][:, None] + self.ar)[:, :, None]
        cols = (D['xs'][idx][:, None] + self.ar)[:, None, :]
        h = D['h'][:, rows, cols].permute(1, 0, 2, 3)
        x = D['x'][:, rows, cols].permute(1, 0, 2, 3)
        return h.contiguous(), x.contiguous(), D['y'][idx]


def augment(h, x):
    """Per-sample flips and per-batch rot90, applied identically to both modalities."""
    B = h.shape[0]
    for dim in (-1, -2):
        m = (torch.rand(B, device=h.device) < 0.5)[:, None, None, None]
        h = torch.where(m, h.flip(dim), h)
        x = torch.where(m, x.flip(dim), x)
    k = int(torch.randint(0, 4, (1,)))
    if k:
        h = torch.rot90(h, k, (-2, -1))
        x = torch.rot90(x, k, (-2, -1))
    return h, x
