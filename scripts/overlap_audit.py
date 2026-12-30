#!/usr/bin/env python
"""Audit spatial overlap between the train/val/test coordinates in splits/.

Works from the coordinate files alone (no imagery, no split-generation code), so it is an independent check.
A sample's footprint is the set of real image pixels its P x P window reads, with the same reflect padding
used in training. For each pair (A, B):

  shared_px       image pixels read by both an A window and a B window
  pct_B_px        shared_px as a percentage of the pixels read by B
  pct_B_touched   percentage of B samples whose window reads >= 1 pixel also read by A
  pct_B_centre    percentage of B samples whose centre pixel lies inside some A window
  min_cheb        smallest Chebyshev distance between an A centre and a B centre
                  (windows of size P cannot share a pixel away from the border when this is >= P)

Exit status is 1 if any 'disjoint' split shares a pixel or repeats a coordinate.
"""
import argparse
import csv
import glob
import gzip
import os
import re
import sys

import numpy as np
from scipy.ndimage import distance_transform_cdt

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SHAPES = {'Augsburg': (332, 485), 'Houston2013': (349, 1905), 'Trento': (166, 600)}
PAIRS = (('train', 'val'), ('train', 'test'), ('val', 'test'))


def read(path):
    with gzip.open(path, 'rt') as f:
        rows = list(csv.DictReader(f))
    return (np.array([int(r['row']) for r in rows]), np.array([int(r['col']) for r in rows]),
            np.array([r['split'] for r in rows]))


def windows(ys, xs, shape, P):
    """Row and column indices (n, P, 1) and (n, 1, P) of each window in the unpadded image."""
    r = P // 2
    ry = np.pad(np.arange(shape[0]), r, mode='reflect')
    rx = np.pad(np.arange(shape[1]), r, mode='reflect')
    off = np.arange(P)
    return ry[ys[:, None] + off][:, :, None], rx[xs[:, None] + off][:, None, :]


def audit_one(ys, xs, sp, shape, P):
    flat = ys * shape[1] + xs
    duplicates = len(flat) - len(np.unique(flat))
    foot, win = {}, {}
    for s in ('train', 'val', 'test'):
        m = sp == s
        win[s] = windows(ys[m], xs[m], shape, P)
        foot[s] = np.zeros(shape, bool)
        foot[s][win[s]] = True
    for a, b in PAIRS:
        shared = int((foot[a] & foot[b]).sum())
        mb = sp == b
        not_a = np.ones(shape, bool)
        not_a[ys[sp == a], xs[sp == a]] = False
        dist = distance_transform_cdt(not_a, metric='chessboard')
        yield dict(pair=f'{a}-{b}', n_A=int((sp == a).sum()), n_B=int(mb.sum()), shared_px=shared,
                   pct_B_px=100 * shared / foot[b].sum(),
                   pct_B_touched=100 * foot[a][win[b]].any((1, 2)).mean(),
                   pct_B_centre=100 * foot[a][ys[mb], xs[mb]].mean(),
                   min_cheb=int(dist[ys[mb], xs[mb]].min()), duplicates=duplicates)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--splits', default=os.path.join(REPO, 'splits'))
    ap.add_argument('--out', default=os.path.join(REPO, 'audit'))
    ap.add_argument('--patch', type=int, default=11)
    a = ap.parse_args()
    rows = []
    key = lambda p: (p.split(os.sep)[-3], p.split(os.sep)[-2], int(re.findall(r'\d+', os.path.basename(p))[0]))
    for path in sorted(glob.glob(os.path.join(a.splits, '*', '*', 'seed*.csv.gz')), key=key):
        protocol, dataset, seed = key(path)
        ys, xs, sp = read(path)
        for r in audit_one(ys, xs, sp, SHAPES[dataset], a.patch):
            rows.append(dict(protocol=protocol, dataset=dataset, seed=seed, **r))
    if not rows:
        sys.exit(f'no split files under {a.splits}')
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, 'overlap_audit.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        w.writeheader()
        w.writerows({k: (f'{v:.3f}' if isinstance(v, float) else v) for k, v in r.items()} for r in rows)

    md = [f'# Overlap audit, {a.patch} x {a.patch} windows', '',
          'Train vs test, mean over seeds (min_cheb and max shared px are the worst case).', '',
          '| protocol | dataset | seeds | max shared px | test px also in train | test samples touched '
          '| test centres in a train window | min centre distance |', '|---|---|---|---|---|---|---|---|']
    groups = {}
    for r in rows:
        if r['pair'] == 'train-test':
            groups.setdefault((r['protocol'], r['dataset']), []).append(r)
    for (protocol, dataset), g in sorted(groups.items()):
        mean = lambda k: np.mean([r[k] for r in g])
        md.append(f"| {protocol} | {dataset} | {len(g)} | {max(r['shared_px'] for r in g)} "
                  f"| {mean('pct_B_px'):.1f}% | {mean('pct_B_touched'):.1f}% | {mean('pct_B_centre'):.1f}% "
                  f"| {min(r['min_cheb'] for r in g)} |")
    bad = [r for r in rows if r['protocol'] == 'disjoint' and (r['shared_px'] or r['duplicates'])]
    md += ['', f"Disjoint protocol, all three split pairs, all seeds: "
               f"**{'PASS (no shared input pixel)' if not bad else f'FAIL ({len(bad)} rows)'}**"]
    with open(os.path.join(a.out, 'overlap_audit.md'), 'w') as f:
        f.write('\n'.join(md) + '\n')
    print('\n'.join(md))
    sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main()
