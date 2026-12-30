#!/usr/bin/env python
"""Write the split coordinates for seeds 0-4 to splits/. Needs only the ground-truth files."""
import argparse
import hashlib
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from moejepa.data import DATASETS, REPO, data_root, load_labels  # noqa: E402
from moejepa.splits import BLOCK, PATCH, make_split, save_split, split_path  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data_root', default=None)
    ap.add_argument('--out', default=os.path.join(REPO, 'splits'))
    ap.add_argument('--seeds', nargs='+', type=int, default=list(range(5)))
    a = ap.parse_args()
    manifest = dict(patch=PATCH, block=BLOCK, ratios=[0.70, 0.15, 0.15], label_sha256={}, counts={})
    for name, c in DATASETS.items():
        with open(os.path.join(data_root(a.data_root), c['dir'], 'All_Label.mat'), 'rb') as f:
            manifest['label_sha256'][name] = hashlib.sha256(f.read()).hexdigest()
        lab = load_labels(name, a.data_root)
        assert lab.shape == c['shape'], (name, lab.shape)
        for protocol in ('random', 'disjoint'):
            for seed in a.seeds:
                idx, ys, xs = make_split(protocol, name, lab, seed)
                save_split(split_path(a.out, protocol, name, seed), idx, ys, xs)
                n = [len(i) for i in idx]
                y = lab[ys, xs] - 1
                manifest['counts'][f'{protocol}/{name}/seed{seed}'] = dict(
                    train=n[0], val=n[1], test=n[2], discarded=len(ys) - sum(n),
                    absent_classes={part: [c['names'][k] for k in range(len(c['names'])) if k not in set(y[i].tolist())]
                                    for part, i in zip(('train', 'val', 'test'), idx)})
                print(protocol, name, seed, n, flush=True)
    with open(os.path.join(a.out, 'manifest.json'), 'w') as f:
        json.dump(manifest, f, indent=1)


if __name__ == '__main__':
    main()
