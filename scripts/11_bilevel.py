"""Revision (Report A, Reviewer 3): an optimised bilevel poisoning attack on PCA.

Unlike the surrogate-guided heuristic, this attack differentiates through PCA's closed-form fit
and minimises the retrained detector's projection error on the target rows (see src/bilevel.py).
It is compared with random replay on PCA, in both the exact-replay and the disjoint settings, at
a 5% budget. Writes results/<dataset>_rev_bilevel.csv.

    python scripts/11_bilevel.py --dataset hai --quantile 0.999
"""
import argparse
import os

import _common
from src import data

p = argparse.ArgumentParser()
p.add_argument("--dataset", required=True)
p.add_argument("--budget", type=float, default=0.05)
p.add_argument("--seeds", type=int, default=5)
p.add_argument("--quantile", type=float, default=0.999)
p.add_argument("--fast", action="store_true")
a = p.parse_args()

cells = []
for s in range(a.seeds):
    for src in ("test", "split"):
        cells.append(dict(detector="pca", attack="none", budget=0.0, defense="none", seed=s, source=src))
        for atk in ("random", "bilevel_pca"):
            cells.append(dict(detector="pca", attack=atk, budget=a.budget, defense="none", seed=s, source=src))

d = data.load(a.dataset)
out = os.path.join(_common.RESULTS, f"{a.dataset}_rev_bilevel.csv")
_common.run_grid(d, cells, out, fast=a.fast, quantile=a.quantile)
print("Done:", out)
