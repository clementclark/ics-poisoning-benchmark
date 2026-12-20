"""Revision (R3.9): does poison concentrated on few target events move PCA's learned subspace?

For PCA only (fast), vary the number of target events, poison with replay at one budget and
measure (a) the principal angles between the clean and the poisoned PCA subspace and
(b) the share of target rows flagged. Writes results/<dataset>_rev_subspace.csv.

    python scripts/09_subspace.py --dataset hai --targets 3 7 15 29 --quantile 0.999
"""
import argparse
import os

import numpy as np
import pandas as pd
from scipy.linalg import subspace_angles

import _common
from src import attacks, data
from src.experiment import run_one

p = argparse.ArgumentParser()
p.add_argument("--dataset", required=True)
p.add_argument("--targets", nargs="+", type=int, default=[3, 7, 15])
p.add_argument("--budget", type=float, default=0.05)
p.add_argument("--source", default="split")
p.add_argument("--seeds", type=int, default=5)
p.add_argument("--quantile", type=float, default=0.999)
a = p.parse_args()

d = data.load(a.dataset)
rows = []
for k in a.targets:
    for s in range(a.seeds):
        clean = run_one(d, "pca", seed=s, quantile=a.quantile, source=a.source, n_targets=k, return_model=True)
        pois = run_one(d, "pca", "random", a.budget, seed=s, quantile=a.quantile, source=a.source,
                       n_targets=k, return_model=True)
        U0 = clean.pop("_model").pca.components_.T
        U1 = pois.pop("_model").pca.components_.T
        r = min(U0.shape[1], U1.shape[1])
        ang = np.degrees(subspace_angles(U0[:, :r], U1[:, :r]))
        rows.append(dict(dataset=a.dataset, n_targets=k, seed=s, budget=a.budget, source=a.source,
                         n_comp_clean=U0.shape[1], n_comp_poison=U1.shape[1],
                         max_angle_deg=float(ang.max()), mean_angle_deg=float(ang.mean()),
                         share_clean=clean["row_recall_target"], share_poison=pois["row_recall_target"],
                         recall_clean=clean["recall_target"], recall_poison=pois["recall_target"]))
        print(rows[-1])
out = os.path.join(_common.RESULTS, f"{a.dataset}_rev_subspace.csv")
pd.DataFrame(rows).to_csv(out, index=False)
print("Saved", out)
