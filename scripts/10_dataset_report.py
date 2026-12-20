"""Revision (R1.5, R1.8): sample counts per split, and a feature-drift check that uses
training and validation data ONLY (no test data), to justify which channels are left out.

    python scripts/10_dataset_report.py --dataset swat_ait

A channel is flagged when its validation median lies more than --iqr training IQRs from its
training median, or when more than --out of its validation values fall outside the training
range. Run it on a variant prepared WITHOUT --drop to see what the rule would remove.
"""
import argparse

import numpy as np

import _common  # noqa: F401
from src import data
from src.metrics import segments

p = argparse.ArgumentParser()
p.add_argument("--dataset", required=True)
p.add_argument("--iqr", type=float, default=2.0)
p.add_argument("--out", type=float, default=0.05)
a = p.parse_args()

d = data.load(a.dataset)
tr, va, te, y = d["train"], d["val"], d["test"], d["y_test"]
ev = segments(y)
print(f"[{a.dataset}] period {d['period_s']} s (after averaging)")
print(f"  train rows {len(tr)}  val rows {len(va)}  test rows {len(te)}  (test attack rows {int(y.sum())}, "
      f"{y.mean():.1%})  attack events {len(ev)}  features {tr.shape[1]}  actuators {len(d['actuators'])}")
print(f"  training recording periods: {len(d['train_bounds'])}")
med = np.median(tr, axis=0)
iqr = np.maximum(np.subtract(*np.percentile(tr, [75, 25], axis=0)), 1e-3)
shift = np.abs(np.median(va, axis=0) - med) / iqr
outside = ((va < -0.05) | (va > 1.05)).mean(axis=0)
flag = (shift > a.iqr) | (outside > a.out)
feats = [str(f) for f in d["features"]]
print(f"\nTrain-vs-validation drift rule (shift > {a.iqr} IQR or > {a.out:.0%} of val outside train range):")
for j in np.argsort(-shift):
    if flag[j] or j in np.argsort(-shift)[:10]:
        print(f"  {'DROP' if flag[j] else '    '} {feats[j]:22s} shift {shift[j]:6.2f} IQR   outside {outside[j]:5.1%}")
print("\nChannels the rule would drop:", ", ".join(feats[j] for j in np.where(flag)[0]) or "none")
