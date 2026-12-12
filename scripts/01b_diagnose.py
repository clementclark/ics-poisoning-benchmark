"""Step 2b: sanity-check a prepared dataset BEFORE the long runs.

    python scripts/01b_diagnose.py --dataset hai

It answers three questions:
1. Do validation and test data look like the training data (drift check)?
2. Can simple detectors separate attacks from normal at all (AUC-PR, threshold-free)?
3. Which alarm threshold gives a sensible trade-off between caught attacks and false alarms?
"""
import argparse

import numpy as np

import _common  # noqa: F401
from src import data, detectors
from src.experiment import smooth
from src.metrics import evaluate, segments, threshold_from_val

p = argparse.ArgumentParser()
p.add_argument("--dataset", required=True)
p.add_argument("--detectors", nargs="+", default=["pca", "iforest", "ae"])
a = p.parse_args()

d = data.load(a.dataset)
tr, va, te, y = d["train"], d["val"], d["test"], d["y_test"]
print(f"train {tr.shape}  val {va.shape}  test {te.shape}  period {d['period_s']} s")
print(f"training recording periods (files): {len(d['train_bounds'])}")
ev = segments(y)
lens = [(e - s) * d["period_s"] for s, e in ev]
print(f"attack events: {len(ev)}, attack rows {y.mean():.1%}, event length min/median/max "
      f"{min(lens):.0f}/{np.median(lens):.0f}/{max(lens):.0f} s")

print("\n1) DRIFT CHECK: share of values outside the training range [0, 1] after scaling")
for name, X in [("val", va), ("test normal rows", te[y == 0])]:
    out = ((X < -0.05) | (X > 1.05)).mean(axis=0)
    worst = np.argsort(out)[::-1][:5]
    print(f"   {name:17s}: {out.mean():.1%} of all values; worst features: " +
          ", ".join(f"{d['features'][j]} {out[j]:.0%}" for j in worst))
print("   (more than a few % means the test period is not like training: thresholds and scores suffer)")
med_tr = np.median(tr, axis=0)
iqr_tr = np.maximum(np.subtract(*np.percentile(tr, [75, 25], axis=0)), 1e-3)
shift = np.abs(np.median(te[y == 0], axis=0) - med_tr) / iqr_tr
top = np.argsort(shift)[::-1][:8]
print("   most shifted sensors (test-normal vs train, in IQRs): " +
      ", ".join(f"{d['features'][j]} {shift[j]:.1f}" for j in top))

print("\n2) and 3) DETECTOR CHECK on clean data")
qs = [0.95, 0.98, 0.99, 0.995, 0.999]
for m in a.detectors:
    det = detectors.make(m, seed=0, fast=True).fit(tr)
    s_tr, s_va, s_te = (smooth(det.score(X), 3) for X in (tr, va, te))
    r = evaluate(s_te, y, threshold=np.inf, period_s=d["period_s"])
    print(f"\n   {m}: AUC-PR {r['auc_pr']:.3f} (random guess = {y.mean():.3f})")
    print(f"      median score  train {np.nanmedian(s_tr):.4g}  val {np.nanmedian(s_va):.4g}  "
          f"test-normal {np.nanmedian(s_te[y == 0]):.4g}  test-attack {np.nanmedian(s_te[y == 1]):.4g}")
    print("      quantile  event recall  rows flagged  false alarms/day  event F1")
    for q in qs:
        thr = threshold_from_val(s_va, q)
        r = evaluate(s_te, y, threshold=thr, period_s=d["period_s"])
        rows = (np.nan_to_num(s_te[y == 1], nan=-np.inf) > thr).mean()
        print(f"      {q:<8}  {r['event_recall']:>12.2f}  {rows:>12.2f}  {r['false_alarms_per_day']:>16.1f}  {r['event_f1']:>8.2f}")
print("\nHow to read this: pick the quantile where event recall is reasonable and false alarms/day are")
print("acceptable (a few per day), then pass it to steps 02-04 with --quantile.")
