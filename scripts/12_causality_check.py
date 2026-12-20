"""Revision (report 2, R08): temporal alignment and causality checks.

1. Causality: for every detector, scores at rows <= t must not change when rows after t are
   altered (windows end at the scored row, smoothing is a trailing average).
2. Label alignment: a synthetic 1-s attack that starts inside a 10-s block is labelled from
   the start of that block after aggregation (labels use the block maximum), so detection
   delay is measured from the start of the first block that contains attack seconds.

    python scripts/12_causality_check.py
"""
import numpy as np

import _common  # noqa: F401
from src import data, detectors
from src.data import _downsample
from src.experiment import smooth

rng = np.random.default_rng(0)
X = rng.random((3000, 6)).astype(np.float32)
t = 1500
X2 = X.copy()
X2[t + 1:] = rng.random(X2[t + 1:].shape) * 5   # change everything after t
ok = True
for name in detectors.DETECTORS + detectors.EXTRA_DETECTORS:
    det = detectors.make(name, seed=0, fast=True).fit(X[:1000])
    a, b = smooth(det.score(X), 3), smooth(det.score(X2), 3)
    diff = float(np.nanmax(np.abs(a[: t + 1] - b[: t + 1])))
    status = "OK " if diff < 1e-5 else "FAIL"
    ok &= diff < 1e-5
    print(f"  causality {status} {name:8s} max change in scores up to t: {diff:.2e}")

y1 = np.zeros(100, dtype=np.float32)
y1[25:47] = 1                                       # attack from second 25 to 46
y10 = _downsample(y1, 10, how="max")
print(f"\n  label alignment: 1-s attack at s 25-46 -> 10-s blocks labelled {np.where(y10 == 1)[0].tolist()} "
      f"(blocks 2-4 = seconds 20-49); delay is measured from second 20")
print("\nALL CHECKS PASSED" if ok else "\nSOME CHECKS FAILED")
