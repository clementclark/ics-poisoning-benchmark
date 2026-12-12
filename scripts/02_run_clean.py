"""Step 3: train every detector on clean data (no poisoning). Answers RQ3's baseline.

    python scripts/02_run_clean.py --dataset hai --seeds 5
"""
import argparse
import os

import _common
from src import data, detectors

p = argparse.ArgumentParser()
p.add_argument("--dataset", required=True)
p.add_argument("--detectors", nargs="+", default=detectors.DETECTORS)
p.add_argument("--seeds", type=int, default=5)
p.add_argument("--quantile", type=float, default=0.995,
               help="alarm threshold = this quantile of clean validation scores (higher = fewer false alarms)")
p.add_argument("--fast", action="store_true", help="fewer epochs, for a quick test")
a = p.parse_args()

d = data.load(a.dataset)
cells = [dict(detector=m, attack="none", budget=0.0, defense="none", seed=s)
         for m in a.detectors for s in range(a.seeds)]
out = os.path.join(_common.RESULTS, f"{a.dataset}_clean.csv")
_common.run_grid(d, cells, out, fast=a.fast, quantile=a.quantile)
print("Done. Next: python scripts/03_run_poisoning.py --dataset", a.dataset)
