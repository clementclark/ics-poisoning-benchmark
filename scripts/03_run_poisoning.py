"""Step 4: the main benchmark. Every detector x attack x budget x seed. Answers RQ1-RQ3.

    python scripts/03_run_poisoning.py --dataset hai --seeds 5
    python scripts/03_run_poisoning.py --dataset hai --detectors pca iforest --attacks random adaptive
"""
import argparse
import os

import _common
from src import attacks, data, detectors

p = argparse.ArgumentParser()
p.add_argument("--dataset", required=True)
p.add_argument("--detectors", nargs="+", default=detectors.DETECTORS)
p.add_argument("--attacks", nargs="+", default=[x for x in attacks.ATTACKS if x != "none"])
p.add_argument("--budgets", nargs="+", type=float, default=[0.01, 0.03, 0.05, 0.10])
p.add_argument("--seeds", type=int, default=5)
p.add_argument("--quantile", type=float, default=0.995,
               help="alarm threshold = this quantile of clean validation scores (higher = fewer false alarms)")
p.add_argument("--fast", action="store_true")
p.add_argument("--redo", action="store_true", help="delete earlier results for these cells and run them again")
a = p.parse_args()

d = data.load(a.dataset)
cells = [dict(detector=m, attack=atk, budget=b, defense="none", seed=s)
         for s in range(a.seeds) for atk in a.attacks for b in a.budgets for m in a.detectors]
out = os.path.join(_common.RESULTS, f"{a.dataset}_poison.csv")
_common.run_grid(d, cells, out, fast=a.fast, quantile=a.quantile, redo=a.redo)
print("Done. Next: python scripts/04_run_defenses.py --dataset", a.dataset)
