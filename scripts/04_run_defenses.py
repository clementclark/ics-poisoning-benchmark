"""Step 5: defences against the strongest attacks at one budget. Answers RQ4.

    python scripts/04_run_defenses.py --dataset hai --budget 0.05 --seeds 5
"""
import argparse
import os

import _common
from src import data, defenses, detectors

p = argparse.ArgumentParser()
p.add_argument("--dataset", required=True)
p.add_argument("--detectors", nargs="+", default=detectors.DETECTORS)
p.add_argument("--attacks", nargs="+", default=["random", "adaptive"])
p.add_argument("--budget", type=float, default=0.05)
p.add_argument("--defenses", nargs="+", default=[x for x in defenses.DEFENSES if x != "none"])
p.add_argument("--seeds", type=int, default=5)
p.add_argument("--quantile", type=float, default=0.995,
               help="alarm threshold = this quantile of clean validation scores (higher = fewer false alarms)")
p.add_argument("--fast", action="store_true")
p.add_argument("--redo", action="store_true", help="delete earlier results for these cells and run them again")
a = p.parse_args()

d = data.load(a.dataset)
cells = []
for s in range(a.seeds):
    for m in a.detectors:
        # the clean model with each defence tells you the defence's cost in false alarms
        cells += [dict(detector=m, attack="none", budget=0.0, defense=df, seed=s) for df in a.defenses]
        for atk in a.attacks:
            cells += [dict(detector=m, attack=atk, budget=a.budget, defense=df, seed=s)
                      for df in ["none"] + a.defenses]
out = os.path.join(_common.RESULTS, f"{a.dataset}_defense.csv")
_common.run_grid(d, cells, out, fast=a.fast, quantile=a.quantile, redo=a.redo)
print("Done. Next: python scripts/05_make_figures.py --dataset", a.dataset)
