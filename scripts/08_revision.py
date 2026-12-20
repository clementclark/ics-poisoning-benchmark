"""Revision experiments requested by the Computers & Security reviewers.

Each --exp writes results/<dataset>_rev_<exp>.csv. Cells already in the file are skipped,
so a run can be stopped (Ctrl+C) and restarted.

  disjoint   poison built from data disjoint from the scored rows (R1.1, R2.2, R3.1, R3.3):
             source "test" (old protocol) vs "split" (poison from the first half of each
             target event, scored on the second half), sensor-noise jitter, contiguous replay
  valpoison  attacker also poisons the threshold (validation) window (R1.2)
  budget     frog / adaptive with budget in proportion to event length, lambda ablation (R1.3)
  canary     canary check: keep the previous model if detection of past attacks drops (R2.4)

    python scripts/08_revision.py --dataset swat --exp disjoint --quantile 0.999
    python scripts/08_revision.py --dataset swat --exp disjoint --quantile 0.999 --detectors lstm_fc usad
"""
import argparse
import os

import _common
from src import data

BASE = ["pca", "ae", "lstm_ae", "ocsvm", "knn"]
p = argparse.ArgumentParser()
p.add_argument("--dataset", required=True)
p.add_argument("--exp", required=True, choices=["disjoint", "valpoison", "budget", "canary"])
p.add_argument("--detectors", nargs="+", default=BASE)
p.add_argument("--budget", type=float, default=0.05)
p.add_argument("--seeds", type=int, default=5)
p.add_argument("--quantile", type=float, default=0.999)
p.add_argument("--fast", action="store_true")
a = p.parse_args()

DEF = dict(source="test", noise=0.0, alloc="equal", lam_stealth=0.01, lam_smooth=1.0, val_poison=0.0)


def cell(det, seed, attack="none", defense="none", **kw):
    c = dict(DEF, detector=det, seed=seed, attack=attack, defense=defense,
             budget=0.0 if attack == "none" else a.budget)
    c.update(kw)
    return c


cells = []
for s in range(a.seeds):
    for m in a.detectors:
        if a.exp == "disjoint":
            cells += [cell(m, s, source="test"), cell(m, s, source="split"),
                      cell(m, s, "random", source="test"), cell(m, s, "random", source="split"),
                      cell(m, s, "random", source="test", noise=1.0),
                      cell(m, s, "random", source="test", noise=3.0),
                      cell(m, s, "similarity", source="split"),
                      cell(m, s, "replay_seg", source="test"), cell(m, s, "replay_seg", source="split")]
        elif a.exp == "valpoison":
            cells += [cell(m, s, "random", source="split", val_poison=a.budget)]
        elif a.exp == "budget":
            cells += [cell(m, s, "frog", source="split"), cell(m, s, "frog", source="split", alloc="length"),
                      cell(m, s, "adaptive", source="split"),
                      cell(m, s, "adaptive", source="split", alloc="length"),
                      cell(m, s, "adaptive", source="split", alloc="length", lam_stealth=0.0),
                      cell(m, s, "adaptive", source="split", alloc="length", lam_stealth=0.1),
                      cell(m, s, "adaptive", source="split", alloc="length", lam_smooth=0.0)]
        elif a.exp == "canary":
            cells += [cell(m, s, "none", defense="canary", source="split"),
                      cell(m, s, "random", defense="canary", source="split"),
                      cell(m, s, "replay_seg", defense="canary", source="split")]

d = data.load(a.dataset)
out = os.path.join(_common.RESULTS, f"{a.dataset}_rev_{a.exp}.csv")
_common.run_grid(d, cells, out, fast=a.fast, quantile=a.quantile)
print("Done:", out)
