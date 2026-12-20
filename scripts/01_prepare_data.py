"""Step 2: convert raw dataset files into data/processed/<dataset>.npz.

Examples
    python scripts/01_prepare_data.py --dataset synthetic
    python scripts/01_prepare_data.py --dataset hai --downsample 10
"""
import argparse

import _common  # noqa: F401
from src import data

p = argparse.ArgumentParser()
p.add_argument("--dataset", required=True, choices=data.DATASETS)
p.add_argument("--downsample", type=int, default=10,
               help="average every k rows (1 s -> k s). 10 keeps runs laptop-friendly")
p.add_argument("--drop", default="",
               help="comma-separated column names to leave out, e.g. P1_PP04SP,P2_AutoSD,P2_ManualSD")
p.add_argument("--out", default="", help="save as data/processed/<out>.npz (a variant, e.g. swat_ait)")
a = p.parse_args()

drop = [c.strip() for c in a.drop.split(",") if c.strip()]
path = data.prepare(a.dataset, a.downsample, drop=drop, out=a.out)
d = data.load(a.out or a.dataset)
from src.metrics import segments
print(f"Saved {path}")
print(f"  train {d['train'].shape}  val {d['val'].shape}  test {d['test'].shape}")
if drop:
    print(f"  left out: {drop}")
print(f"  features {len(d['features'])}  actuators {len(d['actuators'])}  period {d['period_s']} s")
print(f"  attack rows in test {d['y_test'].mean():.1%}  attack events {len(segments(d['y_test']))}")
