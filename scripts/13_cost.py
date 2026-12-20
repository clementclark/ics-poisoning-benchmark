"""Revision (R1.4 of report 1, R07 of report 2): computational cost per detector.

Measures, on clean data and one seed: training time, scoring time per sample, peak resident
memory during fit+score (psutil, sampled every 20 ms) and the hardware it ran on.

    python scripts/13_cost.py --dataset hai
"""
import argparse
import os
import platform
import threading
import time

import numpy as np
import pandas as pd
import psutil
import torch

import _common
from src import data, detectors

p = argparse.ArgumentParser()
p.add_argument("--dataset", required=True)
p.add_argument("--detectors", nargs="+", default=["pca", "ae", "lstm_ae", "ocsvm", "knn", "iforest", "hbos",
                                                  "lstm_fc", "usad"])
a = p.parse_args()
d = data.load(a.dataset)
proc = psutil.Process(os.getpid())
hw = dict(cpu=platform.processor() or platform.machine(), cores=psutil.cpu_count(logical=False),
          threads=psutil.cpu_count(), ram_gb=round(psutil.virtual_memory().total / 2**30, 1),
          os=platform.platform(), python=platform.python_version(), torch=torch.__version__,
          torch_threads=torch.get_num_threads(), cuda=torch.cuda.is_available())
print(hw)
rows = []
for m in a.detectors:
    peak = [proc.memory_info().rss]
    stop = threading.Event()

    def watch():
        while not stop.is_set():
            peak[0] = max(peak[0], proc.memory_info().rss)
            time.sleep(0.02)
    base = proc.memory_info().rss
    th = threading.Thread(target=watch); th.start()
    t0 = time.time(); det = detectors.make(m, seed=0).fit(d["train"]); t_fit = time.time() - t0
    t0 = time.time(); det.score(d["test"]); t_sc = time.time() - t0
    stop.set(); th.join()
    rows.append(dict(dataset=a.dataset, detector=m, n_train=len(d["train"]), n_test=len(d["test"]),
                     fit_s=t_fit, score_us_per_sample=t_sc / len(d["test"]) * 1e6,
                     peak_rss_mb=peak[0] / 2**20, extra_rss_mb=(peak[0] - base) / 2**20, **hw))
    print(rows[-1]["detector"], f"fit {t_fit:.1f}s  score {rows[-1]['score_us_per_sample']:.1f} us/sample  "
          f"peak {rows[-1]['peak_rss_mb']:.0f} MB")
out = os.path.join(_common.RESULTS, f"{a.dataset}_rev_cost.csv")
pd.DataFrame(rows).to_csv(out, index=False)
print("Saved", out)
