"""Step 6: turn results/*.csv into paper tables (Markdown + LaTeX) and figures (PNG).

    python scripts/05_make_figures.py --dataset hai
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import _common

p = argparse.ArgumentParser()
p.add_argument("--dataset", required=True)
p.add_argument("--budget", type=float, default=0.05, help="budget used for Table A")
p.add_argument("--quantile", type=float, default=0.995, help="only use runs with this alarm threshold")
a = p.parse_args()
R, F = _common.RESULTS, _common.FIGURES
os.makedirs(F, exist_ok=True)
ds = a.dataset


def ms(g, col):
    return g[col].agg(["mean", "std"])


def fmt(m, s):
    return f"{m:.2f} ± {s:.2f}" if pd.notna(s) else f"{m:.2f}"


clean_p, pois_p, def_p = (os.path.join(R, f"{ds}_{x}.csv") for x in ("clean", "poison", "defense"))

# ---- Table A: clean vs poisoned recall on target attacks ---------------------------------------
if os.path.exists(clean_p) and os.path.exists(pois_p):
    clean, pois = pd.read_csv(clean_p), pd.read_csv(pois_p)
    clean = clean[np.isclose(clean["quantile"], a.quantile)]
    pois = pois[np.isclose(pois["quantile"], a.quantile)]
    rows = []
    for det, g in clean.groupby("detector"):
        r = {"detector": det,
             "clean event F1": fmt(*ms(g, "event_f1")),
             "clean recall (target)": fmt(*ms(g, "recall_target")),
             "clean rows flagged (target)": fmt(*ms(g, "row_recall_target")),
             "false alarms/day": fmt(*ms(g, "false_alarms_per_day"))}
        for atk, ga in pois[(pois.detector == det) & (pois.budget == a.budget)].groupby("attack"):
            r[f"{atk} recall (target)"] = fmt(*ms(ga, "recall_target"))
            r[f"{atk} rows flagged (target)"] = fmt(*ms(ga, "row_recall_target"))
        rows.append(r)
    tab = pd.DataFrame(rows)
    tab.to_markdown(os.path.join(R, f"{ds}_tableA.md"), index=False)
    tab.to_latex(os.path.join(R, f"{ds}_tableA.tex"), index=False)
    print(tab.to_string(index=False))

    # ---- Fig 1: recall drop vs budget per attack ----------------------------------------------
    base = clean.groupby("detector")["row_recall_target"].mean()
    pois["drop"] = pois.apply(lambda r: base.get(r.detector, float("nan")) - r.row_recall_target, axis=1)
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    for atk, g in pois.groupby("attack"):
        m = g.groupby("budget")["drop"].agg(["mean", "std"])
        ax.errorbar(m.index * 100, m["mean"], yerr=m["std"], marker="o", capsize=3, label=atk)
    ax.set_xlabel("Poisoning budget (% of training rows)")
    ax.set_ylabel("Drop in share of target-attack\nrows flagged")
    ax.set_title(f"{ds.upper()}: attack strength, averaged over detectors")
    ax.legend(frameon=False)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(F, f"{ds}_fig1_budget.png"), dpi=200)

    # ---- Fig 2: does clean performance predict robustness? -----------------------------------
    adv = pois[(pois.attack == pois.attack.unique()[-1]) & (pois.budget == a.budget)]
    if "adaptive" in pois.attack.unique():
        adv = pois[(pois.attack == "adaptive") & (pois.budget == a.budget)]
    x = clean.groupby("detector")["event_f1"].mean()
    y = adv.groupby("detector")["drop"].mean()
    fig, ax = plt.subplots(figsize=(4.8, 3.6))
    ax.scatter(x.reindex(y.index), y)
    for det in y.index:
        ax.annotate(det, (x.get(det), y[det]), fontsize=8, xytext=(3, 3), textcoords="offset points")
    ax.set_xlabel("Clean event F1")
    ax.set_ylabel(f"Recall drop at {a.budget:.0%} budget")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(F, f"{ds}_fig2_clean_vs_robust.png"), dpi=200)

# ---- Table B / Fig 3: defences -------------------------------------------------------------
if os.path.exists(def_p):
    dfn = pd.read_csv(def_p)
    dfn = dfn[np.isclose(dfn["quantile"], a.quantile)]
    tb = (dfn.groupby(["attack", "defense"])[["recall_target", "row_recall_target", "false_alarms_per_day",
                                               "removed_frac", "train_s"]]
          .mean().round(3).reset_index())
    tb.to_markdown(os.path.join(R, f"{ds}_tableB_defenses.md"), index=False)
    print(tb.to_string(index=False))
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    for atk, g in dfn[dfn.attack != "none"].groupby("attack"):
        m = g.groupby("defense")[["recall_target", "false_alarms_per_day"]].mean()
        ax.scatter(m["false_alarms_per_day"], m["recall_target"], label=atk)
        for dfs, r in m.iterrows():
            ax.annotate(dfs, (r.false_alarms_per_day, r.recall_target), fontsize=7,
                        xytext=(3, 3), textcoords="offset points")
    ax.set_xlabel("False alarms per day")
    ax.set_ylabel("Target event recall")
    ax.legend(frameon=False)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(F, f"{ds}_fig3_defenses.png"), dpi=200)

print(f"\nTables in {R}, figures in {F}")
