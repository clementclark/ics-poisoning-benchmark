"""Step 8: cross-plant figures (HAI, SWaT, WADI) for the paper.

    python scripts/07_cross_plant_figures.py --quantile 0.999

Needs results/{hai,swat,wadi}_{clean,poison,defense}.csv. A detector whose clean share of target
samples flagged is zero on a plant (WADI autoencoder at q=0.999) is shown as "at floor".
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

import _common

p = argparse.ArgumentParser()
p.add_argument("--quantile", type=float, default=0.999)
p.add_argument("--budget", type=float, default=0.05)
p.add_argument("--datasets", default="hai,swat,wadi")
a = p.parse_args()
R, F = _common.RESULTS, _common.FIGURES
os.makedirs(F, exist_ok=True)
DS = a.datasets.split(",")
DSN = {"hai": "HAI", "swat": "SWaT", "wadi": "WADI"}
DETS = ["pca", "ae", "lstm_ae", "ocsvm", "knn"]
NAMES = {"pca": "PCA", "ae": "Autoencoder", "lstm_ae": "LSTM AE", "ocsvm": "One-class SVM", "knn": "kNN"}
ATTACKS = ["random", "similarity", "frog", "adaptive"]
COLORS = {"random": "#257de0", "similarity": "#f47230", "frog": "#00b894", "adaptive": "#f2a600"}
MARKERS = {"random": "o", "similarity": "s", "frog": "^", "adaptive": "D"}
LBL = {"random": "random replay", "similarity": "similarity", "frog": "boiling frog", "adaptive": "heuristic", "none": "none"}
INK, GRID = "#333333", "#e6e6e6"
plt.rcParams.update({"font.size": 8, "axes.edgecolor": "#999999", "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False})
M = "row_recall_target"


def load(ds, kind):
    f = os.path.join(R, f"{ds}_{kind}.csv")
    if not os.path.exists(f):
        return None
    d = pd.read_csv(f)
    return d[np.isclose(d["quantile"], a.quantile)]


clean = {ds: load(ds, "clean") for ds in DS}
pois = {ds: load(ds, "poison") for ds in DS}
defn = {ds: load(ds, "defense") for ds in DS}

# ---- Figure A: share of target samples flagged, relative to clean, vs budget -----------------
fig, axes = plt.subplots(len(DS), len(DETS), figsize=(7.0, 1.55 * len(DS) + 0.5), sharex=True, sharey=True)
for i, ds in enumerate(DS):
    for j, det in enumerate(DETS):
        ax = axes[i, j]
        base = clean[ds].loc[clean[ds].detector == det, M].mean()
        ax.axhline(1, color="#777777", ls="--", lw=1)
        ax.axhline(0, color="#bbbbbb", lw=0.6)
        ax.grid(color=GRID, lw=0.5)
        if i == 0:
            ax.set_title(NAMES[det], fontsize=8.5, color=INK)
        if j == 0:
            ax.set_ylabel(f"{DSN[ds]}\nrelative to clean", fontsize=8)
        if i == len(DS) - 1:
            ax.set_xlabel("Budget (%)", fontsize=7.5)
        ax.set_xticks([1, 3, 5, 10])
        if base <= 0:
            ax.text(5.5, 0.6, "at floor\n(clean = 0)", ha="center", va="center", fontsize=7, color="#777777")
            continue
        for atk in ATTACKS:
            m = pois[ds][(pois[ds].detector == det) & (pois[ds].attack == atk)].groupby("budget")[M].mean() / base
            ax.plot(m.index * 100, m.values, color=COLORS[atk], marker=MARKERS[atk], ms=3.5, lw=1.4, label=LBL[atk])
axes[0, 0].set_ylim(-0.05, 1.75)
hs = [Line2D([], [], color=COLORS[k], marker=MARKERS[k], ms=4, lw=1.4, label=LBL[k]) for k in ATTACKS]
hs.append(Line2D([], [], color="#777777", ls="--", lw=1, label="clean"))
fig.legend(handles=hs, loc="lower center", ncol=5, frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, -0.01))
fig.tight_layout(rect=(0, 0.05, 1, 1))
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(F, f"cross_fig_budget_rows.{ext}"), dpi=300)

# ---- Figure B: clean event F1 vs share of target samples still flagged under replay ----------
PM = {"hai": "o", "swat": "s", "wadi": "^"}
DC = {"pca": "#257de0", "ae": "#f47230", "lstm_ae": "#00b894", "ocsvm": "#f2a600", "knn": "#8e44ad"}
fig, ax = plt.subplots(figsize=(4.8, 3.0))
for ds in DS:
    c, pp = clean[ds], pois[ds]
    for det in DETS:
        base = c.loc[c.detector == det, M].mean()
        if base <= 0:
            continue
        r = pp[(pp.detector == det) & (pp.attack == "random") & np.isclose(pp.budget, a.budget)][M].mean() / base
        ax.scatter(c.loc[c.detector == det, "event_f1"].mean(), r, marker=PM[ds], color=DC[det], s=40,
                   edgecolor="white", linewidth=0.8, zorder=3)
ax.axhline(1, color="#777777", ls="--", lw=1)
ax.set_xlabel("Clean event F1")
ax.set_ylabel(f"Target samples flagged under replay\nat {a.budget:.0%}, relative to clean")
ax.grid(color=GRID, lw=0.6)
hs = [Line2D([], [], marker=PM[d], ls="", color="#555555", ms=6, label=DSN[d]) for d in DS]
hs += [Line2D([], [], marker="o", ls="", color=DC[d], ms=6, label=NAMES[d]) for d in DETS]
ax.legend(handles=hs, frameon=False, fontsize=7, loc="center left", bbox_to_anchor=(1.0, 0.5))
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(F, f"cross_fig_clean_vs_robust.{ext}"), dpi=300)

# ---- Figure C: defences per plant, share of target samples flagged vs false alarms -----------
DEF_M = {"none": "o", "invariant_filter": "s", "reference_filter": "^", "trimmed_loss": "v"}
DEF_N = {"none": "no defence", "invariant_filter": "invariant filter", "reference_filter": "reference filter",
         "trimmed_loss": "trimmed loss"}
ATK_C = {"none": "#777777", "random": COLORS["random"], "adaptive": COLORS["adaptive"]}
dsd = [ds for ds in DS if defn[ds] is not None]
fig, axes = plt.subplots(1, len(dsd), figsize=(7.0, 2.5))
axes = np.atleast_1d(axes)
for ax, ds in zip(axes, dsd):
    c = clean[ds][clean[ds].detector.isin(DETS)]
    pp = pois[ds][np.isclose(pois[ds].budget, a.budget) & pois[ds].attack.isin(["random", "adaptive"])].copy()
    pp["defense"] = "none"
    d = pd.concat([defn[ds][defn[ds].detector.isin(DETS)], pp[defn[ds].columns]])
    ax.scatter(c.false_alarms_per_day.mean(), c[M].mean(), marker="*", s=120, color="#333333", zorder=4)
    for atk in ATK_C:
        g = d[d.attack == atk].groupby("defense")[["false_alarms_per_day", M]].mean()
        for dfs, r in g.iterrows():
            ax.scatter(r.false_alarms_per_day, r[M], color=ATK_C[atk], marker=DEF_M[dfs], s=38,
                       edgecolor="white", linewidth=0.8, zorder=3)
    ax.set_title(DSN[ds], fontsize=8.5, color=INK)
    ax.set_xlabel("False alarms per day")
    ax.grid(color=GRID, lw=0.6)
axes[0].set_ylabel("Share of target samples flagged")
hs = [Line2D([], [], marker="*", ls="", color="#333333", ms=9, label="clean, no defence")]
hs += [Line2D([], [], marker="o", ls="", color=ATK_C[k], ms=5, label=f"attack: {LBL[k]}") for k in ATK_C]
hs += [Line2D([], [], marker=DEF_M[k], ls="", color="#555555", ms=5, label=DEF_N[k]) for k in DEF_M]
fig.legend(handles=hs, loc="lower center", ncol=4, frameon=False, fontsize=7, bbox_to_anchor=(0.5, -0.02))
fig.tight_layout(rect=(0, 0.14, 1, 1))
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(F, f"cross_fig_defenses.{ext}"), dpi=300)
print("Cross-plant figures in", F)
