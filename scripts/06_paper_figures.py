"""Step 7: publication figures for the paper (per-detector budget curves, clean vs robust, defences).

    python scripts/06_paper_figures.py --dataset hai --quantile 0.999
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
p.add_argument("--quantile", type=float, default=0.999)
p.add_argument("--budget", type=float, default=0.05)
a = p.parse_args()
R, F, ds = _common.RESULTS, _common.FIGURES, a.dataset
os.makedirs(F, exist_ok=True)

ATTACKS = ["random", "similarity", "frog", "adaptive"]
COLORS = {"random": "#257de0", "similarity": "#f47230", "frog": "#00b894", "adaptive": "#f2a600"}
MARKERS = {"random": "o", "similarity": "s", "frog": "^", "adaptive": "D"}
LBL = {"random": "random replay", "similarity": "similarity", "frog": "boiling frog", "adaptive": "heuristic", "none": "none"}
NAMES = {"pca": "PCA", "ae": "Autoencoder", "lstm_ae": "LSTM autoencoder", "ocsvm": "One-class SVM", "knn": "kNN"}
INK, GRID = "#333333", "#e6e6e6"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#999999", "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False})


def q(df):
    return df[np.isclose(df["quantile"], a.quantile)]


clean = q(pd.read_csv(os.path.join(R, f"{ds}_clean.csv")))
pois = q(pd.read_csv(os.path.join(R, f"{ds}_poison.csv")))
dets = [d for d in NAMES if d in pois.detector.unique()]

# ---- Figure 1: target event recall vs budget, one panel per detector -------------------------
ncol = 3
nrow = int(np.ceil((len(dets) + 1) / ncol))
fig, axes = plt.subplots(nrow, ncol, figsize=(6.4, 2.1 * nrow), sharey=True)
axes = np.atleast_1d(axes).ravel()
for ax, det in zip(axes, dets):
    c = clean[clean.detector == det]["recall_target"]
    ax.axhspan(c.mean() - c.std(), c.mean() + c.std(), color="#f0f0f0", lw=0)
    ax.axhline(c.mean(), color="#777777", ls="--", lw=1.2, label="clean (mean, ±1 sd)")
    for atk in ATTACKS:
        m = pois[(pois.detector == det) & (pois.attack == atk)].groupby("budget")["recall_target"].mean()
        ax.plot(m.index * 100, m.values, color=COLORS[atk], marker=MARKERS[atk], ms=4.5, lw=1.6, label=LBL[atk])
    ax.set_title(NAMES[det], fontsize=9, color=INK)
    ax.set_xticks([1, 3, 5, 10])
    ax.grid(color=GRID, lw=0.6)
    ax.set_xlabel("Budget (% of training rows)", fontsize=8)
for i in range(0, len(axes), ncol):
    axes[i].set_ylabel("Target event recall")
h, l = axes[0].get_legend_handles_labels()
for ax in axes[len(dets):]:
    ax.axis("off")
axes[-1].legend(h, l, loc="center", frameon=False, fontsize=8.5)
fig.tight_layout()
fig.savefig(os.path.join(F, f"{ds}_paper_fig1_budget.png"), dpi=300, bbox_inches="tight")
fig.savefig(os.path.join(F, f"{ds}_paper_fig1_budget.pdf"), bbox_inches="tight")

# ---- Figure 2: loss of target recall per detector, ordered by clean event F1 --------------
f1 = clean.groupby("detector")["event_f1"].mean()[dets].sort_values()
base = clean.groupby("detector")["recall_target"].mean()
fig, ax = plt.subplots(figsize=(4.6, 2.8))
ax.axvline(0, color="#999999", lw=0.8)
ys = np.arange(len(f1))
offs = dict(zip(ATTACKS, [-0.24, -0.08, 0.08, 0.24]))
for atk in ATTACKS:
    g = pois[(pois.attack == atk) & np.isclose(pois.budget, a.budget)].groupby("detector")["recall_target"].mean()
    drop = (base[f1.index] - g[f1.index]) / base[f1.index] * 100
    ax.scatter(drop.values, ys + offs[atk], color=COLORS[atk], marker=MARKERS[atk], s=30, label=LBL[atk],
               edgecolor="white", linewidth=0.8, zorder=3)
ax.set_yticks(ys)
ax.set_yticklabels([f"{NAMES[d]} (F1 {f1[d]:.2f})" for d in f1.index])
ax.set_xlabel(f"Loss of target event recall at {a.budget:.0%} budget (%)")
ax.grid(axis="x", color=GRID, lw=0.6)
ax.legend(frameon=False, fontsize=7.5, loc="lower right")
fig.tight_layout()
fig.savefig(os.path.join(F, f"{ds}_paper_fig2_clean_vs_robust.png"), dpi=300)
fig.savefig(os.path.join(F, f"{ds}_paper_fig2_clean_vs_robust.pdf"))

# ---- Figure 3: defences, recall vs false alarms ----------------------------------------------
dpath = os.path.join(R, f"{ds}_defense.csv")
if os.path.exists(dpath):
    dfn = q(pd.read_csv(dpath))
    dfn = dfn[dfn.detector.isin(dets)]
    cl = clean[clean.detector.isin(dets)]
    DEF_M = {"none": "o", "invariant_filter": "s", "reference_filter": "^", "trimmed_loss": "v"}
    DEF_N = {"none": "no defence", "invariant_filter": "invariant filter",
             "reference_filter": "reference filter", "trimmed_loss": "trimmed loss"}
    ATK_C = {"none": "#777777", "random": COLORS["random"], "adaptive": COLORS["adaptive"]}
    fig, ax = plt.subplots(figsize=(5.6, 3.2))
    ax.scatter(cl["false_alarms_per_day"].mean(), cl["recall_target"].mean(), marker="*", s=140,
               color="#333333", zorder=4, label="clean, no defence")
    for atk in ["none", "random", "adaptive"]:
        g = dfn[dfn.attack == atk].groupby("defense")[["false_alarms_per_day", "recall_target"]].mean()
        for dfs, r in g.iterrows():
            ax.scatter(r.false_alarms_per_day, r.recall_target, color=ATK_C[atk], marker=DEF_M[dfs], s=44,
                       edgecolor="white", linewidth=0.8, zorder=3)
    from matplotlib.lines import Line2D
    hs = [Line2D([], [], marker="*", ls="", color="#333333", ms=10, label="clean, no defence")]
    hs += [Line2D([], [], marker="o", ls="", color=ATK_C[k], ms=6, label=f"attack: {LBL[k]}") for k in ATK_C]
    hs += [Line2D([], [], marker=DEF_M[k], ls="", color="#555555", ms=6, label=DEF_N[k]) for k in DEF_M]
    ax.legend(handles=hs, frameon=False, fontsize=7, loc="center left", bbox_to_anchor=(1.0, 0.5))
    ax.set_xlabel("False alarms per day")
    ax.set_ylabel("Target event recall")
    ax.grid(color=GRID, lw=0.6)
    fig.tight_layout()
    fig.savefig(os.path.join(F, f"{ds}_paper_fig3_defenses.png"), dpi=300)
    fig.savefig(os.path.join(F, f"{ds}_paper_fig3_defenses.pdf"))
print("Paper figures in", F)
