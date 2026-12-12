"""Process invariants mined from clean data.

They serve two purposes:
1. the adaptive attack projects its poison onto them, so poisoned rows look
   physically plausible;
2. the sanitisation defence drops training rows that break them.

Mined rules (simple on purpose, easy to explain in the paper):
- value range per signal (with a small margin);
- allowed discrete states for actuators (pumps, valves);
- maximum step change per signal between consecutive rows;
- strong linear relations between pairs of sensors (|r| > corr_min).
"""
from __future__ import annotations

import numpy as np


class Invariants:
    def __init__(self, margin=0.02, corr_min=0.97, max_pairs=30, k_sigma=4.0, step_q=0.999):
        self.margin, self.corr_min, self.max_pairs = margin, corr_min, max_pairs
        self.k_sigma, self.step_q = k_sigma, step_q

    def fit(self, X: np.ndarray, actuators: np.ndarray):
        X = np.asarray(X, dtype=np.float64)
        self.lo = X.min(axis=0) - self.margin
        self.hi = X.max(axis=0) + self.margin
        self.act = np.asarray(actuators, dtype=int)
        self.states = {int(j): np.unique(np.round(X[:, j], 4)) for j in self.act}
        self.max_step = np.quantile(np.abs(np.diff(X, axis=0)), self.step_q, axis=0) * 1.5 + 1e-6
        self.max_step[self.act] = np.inf  # actuators may switch state in one step

        sensors = [j for j in range(X.shape[1]) if j not in set(self.act.tolist())]
        self.pairs = []
        if len(sensors) > 1:
            C = np.corrcoef(X[:, sensors].T)
            C = np.nan_to_num(C)
            cand = []
            for a in range(len(sensors)):
                for b in range(a + 1, len(sensors)):
                    if abs(C[a, b]) >= self.corr_min:
                        cand.append((abs(C[a, b]), sensors[a], sensors[b]))
            for _, i, j in sorted(cand, reverse=True)[: self.max_pairs]:
                slope, icpt = np.polyfit(X[:, i], X[:, j], 1)
                resid = X[:, j] - (slope * X[:, i] + icpt)
                self.pairs.append((i, j, slope, icpt, resid.std() + 1e-6))
        return self

    def violations(self, X: np.ndarray) -> np.ndarray:
        """Number of broken rules per row."""
        X = np.asarray(X, dtype=np.float64)
        v = ((X < self.lo) | (X > self.hi)).sum(axis=1)
        for j, st in self.states.items():
            v += (np.min(np.abs(X[:, [j]] - st[None, :]), axis=1) > 0.01).astype(int)
        step = np.vstack([np.zeros((1, X.shape[1])), np.abs(np.diff(X, axis=0))])
        v += (step > self.max_step).sum(axis=1)
        for i, j, a, b, sd in self.pairs:
            v += (np.abs(X[:, j] - (a * X[:, i] + b)) > self.k_sigma * sd).astype(int)
        return v

    def project_states(self, X: np.ndarray) -> np.ndarray:
        """Snap actuator columns (pumps, valves) to the nearest state seen in training."""
        X = np.array(X, dtype=np.float64)
        for j, st in self.states.items():
            X[:, j] = st[np.argmin(np.abs(X[:, [j]] - st[None, :]), axis=1)]
        return X.astype(np.float32)

    def project(self, X: np.ndarray, sequential: bool = True) -> np.ndarray:
        """Move rows to the nearest point that satisfies the rules (approximately)."""
        X = np.array(X, dtype=np.float64)
        X = np.clip(X, self.lo, self.hi)
        for j, st in self.states.items():
            X[:, j] = st[np.argmin(np.abs(X[:, [j]] - st[None, :]), axis=1)]
        for i, j, a, b, sd in self.pairs:
            pred = a * X[:, i] + b
            X[:, j] = pred + np.clip(X[:, j] - pred, -self.k_sigma * sd * 0.9, self.k_sigma * sd * 0.9)
        if sequential and len(X) > 1:
            for t in range(1, len(X)):
                X[t] = X[t - 1] + np.clip(X[t] - X[t - 1], -self.max_step * 0.9, self.max_step * 0.9)
        return X.astype(np.float32)
