"""Low-cost defences against training-data poisoning.

All defences assume the operator holds a *trusted reference*: an older slice of
training data known to be clean (here, the first half of the clean training
set). The attacker only touches the most recent data.

- none              : train on the received data as is
- invariant_filter  : drop training rows that break invariants mined on the reference
- reference_filter  : drop rows that at least 2 of 3 simple detectors (PCA,
                      IForest, HBOS) trained on the reference flag as anomalous
- trimmed_loss      : deep models ignore the highest-loss 10% of each batch
                      (applied in detectors.make; no effect on classic models)
"""
from __future__ import annotations

import numpy as np

from .detectors import PCAResidual, PyODDetector
from .invariants import Invariants

DEFENSES = ["none", "invariant_filter", "reference_filter", "trimmed_loss"]


def reference_slice(data: dict, frac: float = 0.5) -> np.ndarray:
    """First half of EACH training recording period, so the reference covers every operating regime."""
    X = data["train"]
    bounds = list(data.get("train_bounds", [0])) + [len(X)]
    parts = [X[a:a + int((b - a) * frac)] for a, b in zip(bounds[:-1], bounds[1:])]
    return np.vstack(parts)


def apply(defense: str, X_train: np.ndarray, reference: np.ndarray, actuators, seed: int = 0):
    """Return (filtered training data, share of rows removed)."""
    if defense in ("none", "trimmed_loss"):
        return X_train, 0.0
    if defense == "invariant_filter":
        inv = Invariants().fit(reference, actuators)
        keep = inv.violations(X_train) == 0
    elif defense == "reference_filter":
        votes = np.zeros(len(X_train), dtype=int)
        for name in ("pca", "iforest", "hbos"):
            det = (PCAResidual() if name == "pca" else PyODDetector(name, seed=seed)).fit(reference)
            thr = np.quantile(det.score(reference), 0.995)
            votes += (det.score(X_train) > thr).astype(int)
        keep = votes < 2
    else:
        raise ValueError(f"unknown defence {defense}; choose from {DEFENSES}")
    return X_train[keep], float(1 - keep.mean())
