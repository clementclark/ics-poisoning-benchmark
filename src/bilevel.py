"""Optimised (bilevel) poisoning of the PCA detector.

Reviewer 3 of the Computers & Security reports noted that our heuristic attack does not model
how the victim is retrained, so it is not the bilevel poisoning problem of Biggio et al. (2012)
and Munoz-Gonzalez et al. (2017). PCA has a closed-form fit, so we can differentiate through it.

Inner problem (the victim): fit PCA on the standardised poisoned training set. The principal
subspace is spanned by the top eigenvectors V of the covariance of the standardised data; this
depends on the poison and is differentiable through torch.linalg.eigh.

Outer problem (the attacker): choose the poison P to minimise the mean squared projection error
(the SPE / Q statistic the detector scores) of the target-attack samples the attacker can see,
so that the retrained PCA reconstructs the attack well and stops flagging it. The poison stays
plausible: actuators are snapped to observed states and every value is clipped to the training
range. In the disjoint setting the attacker only sees the first half of each target event; the
paper evaluates the resulting poison on the held-out second half with the real detector.

This attack targets the PCA subspace directly. It is deterministic given the seed and runs in
well under a minute on a laptop CPU.
"""
from __future__ import annotations

import numpy as np
import torch

from .attacks import source_ranges, _events_from, _replay_seg
from .invariants import Invariants


def _clean_pca_k(Zc: np.ndarray, var: float = 0.95) -> int:
    """Number of components explaining `var` of the variance of the clean standardised data."""
    cov = np.cov(Zc, rowvar=False)
    w = np.sort(np.linalg.eigvalsh(cov))[::-1]
    w = np.clip(w, 0, None)
    frac = np.cumsum(w) / max(w.sum(), 1e-12)
    return int(np.searchsorted(frac, var) + 1)


def bilevel_pca(data: dict, n_p: int, target_events: list[int], seed: int = 0,
                source: str = "split", split_frac: float = 0.5, steps: int = 200, lr: float = 0.02,
                var: float = 0.95, init: str = "replay_seg") -> np.ndarray:
    """Return n_p poison rows that minimise the retrained PCA's SPE on the attacker's target rows."""
    train = np.asarray(data["train"], dtype=np.float64)
    test = data["test"]
    ranges = source_ranges(data["y_test"], target_events, source, split_frac)
    if not ranges:
        raise ValueError("no target event long enough to build poison from")
    events = _events_from(test, ranges)
    T = np.vstack(events).astype(np.float64)

    # standardise by clean training statistics (as the detector does before PCA)
    mu = train.mean(axis=0)
    sd = np.maximum(train.std(axis=0), 1e-3)
    Zc = (train - mu) / sd
    Zt = torch.tensor((T - mu) / sd, dtype=torch.float32)
    k = max(1, min(_clean_pca_k(Zc, var), train.shape[1] - 1))

    # fixed part of the covariance from the clean training data
    Zc_t = torch.tensor(Zc, dtype=torch.float32)
    Sc = Zc_t.t() @ Zc_t
    N = len(train) + n_p

    inv = Invariants().fit(train, data["actuators"])
    P0 = _replay_seg(events, n_p) if init == "replay_seg" else T[np.arange(n_p) % len(T)]
    Zp = torch.tensor((np.asarray(P0, dtype=np.float64) - mu) / sd, dtype=torch.float32, requires_grad=True)
    lo = torch.tensor((inv.lo - mu) / sd, dtype=torch.float32)
    hi = torch.tensor((inv.hi - mu) / sd, dtype=torch.float32)
    opt = torch.optim.Adam([Zp], lr=lr)

    for step in range(steps):
        opt.zero_grad()
        cov = (Sc + Zp.t() @ Zp) / N
        cov = 0.5 * (cov + cov.t())
        evals, evecs = torch.linalg.eigh(cov)      # ascending
        V = evecs[:, -k:]                           # top-k eigenvectors
        resid = Zt - Zt @ V @ V.t()
        loss = (resid ** 2).sum(dim=1).mean()       # mean SPE of the target rows
        loss.backward()
        opt.step()
        with torch.no_grad():
            Zp.clamp_(lo, hi)
            if (step + 1) % 25 == 0:
                P = Zp.detach().numpy() * sd + mu
                Zp.copy_(torch.tensor((inv.project_states(P) - mu) / sd, dtype=torch.float32))
    P = Zp.detach().numpy() * sd + mu
    return inv.project_states(P).astype(np.float32)
