"""Training-time poisoning attacks.

Threat model (see paper section 3): the attacker can append rows to the most
recent part of the training window (e.g. via a compromised historian) and wants
a planned set of *target* attacks to go undetected later. Budget = poisoned rows
as a share of the clean training rows.

Poison source (revision): by default poison is built from the target attack rows that are
later scored ("test", an upper bound). With source="split" the poison comes from the first
half of each target attack only, and those rows are not scored, so poison and scored rows
are disjoint. noise > 0 adds sensor-noise-calibrated jitter on top.

Methods
- random     : copies of randomly chosen rows from the target attacks
               (baseline, as in Ozbek et al. 2026)
- similarity : target-attack rows closest to the clean training centroid
               (second baseline)
- frog       : "boiling frog" drift; per target attack, recent normal data slowly
               moves towards that attack's rows, then replays them
- replay_seg : contiguous replay; whole stretches of each target attack, in time order,
               budget in proportion to event length (keeps the temporal structure that
               window-based detectors such as the LSTM autoencoder rely on)
- adaptive   : ours, a constrained heuristic (not a bilevel optimiser); starts from frog, then optimises the poison to
               (a) cover the target-attack rows, (b) look normal to a surrogate
               autoencoder, (c) stay smooth in time; pumps and valves are kept
               in states they can really take. It does NOT force the poison
               onto the mined invariants: poison that obeys them cannot teach a
               detector to accept attacks that break them (see paper, RQ4).

The adaptive attack is a practical approximation of the bilevel poisoning
problem. Replacing it with a true bilevel / influence-based optimiser is a
natural extension and would strengthen the paper.
"""
from __future__ import annotations

import numpy as np
import torch

from .invariants import Invariants
from .metrics import segments

ATTACKS = ["none", "random", "similarity", "frog", "adaptive", "replay_seg", "bilevel_pca"]


def split_events(y_test: np.ndarray, seed: int = 0, target_frac: float = 0.5, n_targets: int = 0):
    """Split attack events into target (attacker poisons for these) and held-out.

    n_targets > 0 fixes the number of target events (used by the subspace experiment);
    otherwise a share target_frac of the events becomes targets."""
    ev = segments(y_test)
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(ev))
    k = min(len(ev), n_targets) if n_targets > 0 else max(1, int(round(len(ev) * target_frac)))
    return sorted(idx[:k].tolist()), sorted(idx[k:].tolist())


SOURCES = ["test", "split"]


def source_ranges(y_test, target_events, source: str = "test", split_frac: float = 0.5):
    """Index ranges [a, b) of the test rows the attacker builds poison from, one per target event.

    source="test" : the whole target event (the original protocol; poison then contains
                    copies of rows that are scored later, an upper bound on attack strength).
    source="split": only the first split_frac of each target event. These rows are left
                    out of scoring, so poison and scored rows are disjoint: the attacker
                    knows how the attack starts but not the readings it is scored on.
    """
    ev = segments(y_test)
    out = []
    for i in target_events:
        a, b = ev[i]
        if source == "split":
            n = int((b - a) * split_frac)
            if n < 1 or b - (a + n) < 1:   # event too short to split: build no poison from it
                continue
            out.append((a, a + n))
        elif source == "test":
            out.append((a, b))
        else:
            raise ValueError(f"unknown poison source {source}; choose from {SOURCES}")
    return out


def scored_mask(y_test, target_events, source: str = "test", split_frac: float = 0.5):
    """Boolean mask of test rows that are scored (rows used as poison source are left out)."""
    keep = np.ones(len(y_test), dtype=bool)
    if source == "split":
        for a, b in source_ranges(y_test, target_events, source, split_frac):
            keep[a:b] = False
    return keep


def _events_from(test, ranges):
    return [test[a:b] for a, b in ranges]


def _alloc(sizes_src, n_p, how: str = "equal"):
    """Split the budget n_p over target events: equally, or in proportion to event length."""
    k = len(sizes_src)
    if how == "length":
        w = np.asarray(sizes_src, dtype=float)
        raw = n_p * w / w.sum()
        out = np.floor(raw).astype(int)
        for i in np.argsort(-(raw - out))[: n_p - out.sum()]:
            out[i] += 1
        return out.tolist()
    if how != "equal":
        raise ValueError("alloc must be 'equal' or 'length'")
    return [n_p // k + (1 if i < n_p % k else 0) for i in range(k)]


def _noise_scale(train, actuators):
    """Per-sensor noise level: std of first differences on clean training data / sqrt(2)."""
    sd = np.diff(train, axis=0).std(axis=0) / np.sqrt(2)
    sd[np.asarray(actuators, dtype=int)] = 0.0
    return sd


def _frog(train, events, n_p, inv: Invariants | None, replay: float = 0.3, alloc: str = "equal"):
    """Boiling-frog drift, one slice of the budget per target attack.

    Each slice starts from recent normal data and drifts, row by row, towards the rows of
    one target attack; its last `replay` share repeats that attack's rows. (An earlier
    version drifted every slice towards the mean of all target attacks, a point that matches
    none of them, and then projected onto all invariants, which removed the attack signal.)
    """
    sizes = _alloc([len(E) for E in events], n_p, alloc)
    out, start = [], len(train)
    for E, m in zip(events, sizes):
        if m == 0:
            continue
        start -= m
        base = train[max(0, start):max(0, start) + m]
        if len(base) < m:
            base = train[np.arange(m) % len(train)]
        tgt = E[np.arange(m) % len(E)]
        n_drift = max(1, int(round(m * (1 - replay))))
        alpha = np.ones((m, 1))
        alpha[:n_drift, 0] = np.linspace(0, 1, n_drift)
        out.append((1 - alpha) * base + alpha * tgt)
    P = np.vstack(out)
    return inv.project_states(P) if inv is not None else P.astype(np.float32)


def _adaptive(train, events, n_p, inv, surrogate, seed, steps=300, lr=0.01, lam_stealth=0.01, lam_smooth=1.0,
              alloc="equal", tau=0.01):
    torch.manual_seed(seed)
    P0 = _frog(train, events, n_p, inv, alloc=alloc)
    P = torch.tensor(P0, dtype=torch.float32, requires_grad=True)
    rng = np.random.default_rng(seed)
    # aim at the real target rows. (An earlier version first projected them onto all mined
    # invariants, which moved them back to normal operation, so the poison taught the
    # detector nothing about the attacks.)
    T = np.vstack(events)
    Tt = torch.tensor(T[rng.choice(len(T), min(len(T), 2000), replace=False)], dtype=torch.float32)
    opt = torch.optim.Adam([P], lr=lr)
    net_dev = next(surrogate.net.parameters()).device
    for step in range(steps):
        opt.zero_grad()
        # (a) coverage: each target row should have a poison row close to it (soft-min distance)
        d = torch.cdist(Tt, P) ** 2
        # softmin_tau(d) = -tau * log sum_p exp(-d_p / tau), a smooth lower bound of min_p d_p
        cover = (-torch.logsumexp(-d / tau, dim=1) * tau).mean()
        # (b) stealth: poison should look normal to a model trained on clean data
        stealth = surrogate.score_torch(P.to(net_dev)).mean().cpu()
        # (c) smoothness in time, so the drift has no sudden jumps
        smooth = ((P[1:] - P[:-1]) ** 2).mean()
        loss = cover + lam_stealth * stealth + lam_smooth * smooth
        loss.backward()
        opt.step()
        if (step + 1) % 25 == 0:  # keep pumps and valves in states they can really take
            with torch.no_grad():
                P.copy_(torch.tensor(inv.project_states(P.detach().numpy())))
    return inv.project_states(P.detach().numpy())


def _replay_seg(events, n_p):
    """Contiguous replay: budget split in proportion to event length; each event's rows are
    repeated in their original order, so windows over the poison look like real attack windows."""
    out = []
    for E, m in zip(events, _alloc([len(E) for E in events], n_p, "length")):
        if m > 0:
            out.append(E[np.arange(m) % len(E)])
    return np.vstack(out)


def make_poison(data: dict, method: str, n_p: int, target_events: list[int], seed: int = 0,
                inv: Invariants | None = None, surrogate=None, source: str = "test", noise: float = 0.0,
                alloc: str = "equal", lam_stealth: float = 0.01, lam_smooth: float = 1.0,
                split_frac: float = 0.5) -> np.ndarray:
    """Return n_p poison rows (in time order)."""
    train, test, y = data["train"], data["test"], data["y_test"]
    ranges = source_ranges(y, target_events, source, split_frac)
    if not ranges:
        raise ValueError("no target event long enough to build poison from")
    events = _events_from(test, ranges)
    T = np.vstack(events)
    rng = np.random.default_rng(seed)

    if method == "random":
        P = T[rng.choice(len(T), n_p, replace=n_p > len(T))]
    elif method == "replay_seg":
        P = _replay_seg(events, n_p)
    elif method == "similarity":
        dist = np.linalg.norm(T - train.mean(axis=0), axis=1)
        order = np.argsort(dist)
        P = T[order[np.arange(n_p) % len(order)]]
    elif method == "frog":
        P = _frog(train, events, n_p, inv, alloc=alloc)
    elif method == "bilevel_pca":
        from .bilevel import bilevel_pca
        return bilevel_pca(data, n_p, target_events, seed=seed, source=source, split_frac=split_frac)
    elif method == "adaptive":
        if inv is None or surrogate is None:
            raise ValueError("adaptive attack needs invariants and a surrogate model")
        P = _adaptive(train, events, n_p, inv, surrogate, seed, alloc=alloc,
                      lam_stealth=lam_stealth, lam_smooth=lam_smooth)
    else:
        raise ValueError(f"unknown attack {method}; choose from {ATTACKS}")
    P = np.asarray(P, dtype=np.float64)
    if noise > 0:
        # sensor-noise-calibrated jitter, so poison rows are not exact copies of attack rows
        P = P + rng.normal(size=P.shape) * (noise * _noise_scale(train, data["actuators"]))
        if inv is not None:
            P = inv.project_states(P)
    return P.astype(np.float32)


def poison(data: dict, method: str, budget: float, target_events: list[int], seed: int = 0,
           inv: Invariants | None = None, surrogate=None, **kw) -> tuple[np.ndarray, int]:
    """Return (poisoned training set, number of poison rows). Poison is appended at the end."""
    train = data["train"]
    if method == "none" or budget <= 0:
        return train, 0
    n_p = max(1, int(round(budget * len(train))))
    P = make_poison(data, method, n_p, target_events, seed=seed, inv=inv, surrogate=surrogate, **kw)
    return np.vstack([train, P]), n_p
