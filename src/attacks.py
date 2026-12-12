"""Training-time poisoning attacks.

Threat model (see paper section 3): the attacker can append rows to the most
recent part of the training window (e.g. via a compromised historian) and wants
a planned set of *target* attacks to go undetected later. Budget = poisoned rows
as a share of the clean training rows.

Methods
- random     : copies of randomly chosen rows from the target attacks
               (baseline, as in Ozbek et al. 2026)
- similarity : target-attack rows closest to the clean training centroid
               (second baseline)
- frog       : "boiling frog" drift; per target attack, recent normal data slowly
               moves towards that attack's rows, then replays them
- adaptive   : ours; starts from frog, then optimises the poison to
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

ATTACKS = ["none", "random", "similarity", "frog", "adaptive"]


def split_events(y_test: np.ndarray, seed: int = 0, target_frac: float = 0.5):
    """Split attack events into target (attacker poisons for these) and held-out."""
    ev = segments(y_test)
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(ev))
    k = max(1, int(round(len(ev) * target_frac)))
    return sorted(idx[:k].tolist()), sorted(idx[k:].tolist())


def _target_rows(test, y_test, target_events):
    ev = segments(y_test)
    rows = np.concatenate([np.arange(*ev[i]) for i in target_events])
    return test[rows]


def _target_events(test, y_test, target_events):
    ev = segments(y_test)
    return [test[ev[i][0]:ev[i][1]] for i in target_events]


def _frog(train, events, n_p, inv: Invariants | None, replay: float = 0.3):
    """Boiling-frog drift, one slice of the budget per target attack.

    Each slice starts from recent normal data and drifts, row by row, towards the rows of
    one target attack; its last `replay` share repeats that attack's rows. (An earlier
    version drifted every slice towards the mean of all target attacks, a point that matches
    none of them, and then projected onto all invariants, which removed the attack signal.)
    """
    k = len(events)
    sizes = [n_p // k + (1 if i < n_p % k else 0) for i in range(k)]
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


def _adaptive(train, events, n_p, inv, surrogate, seed, steps=300, lr=0.01, lam_stealth=0.01, lam_smooth=1.0):
    torch.manual_seed(seed)
    P0 = _frog(train, events, n_p, inv)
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
        cover = (-torch.logsumexp(-d / 0.01, dim=1) * 0.01).mean()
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


def poison(data: dict, method: str, budget: float, target_events: list[int], seed: int = 0,
           inv: Invariants | None = None, surrogate=None) -> tuple[np.ndarray, int]:
    """Return (poisoned training set, number of poison rows). Poison is appended at the end."""
    train, test, y = data["train"], data["test"], data["y_test"]
    if method == "none" or budget <= 0:
        return train, 0
    n_p = max(1, int(round(budget * len(train))))
    T = _target_rows(test, y, target_events)
    events = _target_events(test, y, target_events)
    rng = np.random.default_rng(seed)

    if method == "random":
        P = T[rng.choice(len(T), n_p, replace=n_p > len(T))]
    elif method == "similarity":
        dist = np.linalg.norm(T - train.mean(axis=0), axis=1)
        order = np.argsort(dist)
        P = T[order[np.arange(n_p) % len(order)]]
    elif method == "frog":
        P = _frog(train, events, n_p, inv)
    elif method == "adaptive":
        if inv is None or surrogate is None:
            raise ValueError("adaptive attack needs invariants and a surrogate model")
        P = _adaptive(train, events, n_p, inv, surrogate, seed)
    else:
        raise ValueError(f"unknown attack {method}; choose from {ATTACKS}")
    return np.vstack([train, P.astype(np.float32)]), n_p
