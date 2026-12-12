"""One experiment = one (dataset, detector, attack, budget, defence, seed) cell."""
from __future__ import annotations

import time

import numpy as np

from . import attacks, defenses, detectors
from .invariants import Invariants
from .metrics import evaluate, segments, threshold_from_val

_cache: dict = {}


def smooth(scores, k: int):
    """Trailing moving average over k rows (uses only past rows, so it works online)."""
    if k <= 1:
        return scores
    s = np.nan_to_num(np.asarray(scores, dtype=np.float64), nan=np.nanmin(scores))
    c = np.cumsum(np.insert(s, 0, 0.0))
    out = np.empty_like(s)
    out[k - 1:] = (c[k:] - c[:-k]) / k
    out[:k - 1] = c[1:k] / np.arange(1, k)
    return out


def _surrogate(data, seed, fast):
    """Grey-box attacker: trains its own dense autoencoder on clean normal data."""
    key = ("surrogate", id(data), seed)
    if key not in _cache:
        _cache[key] = detectors.DenseAE(seed=seed + 1000, epochs=10 if fast else 20).fit(data["train"])
    return _cache[key]


def _attacker_invariants(data):
    key = ("inv", id(data))
    if key not in _cache:
        _cache[key] = Invariants().fit(data["train"], data["actuators"])
    return _cache[key]


def run_one(data: dict, detector: str, attack: str = "none", budget: float = 0.0,
            defense: str = "none", seed: int = 0, quantile: float = 0.995,
            tolerance_s: float = 0.0, fast: bool = False, smooth_rows: int = 3) -> dict:
    target_ev, heldout_ev = attacks.split_events(data["y_test"], seed=seed)

    inv = surrogate = None
    if attack in ("frog", "adaptive"):
        inv = _attacker_invariants(data)
    if attack == "adaptive":
        surrogate = _surrogate(data, seed, fast)

    t0 = time.time()
    X_train, n_poison = attacks.poison(data, attack, budget, target_ev, seed=seed, inv=inv, surrogate=surrogate)
    t_attack = time.time() - t0

    ref = defenses.reference_slice(data)
    X_train, removed = defenses.apply(defense, X_train, ref, data["actuators"], seed=seed)

    trim = 0.1 if defense == "trimmed_loss" else 0.0
    det = detectors.make(detector, seed=seed, trim=trim, fast=fast)
    t0 = time.time()
    det.fit(X_train)
    t_train = time.time() - t0

    thr = threshold_from_val(smooth(det.score(data["val"]), smooth_rows), quantile)
    t0 = time.time()
    s = smooth(det.score(data["test"]), smooth_rows)
    t_score = (time.time() - t0) / len(data["test"]) * 1e3

    kw = dict(threshold=thr, period_s=data["period_s"], tolerance_s=tolerance_s)
    m_all = evaluate(s, data["y_test"], **kw)
    m_tgt = evaluate(s, data["y_test"], events_subset=target_ev, **kw)
    m_hold = evaluate(s, data["y_test"], events_subset=heldout_ev, **kw) if heldout_ev else {}

    # share of rows inside the target attacks that raise an alarm: more sensitive than
    # event recall, which counts an attack as caught after a single alarm
    ev = segments(data["y_test"])
    tgt_rows = np.concatenate([np.arange(*ev[i]) for i in target_ev])
    row_recall_target = float((np.nan_to_num(s[tgt_rows], nan=-np.inf) > thr).mean())

    row = dict(quantile=quantile, detector=detector, attack=attack, budget=budget, defense=defense, seed=seed,
               n_poison=n_poison, removed_frac=removed,
               train_s=t_train, attack_s=t_attack, score_ms_per_row=t_score,
               recall_target=m_tgt["event_recall"], recall_heldout=m_hold.get("event_recall", np.nan),
               ttd_target_s=m_tgt["time_to_detect_s"], row_recall_target=row_recall_target)
    row.update({k: v for k, v in m_all.items()})
    return row
