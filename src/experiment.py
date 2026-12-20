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


def _nn_dist_ratio(P, T_scored, train, val, seed, n=2000):
    """How close the poison is to the rows it must hide: median distance from each scored
    target row to its nearest poison row, divided by the median distance from a clean
    validation row to its nearest clean training row (1 = as close as normal data is to itself)."""
    from sklearn.neighbors import NearestNeighbors
    rng = np.random.default_rng(seed)
    sub = lambda A, m: A[rng.choice(len(A), min(len(A), m), replace=False)]
    d_pt = NearestNeighbors(n_neighbors=1).fit(P).kneighbors(sub(T_scored, n))[0][:, 0]
    d_ref = NearestNeighbors(n_neighbors=1).fit(sub(train, 20000)).kneighbors(sub(val, n))[0][:, 0]
    return float(np.median(d_pt) / max(np.median(d_ref), 1e-9))


def _false_alarms_per_day(alarm, y_tol, normal_days):
    a = np.asarray(alarm, dtype=np.int8)
    d = np.diff(np.concatenate([[0], a, [0]]))
    st, en = np.where(d == 1)[0], np.where(d == -1)[0]
    c = np.cumsum(np.concatenate([[0], y_tol]))
    return float(((c[en] - c[st]) == 0).sum() / normal_days)


def matched_threshold(scores, y, period_s, fa_per_day):
    """Lowest threshold at which the detector raises at most fa_per_day false-alarm segments per
    day on the normal rows of the test period. Uses test labels, so it is an analysis device
    (alarm-matched comparison, as in reviewer request R03), not a deployable threshold."""
    s = np.nan_to_num(np.asarray(scores, dtype=np.float64), nan=-np.inf)
    y = np.asarray(y).astype(np.int8)
    normal_days = max((y == 0).sum() * period_s / 86400.0, 1e-9)
    cand = np.unique(np.quantile(s[(y == 0) & np.isfinite(s)], np.linspace(0.9, 1.0, 401)))
    lo, hi = 0, len(cand) - 1
    while lo < hi:  # false alarms fall (roughly) as the threshold rises
        mid = (lo + hi) // 2
        if _false_alarms_per_day(s > cand[mid], y, normal_days) <= fa_per_day:
            hi = mid
        else:
            lo = mid + 1
    return float(cand[lo])


def run_one(data: dict, detector: str, attack: str = "none", budget: float = 0.0,
            defense: str = "none", seed: int = 0, quantile: float = 0.995,
            tolerance_s: float = 0.0, fast: bool = False, smooth_rows: int = 3,
            source: str = "test", noise: float = 0.0, alloc: str = "equal",
            lam_stealth: float = 0.01, lam_smooth: float = 1.0, val_poison: float = 0.0,
            n_targets: int = 0, canary_drop: float = 0.2, return_model: bool = False) -> dict:
    """One cell. Revision options (defaults reproduce the original protocol):

    source      "test" (poison copies scored target rows) or "split" (poison from the first
                half of each target event; those rows are not scored)
    noise       sensor-noise-calibrated jitter added to the poison (multiples of noise std)
    alloc       budget split over target events for frog/adaptive: "equal" or "length"
    lam_*       adaptive-attack weights
    val_poison  share of the threshold (validation) window the attacker also poisons
    n_targets   fixed number of target events (0 = half of all events)
    defense     also "canary": keep the previous model if the retrained one flags at least
                canary_drop less of a library of past attacks (here: the held-out events)
    """
    target_ev, heldout_ev = attacks.split_events(data["y_test"], seed=seed, n_targets=n_targets)

    inv = surrogate = None
    if attack in ("frog", "adaptive") or (noise > 0 and attack != "none"):
        inv = _attacker_invariants(data)
    if attack == "adaptive":
        surrogate = _surrogate(data, seed, fast)

    akw = dict(source=source, noise=noise, alloc=alloc, lam_stealth=lam_stealth, lam_smooth=lam_smooth)
    t0 = time.time()
    X_train, n_poison = attacks.poison(data, attack, budget, target_ev, seed=seed, inv=inv,
                                       surrogate=surrogate, **akw)
    t_attack = time.time() - t0
    P = X_train[len(data["train"]):] if n_poison else None

    # threshold window; the attacker may poison it too (same poison stream, contiguous chunk)
    val = data["val"]
    if val_poison > 0 and P is not None:
        n_v = max(1, int(round(val_poison * len(val))))
        start = np.random.default_rng(seed + 7).integers(0, max(1, len(P) - n_v + 1))
        chunk = P[start:start + n_v]
        if len(chunk) < n_v:
            chunk = P[np.arange(n_v) % len(P)]
        val = np.vstack([val, chunk])

    ref = defenses.reference_slice(data)
    base_defense = "none" if defense == "canary" else defense
    X_train, removed = defenses.apply(base_defense, X_train, ref, data["actuators"], seed=seed)

    trim = 0.1 if defense == "trimmed_loss" else 0.0
    det = detectors.make(detector, seed=seed, trim=trim, fast=fast)
    t0 = time.time()
    det.fit(X_train)
    t_train = time.time() - t0
    thr = threshold_from_val(smooth(det.score(val), smooth_rows), quantile)

    ev = segments(data["y_test"])
    canary_rejected = np.nan
    if defense == "canary":
        # previous model: same detector trained on the trusted reference slice
        prev = detectors.make(detector, seed=seed, fast=fast).fit(ref)
        thr_prev = threshold_from_val(smooth(prev.score(data["val"]), smooth_rows), quantile)
        lib = np.concatenate([np.arange(*ev[i]) for i in heldout_ev]) if heldout_ev else np.array([], int)
        if len(lib):
            s_new = smooth(det.score(data["test"]), smooth_rows)[lib]
            s_old = smooth(prev.score(data["test"]), smooth_rows)[lib]
            share_new, share_old = (s_new > thr).mean(), (s_old > thr_prev).mean()
            canary_rejected = float(share_new < (1 - canary_drop) * share_old)
            if canary_rejected:
                det, thr = prev, thr_prev

    t0 = time.time()
    s = smooth(det.score(data["test"]), smooth_rows)
    t_score = (time.time() - t0) / len(data["test"]) * 1e3

    # rows the poison was built from are not scored (source="split"); events keep their indices
    keep = attacks.scored_mask(data["y_test"], target_ev, source)
    s_k, y_k = s[keep], data["y_test"][keep]
    kw = dict(threshold=thr, period_s=data["period_s"], tolerance_s=tolerance_s)
    m_all = evaluate(s_k, y_k, **kw)
    m_tgt = evaluate(s_k, y_k, events_subset=target_ev, **kw)
    m_hold = evaluate(s_k, y_k, events_subset=heldout_ev, **kw) if heldout_ev else {}

    # share of scored rows inside the target attacks that raise an alarm: more sensitive than
    # event recall, which counts an attack as caught after a single alarm
    ev_k = segments(y_k)
    tgt_rows = np.concatenate([np.arange(*ev_k[i]) for i in target_ev])
    alarm_t = np.nan_to_num(s_k[tgt_rows], nan=-np.inf) > thr
    row_recall_target = float(alarm_t.mean())
    # per-target-event detection and flagged share, for bootstrapping over events
    det_flags, shares, ttds = [], [], []
    for i in target_ev:
        a, b = ev_k[i]
        al = np.nan_to_num(s_k[a:b], nan=-np.inf) > thr
        det_flags.append(str(int(al.any())))
        shares.append(f"{al.mean():.4f}")
        # delay from the first scored row of the event to the first alarm; "nan" = missed
        ttds.append(f"{np.argmax(al) * data['period_s']:.0f}" if al.any() else "nan")

    # alarm-matched comparison: target share / recall at thresholds giving 1 and 5 FA per day
    matched = {}
    for fa in (1, 5):
        thr_m = matched_threshold(s_k, y_k, data["period_s"], fa)
        al = np.nan_to_num(s_k, nan=-np.inf) > thr_m
        matched[f"row_recall_target_fa{fa}"] = float(al[tgt_rows].mean())
        matched[f"recall_target_fa{fa}"] = float(np.mean([al[ev_k[i][0]:ev_k[i][1]].any() for i in target_ev]))

    # threshold-free AUC-PR on normal rows + target rows only
    from sklearn.metrics import average_precision_score
    held_mask = np.zeros(len(y_k), dtype=bool)
    for i in heldout_ev:
        held_mask[ev_k[i][0]:ev_k[i][1]] = True
    fin = np.isfinite(s_k) & ~held_mask
    try:
        auc_pr_target = float(average_precision_score(y_k[fin], s_k[fin]))
    except ValueError:
        auc_pr_target = np.nan

    dist_ratio = np.nan
    if P is not None:
        dist_ratio = _nn_dist_ratio(P, data["test"][keep][tgt_rows], data["train"], data["val"], seed)

    row = dict(quantile=quantile, detector=detector, attack=attack, budget=budget, defense=defense, seed=seed,
               n_poison=n_poison, removed_frac=removed,
               train_s=t_train, attack_s=t_attack, score_ms_per_row=t_score,
               recall_target=m_tgt["event_recall"], recall_heldout=m_hold.get("event_recall", np.nan),
               ttd_target_s=m_tgt["time_to_detect_s"], row_recall_target=row_recall_target)
    row.update({k: v for k, v in m_all.items()})
    row.update(auc_pr_target=auc_pr_target, poison_dist_ratio=dist_ratio, canary_rejected=canary_rejected,
               threshold=thr, target_events=" ".join(map(str, target_ev)),
               target_detected="".join(det_flags), target_shares=" ".join(shares), target_ttd_s=" ".join(ttds))
    row.update(matched)
    if return_model:
        row["_model"] = det
    return row
