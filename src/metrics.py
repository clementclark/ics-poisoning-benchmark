"""Honest evaluation for time-series attack detection.

Point-wise accuracy and point-adjusted F1 inflate results (Kim et al., AAAI 2022;
Wu & Keogh, 2021). We therefore report event-level metrics:

- event recall: share of attack events with at least one alarm inside the
  event (plus a short tolerance after it);
- time to detect: seconds from attack start to first alarm (detected events);
- false alarms per day: alarm segments that touch no attack, per day of normal time;
- event precision / event F1: share of alarm segments that overlap an attack;
- point F1 (no point-adjust) and threshold-free AUC-PR as secondary figures.

The alarm threshold is set on clean validation data at a fixed quantile, so all
detectors are compared at (roughly) the same false-alarm budget.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, f1_score


def segments(binary: np.ndarray) -> list[tuple[int, int]]:
    """Return [start, end) index pairs of runs of 1s."""
    b = np.asarray(binary).astype(np.int8)
    if b.size == 0:
        return []
    d = np.diff(np.concatenate([[0], b, [0]]))
    starts, ends = np.where(d == 1)[0], np.where(d == -1)[0]
    return list(zip(starts.tolist(), ends.tolist()))


def threshold_from_val(val_scores: np.ndarray, quantile: float = 0.999) -> float:
    s = np.asarray(val_scores)
    s = s[np.isfinite(s)]
    return float(np.quantile(s, quantile))


def evaluate(scores: np.ndarray, y: np.ndarray, threshold: float, period_s: float,
             tolerance_s: float = 0.0, events_subset: list[int] | None = None) -> dict:
    """Evaluate scores against labels.

    events_subset: indices of attack events to count for recall / time-to-detect
    (used to report recall on target vs. held-out attacks separately).
    """
    scores = np.nan_to_num(np.asarray(scores, dtype=np.float64), nan=-np.inf)
    y = np.asarray(y).astype(np.int8)
    alarm = (scores > threshold).astype(np.int8)
    tol = int(round(tolerance_s / period_s))

    events = segments(y)
    chosen = range(len(events)) if events_subset is None else events_subset
    detected, ttd = 0, []
    for i in chosen:
        s, e = events[i]
        hit = np.where(alarm[s:min(len(y), e + tol)] == 1)[0]
        if hit.size:
            detected += 1
            ttd.append(hit[0] * period_s)
    n_ev = len(list(chosen))
    event_recall = detected / n_ev if n_ev else np.nan

    # alarm segments that overlap no attack (with tolerance) are false alarms
    y_tol = y.copy()
    for s, e in events:
        y_tol[s:min(len(y), e + tol)] = 1
    alarm_segs = segments(alarm)
    false_segs = [seg for seg in alarm_segs if y_tol[seg[0]:seg[1]].sum() == 0]
    normal_days = max((y_tol == 0).sum() * period_s / 86400.0, 1e-9)
    event_precision = 1 - len(false_segs) / len(alarm_segs) if alarm_segs else 0.0
    event_f1 = (2 * event_precision * event_recall / (event_precision + event_recall)
                if (event_precision + event_recall) > 0 else 0.0)

    finite = np.isfinite(scores)
    try:
        auc_pr = average_precision_score(y[finite], scores[finite])
    except ValueError:
        auc_pr = np.nan

    return dict(
        event_recall=event_recall,
        n_events=n_ev,
        time_to_detect_s=float(np.mean(ttd)) if ttd else np.nan,
        false_alarms_per_day=len(false_segs) / normal_days,
        event_precision=event_precision,
        event_f1=event_f1,
        point_f1=f1_score(y, alarm, zero_division=0),
        auc_pr=auc_pr,
    )
