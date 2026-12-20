"""Dataset loading and preprocessing.

Every loader returns the same dictionary so that the rest of the code does not
care which plant the data came from:

    train      float32 array (T_train, d)  normal operation, time ordered
    val        float32 array (T_val, d)    normal operation, after train
    test       float32 array (T_test, d)   period containing attacks
    y_test     int8 array (T_test,)        1 = attack, 0 = normal
    features   list of column names
    actuators  indices of columns that look discrete (pumps, valves)
    period_s   seconds between two rows after downsampling

Raw files go in data/raw/<dataset>/ (see README, step 3).
"""
from __future__ import annotations

import glob
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw")
PROCESSED = os.path.join(ROOT, "data", "processed")

DATASETS = ["synthetic", "hai", "swat", "wadi"]


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _read_any(path: str) -> pd.DataFrame:
    if path.endswith((".xlsx", ".xls")):
        # SWaT is distributed as Excel with one title row above the header
        df = pd.read_excel(path)
        if not any("normal" in str(c).lower() or "attack" in str(c).lower() for c in df.columns):
            df = pd.read_excel(path, header=1)
        return df
    def ok(d):  # real header found: many columns and named (not "Unnamed: n")
        named = sum(any(ch.isalpha() for ch in str(c)) and not str(c).startswith("Unnamed")
                    for c in d.columns)  # WADI A2 has a row of numbers 0,1,2,... above the header
        return d.shape[1] >= 5 and named > d.shape[1] // 2
    df = pd.read_csv(path, low_memory=False)
    # WADI attack file has extra lines above the real header in some versions
    if not ok(df):
        for skip in range(1, 6):
            df = pd.read_csv(path, skiprows=skip, low_memory=False)
            if ok(df):
                break
    return df


def _clean_columns(df: pd.DataFrame) -> pd.DataFrame:
    df.columns = [str(c).strip() for c in df.columns]
    return df


def _find_label_column(df: pd.DataFrame) -> str | None:
    cols = [c for c in df.columns if "attack" in c.lower() or c.lower() in ("label", "normal/attack")]
    if not cols:
        return None
    # prefer the overall label (HAI 21.03 also has attack_P1, attack_P2, ...)
    for c in cols:
        if c.lower() in ("attack", "label", "normal/attack"):
            return c
    for c in cols:
        if "lable" in c.lower() or "label" in c.lower():  # WADI spells it LABLE
            return c
    return cols[0]


def _to_binary_label(s: pd.Series) -> np.ndarray:
    if not pd.api.types.is_numeric_dtype(s):
        v = s.astype(str).str.lower().str.replace(" ", "")
        return v.str.contains("attack").astype(np.int8).values
    v = pd.to_numeric(s, errors="coerce").fillna(0).values
    if (v < 0).any():  # WADI: 1 = no attack, -1 = attack
        return (v < 0).astype(np.int8)
    return (v > 0).astype(np.int8)


def _drop_non_features(df: pd.DataFrame) -> pd.DataFrame:
    drop = []
    for c in df.columns:
        lc = c.lower()
        if "attack" in lc or "time" in lc or "date" in lc or lc in ("row", "label", "normal/attack"):
            drop.append(c)
    return df.drop(columns=drop)


def _numeric(df: pd.DataFrame) -> pd.DataFrame:
    df = df.apply(pd.to_numeric, errors="coerce")
    df = df.dropna(axis=1, how="all")
    return df.ffill().bfill()


def _downsample(arr: np.ndarray, k: int, how: str = "mean") -> np.ndarray:
    if k <= 1:
        return arr
    n = (len(arr) // k) * k
    a = arr[:n].reshape(n // k, k, *arr.shape[1:])
    return a.max(axis=1) if how == "max" else a.mean(axis=1)


def _finalise(train_df, test_df, y_test, period_s, downsample, val_frac=0.2):
    """train_df may carry a "__file__" column (index of the raw training file each row came from).

    Each training file is a separate recording period, often days apart, and plants drift
    between periods. So validation is the last val_frac of EVERY file, not the last
    val_frac of everything (which would be a different period from the training data and
    would push the alarm threshold far too high).
    """
    file_id = (train_df.pop("__file__").values.astype(int) if "__file__" in train_df.columns
               else np.zeros(len(train_df), dtype=int))
    feats = [c for c in train_df.columns if c in test_df.columns]
    tr = train_df[feats].values.astype(np.float64)
    te = test_df[feats].values.astype(np.float64)

    # drop columns that never change in training (they carry no signal)
    keep = tr.std(axis=0) > 1e-8
    tr, te = tr[:, keep], te[:, keep]
    feats = [f for f, k in zip(feats, keep) if k]

    # actuators (pumps, valves) take few discrete values; detect them before downsampling
    act = np.array([i for i in range(tr.shape[1]) if len(np.unique(tr[:, i])) <= 3], dtype=int)

    def ds(a):
        out = _downsample(a, downsample)  # sensors: block mean
        if downsample > 1 and len(act):
            n = (len(a) // downsample) * downsample
            out[:, act] = a[:n][downsample - 1::downsample][:, act]  # actuators: last state in block
        return out

    # downsample and split each training file on its own, in time order
    train_parts, val_parts, bounds = [], [], []
    for f in np.unique(file_id):
        part = ds(tr[file_id == f])
        n_val = max(1, int(len(part) * val_frac))
        bounds.append(sum(len(p) for p in train_parts))
        train_parts.append(part[:-n_val])
        val_parts.append(part[-n_val:])
    train, val = np.vstack(train_parts), np.vstack(val_parts)
    te = ds(te)
    y = _downsample(y_test.astype(np.float32), downsample, how="max").astype(np.int8)

    # min-max scaling fitted on training data only (no test leakage)
    lo, hi = train.min(axis=0), train.max(axis=0)
    rng = np.where(hi - lo < 1e-8, 1.0, hi - lo)
    scale = lambda a: ((a - lo) / rng).astype(np.float32)
    train_s, val_s, test_s = scale(train), scale(val), scale(te)

    return dict(
        train=train_s, val=val_s, test=test_s, y_test=y,
        features=np.array(feats), actuators=act,
        train_bounds=np.array(bounds, dtype=int),
        period_s=float(period_s * max(downsample, 1)),
    )


# ---------------------------------------------------------------------------
# synthetic two-tank plant: for smoke tests without any download
# ---------------------------------------------------------------------------
def make_synthetic(seed: int = 0, n_train: int = 20000, n_test: int = 8000, n_attacks: int = 12):
    rng = np.random.default_rng(seed)

    def simulate(n, attacks=None):
        lvl1, lvl2 = 0.5, 0.5
        pump, valve = 1, 0
        rows, y = [], np.zeros(n, dtype=np.int8)
        for t in range(n):
            # simple hysteresis control logic, like a PLC would run
            if lvl1 > 0.8:
                pump = 0
            elif lvl1 < 0.3:
                pump = 1
            if lvl2 < 0.3:
                valve = 1
            elif lvl2 > 0.7:
                valve = 0
            # attack: override actuator or spoof a sensor
            spoof = 0.0
            if attacks is not None:
                for (s, e, kind) in attacks:
                    if s <= t < e:
                        y[t] = 1
                        if kind == "pump_on":
                            pump = 1
                        elif kind == "valve_off":
                            valve = 0
                        elif kind == "spoof_lvl1":
                            spoof = -0.25
                        elif kind == "stealth_spoof":
                            spoof = -0.08  # applied consistently to level and pressure
            fin = 0.02 * pump + rng.normal(0, 0.001)
            fmid = 0.012 * valve + rng.normal(0, 0.001)
            fout = 0.008 + rng.normal(0, 0.0005)
            lvl1 = float(np.clip(lvl1 + fin - fmid - 0.004, 0, 1.2))
            lvl2 = float(np.clip(lvl2 + fmid - fout + 0.004, 0, 1.2))
            rows.append([lvl1 + spoof + rng.normal(0, 0.003), lvl2 + rng.normal(0, 0.003),
                         fin, fmid, fout, pump, valve, 0.5 * (lvl1 + spoof) + 0.2 + rng.normal(0, 0.003)])
        return np.array(rows), y

    train, _ = simulate(n_train)
    kinds = ["pump_on", "valve_off", "spoof_lvl1", "stealth_spoof"]
    starts = np.sort(rng.choice(np.arange(500, n_test - 400, 400), n_attacks, replace=False))
    attacks = [(int(s), int(s + rng.integers(60, 250)), kinds[i % 4]) for i, s in enumerate(starts)]
    test, y = simulate(n_test, attacks)
    cols = ["LIT101", "LIT201", "FIT101", "FIT201", "FIT301", "P101", "MV201", "PIT101"]
    return pd.DataFrame(train, columns=cols), pd.DataFrame(test, columns=cols), y


# ---------------------------------------------------------------------------
# public loaders
# ---------------------------------------------------------------------------
def _files(folder, patterns):
    out = []
    for p in patterns:
        out += glob.glob(os.path.join(folder, p))
    return sorted(set(out))


def load_raw(name: str, downsample: int = 10, drop=()):
    name = name.lower()
    if name == "synthetic":
        tr, te, y = make_synthetic()
        return _finalise(tr, te, y, period_s=1.0, downsample=1)

    folder = os.path.join(RAW, name)
    if name == "hai":
        train_files = _files(folder, ["*train*.csv", "*train*.csv.gz"])
        test_files = _files(folder, ["*test*.csv", "*test*.csv.gz"])
        period = 1.0
    elif name == "swat":
        train_files = _files(folder, ["*Normal*.csv", "*normal*.csv", "*Normal*.xlsx", "*normal*.xlsx"])
        test_files = _files(folder, ["*Attack*.csv", "*attack*.csv", "*Attack*.xlsx", "*attack*.xlsx"])
        period = 1.0
    elif name == "wadi":
        train_files = _files(folder, ["*14days*.csv", "*normal*.csv", "*Normal*.csv"])
        test_files = _files(folder, ["*attack*.csv", "*Attack*.csv"])
        period = 1.0
    else:
        raise ValueError(f"unknown dataset {name}; choose from {DATASETS}")

    print("training files:", [os.path.basename(f) for f in train_files])
    print("test files:    ", [os.path.basename(f) for f in test_files])
    if not train_files or not test_files:
        raise FileNotFoundError(
            f"No raw files found in {folder}. See README step 3 for the expected file names.")

    frames = []
    for i, f in enumerate(train_files):
        df = _clean_columns(_read_any(f))
        df["__file__"] = i  # remember which recording period each row comes from
        frames.append(df)
    train_df = pd.concat(frames, ignore_index=True)
    test_df = pd.concat([_clean_columns(_read_any(f)) for f in test_files], ignore_index=True)

    if name == "swat":
        # the first ~5 hours of SWaT normal data are plant start-up; common practice is to drop them
        train_df = train_df.iloc[21600:].reset_index(drop=True)

    lab = _find_label_column(test_df)
    if lab is None:
        raise ValueError(f"Could not find an attack label column in {test_files}")
    y = _to_binary_label(test_df[lab])

    tr_lab = _find_label_column(train_df)
    if tr_lab is not None:  # keep only rows labelled normal in training files
        mask = _to_binary_label(train_df[tr_lab]) == 0
        train_df = train_df[mask].reset_index(drop=True)

    fid = train_df["__file__"].values
    missing = [c for c in drop if c not in test_df.columns]
    if missing:
        print("WARNING: columns to drop not found:", missing)
    train_df = train_df.drop(columns=[c for c in drop if c in train_df.columns])
    test_df = test_df.drop(columns=[c for c in drop if c in test_df.columns])
    train_df = _numeric(_drop_non_features(train_df.drop(columns="__file__")))
    train_df["__file__"] = fid
    test_df = _numeric(_drop_non_features(test_df))
    return _finalise(train_df, test_df, y, period_s=period, downsample=downsample)


def prepare(name: str, downsample: int = 10, drop=(), out: str = "") -> str:
    """out: name of the processed file (default: the dataset name), e.g. swat_ait for a variant."""
    os.makedirs(PROCESSED, exist_ok=True)
    d = load_raw(name, downsample, drop=drop) if name != "synthetic" else load_raw(name, downsample)
    path = os.path.join(PROCESSED, f"{out or name}.npz")
    np.savez_compressed(path, **d)
    return path


def load(name: str) -> dict:
    path = os.path.join(PROCESSED, f"{name}.npz")
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} missing: run scripts/01_prepare_data.py --dataset {name} first")
    z = np.load(path, allow_pickle=True)
    d = {k: z[k] for k in z.files}
    d["period_s"] = float(d["period_s"])
    if "train_bounds" not in d:
        d["train_bounds"] = np.array([0])
    return d
