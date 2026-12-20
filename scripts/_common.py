"""Shared helpers for the numbered scripts."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

RESULTS = os.path.join(ROOT, "results")
FIGURES = os.path.join(ROOT, "figures")


def run_grid(data, cells, out_csv, fast=False, quantile=0.995, redo=False):
    """Run experiment cells, appending each result to out_csv. Already-finished cells are skipped,
    so you can stop the script (Ctrl+C) and restart it later."""
    import pandas as pd
    from tqdm import tqdm
    from src.experiment import run_one

    key_cols = ["quantile", "detector", "attack", "budget", "defense", "seed"]
    cells = [dict(c, quantile=quantile) for c in cells]
    # revision options (source, noise, alloc, ...) become part of the key when present
    key_cols += sorted({k for c in cells for k in c} - set(key_cols))
    done = set()
    if redo and os.path.exists(out_csv):
        # throw away earlier results for exactly these cells (a backup copy is kept)
        import shutil
        prev = pd.read_csv(out_csv)
        shutil.copy(out_csv, out_csv + ".bak")
        mine = {tuple(str(c[k]) for k in key_cols) for c in cells if c["attack"] != "none"}  # clean cells never change
        keep = [tuple(r) not in mine for r in prev[key_cols].astype(str).values.tolist()]
        prev[keep].to_csv(out_csv, index=False)
        print(f"--redo: removed {len(prev) - sum(keep)} old rows (backup: {os.path.basename(out_csv)}.bak)")
    if os.path.exists(out_csv):
        prev = pd.read_csv(out_csv)
        if "quantile" not in prev.columns:
            raise SystemExit(f"{out_csv} comes from an older version of the code. "
                             f"Move it away (see README, 'Rerun after an update') and run again.")
        import inspect
        from src.experiment import run_one as _r
        defaults = {k: v.default for k, v in inspect.signature(_r).parameters.items()}
        for k in key_cols:  # older files lack the revision columns: they used the defaults
            if k not in prev.columns:
                prev[k] = defaults.get(k, "")
        done = {tuple(r) for r in prev[key_cols].astype(str).values.tolist()}
    todo = [c for c in cells if tuple(str(c[k]) for k in key_cols) not in done]
    print(f"{len(cells) - len(todo)} cells already done, {len(todo)} to run -> {out_csv}")
    for c in tqdm(todo):
        row = run_one(data, fast=fast, **c)
        row.update({k: c[k] for k in key_cols})
        _append(out_csv, row)


def _append(out_csv, row):
    """Append one result row. If the row has columns the file lacks (results written by an older
    version of the code), the file is rewritten with the union of columns so nothing is misaligned."""
    import pandas as pd
    new = pd.DataFrame([row])
    if not os.path.exists(out_csv):
        new.to_csv(out_csv, index=False)
        return
    with open(out_csv) as f:
        header = f.readline().strip().split(",")
    if set(new.columns) - set(header):
        pd.concat([pd.read_csv(out_csv), new], ignore_index=True).to_csv(out_csv, index=False)
    else:
        new.reindex(columns=header).to_csv(out_csv, mode="a", header=False, index=False)
