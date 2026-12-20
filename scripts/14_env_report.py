"""Revision (R09): write results/environment.txt with code version, library versions and hardware."""
import os
import platform
import subprocess
import sys
from importlib import metadata

import _common

out = os.path.join(_common.RESULTS, "environment.txt")
lines = [f"python {sys.version.split()[0]}", f"platform {platform.platform()}",
         f"processor {platform.processor() or platform.machine()}"]
try:
    import psutil
    lines.append(f"cores {psutil.cpu_count(logical=False)} threads {psutil.cpu_count()} "
                 f"ram_gb {psutil.virtual_memory().total / 2**30:.1f}")
except ImportError:
    pass
try:
    rev = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=_common.ROOT).stdout.strip()
    lines.append(f"git_commit {rev or 'unknown'}")
except OSError:
    lines.append("git_commit unknown (git not installed)")
for pkg in ["numpy", "pandas", "scipy", "scikit-learn", "pyod", "torch", "matplotlib", "tqdm", "psutil"]:
    try:
        lines.append(f"{pkg} {metadata.version(pkg)}")
    except metadata.PackageNotFoundError:
        lines.append(f"{pkg} not installed")
for f in sorted(os.listdir(os.path.join(_common.ROOT, "data", "processed"))):
    if f.endswith(".npz"):
        import numpy as np
        z = np.load(os.path.join(_common.ROOT, "data", "processed", f), allow_pickle=True)
        lines.append(f"{f}: train {z['train'].shape} val {z['val'].shape} test {z['test'].shape} "
                     f"features {len(z['features'])}")
open(out, "w").write("\n".join(lines) + "\n")
print("\n".join(lines)); print("Saved", out)
