"""Step 1: check that Python and all libraries are installed."""
import importlib
import platform
import sys

print("Python", sys.version.split()[0], "on", platform.system())
if sys.version_info < (3, 10):
    sys.exit("Python 3.10 or newer is required.")
ok = True
for mod in ["numpy", "pandas", "scipy", "sklearn", "pyod", "torch", "matplotlib", "openpyxl", "tqdm"]:
    try:
        m = importlib.import_module(mod)
        print(f"  OK   {mod:12s} {getattr(m, '__version__', '')}")
    except ImportError:
        ok = False
        print(f"  MISSING {mod}  ->  pip install -r requirements.txt")
if ok:
    import torch
    print("GPU available:" , torch.cuda.is_available(), "(CPU is fine, just slower)")
    print("\nAll good. Next: python scripts/01_prepare_data.py --dataset synthetic")
else:
    sys.exit(1)
