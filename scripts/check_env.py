"""Run on each laptop after `pip install -r requirements.txt`.

    python scripts/check_env.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ragqa.env import machine_label, torch_backend, versions  # noqa: E402

v = versions()
print(f"machine : {machine_label()}")
print(f"backend : {torch_backend()}")
for k, val in v.items():
    flag = "  <-- install" if val == "MISSING" else ""
    print(f"{k:24s}{val}{flag}")

if sys.version_info[:2] != (3, 14):
    print(f"\nNOTE: target is Python 3.14; this is {sys.version.split()[0]}.")
missing = [k for k, val in v.items() if val == "MISSING"]
sys.exit(1 if missing else 0)
