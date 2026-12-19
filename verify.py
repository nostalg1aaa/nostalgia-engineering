"""Offline portfolio checks. Full Go1 simulation is intentionally separate."""

import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CHECKS = [
    "go1/test_audit.py",
    "arm/test_identify.py",  # Also compiles the C simulator and checks its trajectories.
    "sysid/test_compare.py",
    "traffic/test_traffic.py",
    "wear/test_wear.py",
]


def main():
    for tool in ("gcc", "node"):
        if not shutil.which(tool):
            raise SystemExit(f"Missing {tool}. See README.md for prerequisites.")
    if not __debug__:
        raise SystemExit("Use normal Python mode so assertions remain enabled.")
    for script in CHECKS:
        print("Checking", script, flush=True)
        subprocess.run([sys.executable, script], cwd=ROOT, check=True)
    subprocess.run(["node", "--test", "gestures/test.mjs"], cwd=ROOT, check=True)
    print("All offline checks passed.")


if __name__ == "__main__":
    main()
