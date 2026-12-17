"""Verify the archived files, then run the CPU checks from the repository root."""

import hashlib
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def verify_files():
    entries = (ROOT / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    if not entries:
        raise SystemExit("Empty checksum list.")
    for line in entries:
        expected, name = line.split("  ", 1)
        path = ROOT / name
        if not path.is_file():
            raise SystemExit(f"File missing: {name}")
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise SystemExit(f"Checksum mismatch: {name}")
    print(f"Verified {len(entries)} files.", flush=True)


if __name__ == "__main__":
    verify_files()
    for script in ("example_two_point.py", "check_metrics.py", "check_spectra.py", "check_tables.py"):
        subprocess.run([sys.executable, "-I", "-B", script], cwd=ROOT, check=True)
    print("All archived comparisons passed.")
