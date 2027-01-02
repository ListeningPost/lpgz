"""Shared default locations for the neutral benchmark."""
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
REFERENCE = HERE / "results"
ROOT = HERE / ".work"
OUT = ROOT / "results"
LPGZ = REPO / "target-cpu-only" / "release" / "lpgz"

def resolve_exe(value):
    value = str(value)
    p = Path(value)
    if p.exists():
        return str(p.resolve())
    return shutil.which(value) or value

def protect(out):
    if Path(out).resolve() == REFERENCE.resolve():
        raise SystemExit("Choose an output directory other than the published results/ directory.")
