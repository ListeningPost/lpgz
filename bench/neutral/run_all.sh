#!/usr/bin/env bash
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"

absolute() {
  case "$1" in
    /*) printf '%s\n' "$1" ;;
    *) printf '%s/%s\n' "$PWD" "$1" ;;
  esac
}
ROOT="$(absolute "${LPGZ_BENCH_ROOT:-$HERE/.work}")"
OUT="$(absolute "${LPGZ_BENCH_OUT:-$ROOT/results}")"
mkdir -p "$OUT"
if [[ "$(cd "$HERE/results" && pwd -P)" == "$(cd "$OUT" && pwd -P)" ]]; then
  echo "Choose an output directory other than the published results/ directory." >&2
  exit 1
fi
if [[ -e "$OUT/raw.csv" || -e "$OUT/memory.csv" ]]; then
  echo "Existing run found in $OUT. Resume with run_bench.py, or set LPGZ_BENCH_OUT to a new directory." >&2
  exit 1
fi

for tool in cargo python3 zstd xz; do
  if ! command -v "$tool" >/dev/null; then
    echo "Missing required tool: $tool" >&2
    exit 1
  fi
done

BUILD="$REPO/target-cpu-only"
(cd "$REPO" && CARGO_TARGET_DIR="$BUILD" cargo build --release --no-default-features --features zstd-symbols,cpu-only)
(
  cd "$REPO"
  {
    date -u +"%Y-%m-%dT%H:%M:%SZ"
    git rev-parse HEAD || true
    uname -srm
    if command -v lscpu >/dev/null; then
      LC_ALL=C lscpu | grep -E "^(Architecture|Model name|CPU.*):" || true
    fi
    rustc --version
    cargo --version
    zstd --version
    xz --version
    python3 --version
  } > "$OUT/environment.txt"
)

python3 "$HERE/prepare_corpus.py" --root "$ROOT" --out "$OUT"
python3 -u "$HERE/run_bench.py" --root "$ROOT" --out "$OUT" --lpgz "$BUILD/release/lpgz"
python3 -u "$HERE/run_memory.py" --root "$ROOT" --out "$OUT" --lpgz "$BUILD/release/lpgz"
python3 "$HERE/compatibility.py" --repo "$REPO" --root "$ROOT" --lpgz "$BUILD/release/lpgz" > "$OUT/compatibility.txt" 2>&1
python3 "$HERE/analyze.py" "$OUT"
python3 "$HERE/summarize.py" "$OUT" > "$OUT/compact-results.md"
echo "Results written to $OUT"
