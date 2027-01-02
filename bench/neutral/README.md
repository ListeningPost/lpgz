# Reproducible multi-level benchmarks

This directory reproduces the [independent x86 benchmark](../../docs/benchmarks-x86.md), comparing lpgz with zstd and xz. The scripts download or generate the corpus; no corpus files are committed.

## Requirements

- Linux, Rust/Cargo, zstd, xz, and GNU `time`.
- Python 3.9 or later, with matplotlib for charts: `python3 -m pip install matplotlib`.
- Optional compatibility checks: binutils (`nm`), a C compiler, and the system libzstd.
- Internet access for the initial corpus download, and about 2 GB of free disk space.

On Debian/Ubuntu, the command-line prerequisites are available with `sudo apt install zstd xz-utils time`.

## Run everything

From the repository root:

```bash
bash bench/neutral/run_all.sh
```

This builds the current checkout with `--features zstd-symbols,cpu-only` (and no default features), prepares the corpus, runs three rounds of every configuration, measures memory separately, checks compatibility, and generates tables and charts. The published full timed run took about 32 minutes on an 8-core machine. The published measurements used lpgz 0.2.0 at commit `5988b264a38426b4c190f3d2d30bef71351510d8`.

New runs write to the ignored directory `bench/neutral/.work/`:

- `.work/downloads/`: downloaded files, reused by later preparations.
- `.work/corpus/`: prepared input files.
- `.work/results/`: new measurements and generated reports.

The published results in `results/` are kept separate. To use another location, such as a tmpfs directory with enough space:

```bash
LPGZ_BENCH_ROOT=bench/neutral/.work/second bash bench/neutral/run_all.sh
```

Set `LPGZ_BENCH_OUT` to choose a separate output directory. The combined runner refuses to overwrite an existing run.

## Run steps individually

```bash
CARGO_TARGET_DIR="$PWD/target-cpu-only" cargo build --release --no-default-features --features zstd-symbols,cpu-only
python3 bench/neutral/prepare_corpus.py
python3 bench/neutral/run_bench.py
python3 bench/neutral/run_memory.py
python3 bench/neutral/compatibility.py
python3 bench/neutral/analyze.py bench/neutral/.work/results
python3 bench/neutral/summarize.py bench/neutral/.work/results
```

For a short smoke test after preparing the corpus, write to a separate directory:

```bash
mkdir -p bench/neutral/.work/smoke
cp bench/neutral/.work/results/corpus.csv bench/neutral/.work/smoke/
python3 bench/neutral/run_bench.py --out bench/neutral/.work/smoke --limit-files 1 --runs 1 \
  --only-config 'lpgz -6' --only-config 'zstd -3 -T0' --only-config 'xz -6'
```

All measurement scripts accept `--root` and take their default paths relative to this directory or the repository root. Preparation, timing, and memory scripts accept `--out`; timing, memory, and compatibility scripts accept `--lpgz`. Run any script with `--help` for its options.

`run_bench.py` and `run_memory.py` resume from existing CSV files and skip rows already recorded. Rerun the same command to continue an interrupted run. Use a new output directory for a fresh run or a different corpus.

## Corpus differences

No substitute is used when a download fails; preparation stops with an error. Some public files change over time, and the ELF sample consists of executables installed on the local machine. Preparation prints which files differ from the SHA-256 checksums in `results/corpus.csv`. To reuse a previously saved exact input, replace the corresponding file under `.work/corpus/` and update its byte count and SHA-256 in the new run's `corpus.csv` before benchmarking. `prepare_corpus.py --elf-file PATH` accepts a saved ELF sample directly. The Rust sample is downloaded from a pinned Cargo commit.

## Regenerate the published chart

```bash
python3 bench/neutral/analyze.py
python3 bench/neutral/summarize.py
```

This uses the saved CSVs and does not download data or rerun compression.

## Published files in `results/`

| File | Contents |
|---|---|
| `corpus.csv` | Input sizes, sources, and SHA-256 checksums |
| `raw.csv` | Every timed run and its round-trip verification |
| `memory.csv` | Separate peak-memory measurements and round-trip verification |
| `per_file.csv` | Per-file median results |
| `aggregate.csv` | Totals for each corpus and configuration |
| `comparisons.csv` | Pairwise comparisons between lpgz and zstd |
| `pareto.csv` | Configurations on each compression-size/speed Pareto frontier |
| `default-build-check.csv` | Comparison of the default and CPU-only lpgz builds at level 6 |
| `verification.json` | Round-trip verification totals |
| `environment.txt` | Hardware and software versions |
| `compatibility.txt` | Original format and C ABI compatibility check |
| `ratio-vs-speed.png` | Compression ratio versus compression speed |
