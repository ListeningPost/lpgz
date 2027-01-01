# Pied Piper / LPGZ (`*.lp.gz`)

**LPGZ** is a formalized, AI-only lossless file and directory compressor focused on speed on Apple Silicon / ARM64 NEON.

The sole source of compression is neural sequence modeling coupled with an exact probability serializer — there is no LZ77, DEFLATE, BWT, or Huffman dictionary anywhere in the codec.

## Architecture

Each input is partitioned into independent 256 KB blocks compressed and decompressed in parallel across CPU cores via `pthreads`. Within each block, bytes are factorized into high and low 4-bit nibbles and predicted sequentially by four components:

1. **Pretrained Neural Backbone (`models/neon_slm.bin`, ~90 KB `NSLM0001`)**  
   Byte-lag embeddings (`x[t-1..t-4]` plus first-order delta `(p1 - p2) & 255`) feed a `SiLU` hidden layer and nibble-factorized `hi`/`lo` heads producing base logits for $P(\text{byte} \mid x_{t-1..t-4})$.
2. **Multi-Scale Online-SGD Fast-Weight Neural Layers**  
   Per-block test-time adaptation layers updated via online SGD after every observed symbol. Because encoder and decoder execute identical deterministic updates on the same causal context, fast weights require zero side-channel overhead.
3. **Neural Gate**  
   Combines pretrained backbone predictions with multi-scale fast-weight neural logits into a calibrated, strictly positive 16-symbol nibble PMF.
4. **FIFO Range Coder (`cli/range_coder.h`)**  
   Exact integer range coder that serializes predicted nibble distributions into a bit-exact bitstream and decodes them back in FIFO order. Range coding performs no modeling of its own.

### LPGZ v1 Container Format

- **Header (32 B):** `"LPGZ"` magic, version, mode (`0` = file, `1` = directory), flags, original size, item count, manifest offset.
- **Payloads:** Per-item block table (`n_blocks` + relative offsets/lengths) followed by independently range-coded 256 KB blocks.
- **Manifest:** Per-item relative path, POSIX permissions, original size, CRC-32 checksum, and payload span.

## Build & CLI Usage

Requires `clang` (ARM64 NEON recommended) and `pthreads`.

```bash
# Build cli/lpgz (-O3 -march=native)
make build

# Compress a file or directory
./cli/lpgz compress <input|dir> -o <archive.lp.gz> [-m models/neon_slm.bin]

# Decompress an archive
./cli/lpgz decompress <archive.lp.gz> [-d <outdir>] [-m models/neon_slm.bin]

# Run bit-exact single-file and directory round-trip tests
make test
```

## Formal Verification (`lean/`)

The `lean/` directory contains a Lean 4 formalization (`Lpgz`) proving lossless round-trip completeness of the probability mass function invariants and FIFO range-coding / decoding pipeline.

```bash
make lean
# runs: cd lean && /opt/homebrew/bin/lake build
```

## Benchmarks (`bench/bench_all.py`)

The benchmark harness compares `lpgz` against `tar.gz` (`gzip -6`), `zip`, and `zstd` across:

- 7 core corpus files (source code, markdown, JSON telemetry, ARM64 binary, PPM image, random, mixed)
- Deterministic size sweeps from 4 KB to 4 MB
- Directory archiving and extraction
- Compression ratio (%), compress/decompress throughput (MB/s), and 100% SHA-256 bit-exact round-trip verification

```bash
make bench
# runs: python3 bench/bench_all.py
```

## Repository Layout

```
cli/        C implementation (lpgz.c, range_coder.h, NEON kernels & prototypes)
lean/       Lean 4 formal completeness proof (Lpgz)
bench/      Benchmark harness and corpus generators
models/     Pretrained 90 KB neural backbone (neon_slm.bin)
src/        PyTorch model definitions
train/      Backbone training scripts
Makefile    Build, test, Lean verification, and benchmark targets
```
