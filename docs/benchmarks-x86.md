# Multi-level x86 benchmark: lpgz, zstd, and xz

Independent CPU benchmark run on January 1, 2027, using lpgz 0.2.0 at commit [`5988b26`](https://github.com/ListeningPost/lpgz/commit/5988b264a38426b4c190f3d2d30bef71351510d8). This extends the [README comparison](../README.md#real-world-benchmarks-3-run-median) to more compression levels and a larger set of files. Scripts and instructions are in [`bench/neutral/`](../bench/neutral/README.md).

Across 23 files totaling 261 MB, lpgz -6 produced smaller output than zstd at its default level (-3), confirming that comparison: 28.58% versus 30.34% of the original size. zstd -9 produced smaller output overall, at 27.07%, and was faster in both directions. lpgz -6 offers a useful trade-off on the binary corpus and JSON data, and compresses much faster than zstd -19 and xz.

## Setup

- Intel Xeon, family 6, model 207 (virtualized KVM), x86_64, 8 cores / 8 threads, 15 GiB RAM, with AVX2 and AVX-512. Debian 13, Linux 6.12.
- rustc and cargo 1.85.1, zstd 1.5.7, xz 5.8.1, Python 3.13.5, and Lean 4.37.1. See [environment.txt](../bench/neutral/results/environment.txt).
- Main build: `cargo build --release --no-default-features --features zstd-symbols,cpu-only`. The default `cargo build --release` also succeeded and used the CPU on this machine, which has no GPU. At level 6, both builds produced byte-identical output on all 23 files ([default-build-check.csv](../bench/neutral/results/default-build-check.csv)).

| Corpus | Files | Total bytes | Contents |
|---|---:|---:|---|
| upstream | 8 | 7,113,105 | Public files used by the PR benchmark CI, with a Rust substitute described below |
| silesia | 12 | 211,938,580 | Full [Silesia corpus](https://sun.aei.polsl.pl/~sdeor/corpus/silesia.zip) |
| binary | 2 | 33,554,432 | First 16 MiB of the uncompressed Linux 6.1.1 tar archive, plus 16 MiB of local ELF executables |
| logs | 1 | 8,388,611 | Deterministic synthetic JSON service log, seed 123 |
| **Total** | **23** | **260,994,728** | |

At the time of the test, the CI URL for `rust_lib.rs` returned 404. For this benchmark, that sample was a concatenation of five real Cargo resolver source files (168,126 bytes). No synthetic data was substituted for any failed download. The JSON log corpus above is intentionally generated test data. Exact sizes, sources, and checksums are in [corpus.csv](../bench/neutral/results/corpus.csv).

## Method

- Every file was run three times with lpgz -1, -3, -6, and -19, using default threading and `-T1`; zstd -1, -3, -9, and -19, using `-T1` and `-T0`; and xz -6 and -9 at `-T0`. zstd `--ultra -22` was run on a subset.
- lpgz uses all available CPU cores for compression by default. Its levels fall into three tiers: 1–3, 4–9, and 10–19. zstd defaults to level 3 and a single thread. Decompression used each tool's default behavior.
- All tools read a file and wrote through standard output to a file on tmpfs. Each input was read before timing to warm the page cache. Runs were sequential, and the configuration order varied between rounds.
- Time is wall-clock time, including process startup and file I/O, excluding hashing and prewarming.
- Ratio = total compressed bytes / total original bytes; lower is better. Throughput = total original bytes / sum of per-file median times. MB = 1,000,000 bytes. The CI benchmark script divides by 1,048,576, so its reported throughput is about 4.6% lower for the same duration.

## Results

Each cell is **ratio · compression MB/s · decompression MB/s**. lpgz without `-T1` uses its default multithreading.

| Configuration | upstream | silesia | binary | logs | all |
|---|---:|---:|---:|---:|---:|
| lpgz -1 | 38.49% · 53.9 · 70.0 | 33.08% · 108.8 · 122.8 | 29.55% · 127.0 · 145.5 | 14.26% · 170.1 · 197.3 | 32.17% · 109.0 · 124.3 |
| lpgz -3 | 38.49% · 55.2 · 71.7 | 33.08% · 111.9 · 121.4 | 29.55% · 122.8 · 149.4 | 14.26% · 164.6 · 178.3 | 32.17% · 111.2 · 123.3 |
| lpgz -6 | 34.85% · 25.8 · 65.7 | 29.46% · 45.7 · 112.8 | 25.84% · 62.8 · 140.0 | 12.08% · 69.9 · 172.5 | 28.58% · 46.9 · 114.7 |
| lpgz -19 | 34.28% · 16.7 · 65.2 | 28.62% · 23.4 · 117.7 | 25.21% · 29.7 · 138.8 | 11.60% · 42.2 · 217.1 | 27.79% · 24.1 · 119.1 |
| lpgz -1 -T1 | 38.47% · 29.7 · 68.8 | 33.08% · 30.1 · 121.9 | 29.55% · 31.3 · 133.9 | 14.25% · 52.1 · 206.3 | 32.17% · 30.6 · 122.4 |
| lpgz -3 -T1 | 38.47% · 29.8 · 68.5 | 33.08% · 30.2 · 122.8 | 29.55% · 30.1 · 130.3 | 14.25% · 52.2 · 201.3 | 32.17% · 30.6 · 122.6 |
| lpgz -6 -T1 | 34.84% · 18.9 · 66.6 | 29.45% · 16.3 · 114.4 | 25.84% · 18.5 · 119.2 | 12.07% · 30.8 · 212.5 | 28.58% · 16.8 · 114.4 |
| lpgz -19 -T1 | 34.26% · 13.4 · 68.9 | 28.62% · 9.1 · 119.9 | 25.21% · 10.5 · 135.1 | 11.60% · 22.1 · 217.2 | 27.79% · 9.5 · 121.0 |
| zstd -1 -T1 | 38.13% · 183.9 · 372.7 | 34.57% · 304.3 · 844.8 | 31.47% · 304.2 · 812.3 | 12.74% · 453.1 · 1005.5 | 33.57% · 302.1 · 816.6 |
| zstd -3 -T1 | 35.82% · 144.4 · 349.2 | 31.24% · 188.5 · 727.5 | 27.72% · 191.4 · 748.5 | 13.36% · 292.1 · 880.5 | 30.34% · 189.4 · 713.0 |
| zstd -9 -T1 | 33.66% · 40.7 · 357.6 | 27.92% · 46.4 · 718.9 | 24.27% · 47.8 · 702.8 | 11.07% · 67.1 · 921.8 | 27.07% · 46.9 · 702.4 |
| zstd -19 -T1 | 31.58% · 3.1 · 312.7 | 24.96% · 1.9 · 596.1 | 21.64% · 2.3 · 585.7 | 9.35% · 1.9 · 868.6 | 24.21% · 2.0 · 586.2 |
| zstd -1 -T0 | 38.13% · 176.7 · 378.0 | 34.57% · 863.5 · 829.8 | 31.47% · 835.7 · 816.6 | 12.74% · 878.6 · 1024.9 | 33.57% · 778.1 · 806.8 |
| zstd -3 -T0 | 35.82% · 140.1 · 346.9 | 31.24% · 299.6 · 717.5 | 27.72% · 299.9 · 743.8 | 13.36% · 290.5 · 871.3 | 30.34% · 290.3 · 704.2 |
| zstd -9 -T0 | 33.66% · 39.8 · 353.2 | 27.92% · 68.1 · 713.2 | 24.27% · 46.4 · 691.9 | 11.07% · 65.9 · 925.4 | 27.07% · 63.0 · 696.3 |
| zstd -19 -T0 | 31.58% · 3.0 · 300.5 | 24.96% · 2.3 · 606.8 | 21.64% · 2.3 · 595.9 | 9.35% · 1.9 · 865.1 | 24.21% · 2.3 · 594.6 |
| xz -6 | 30.61% · 3.4 · 77.7 | 23.31% · 3.0 · 126.2 | 20.55% · 2.4 · 114.5 | 9.78% · 3.6 · 173.1 | 22.72% · 2.9 · 123.6 |
| xz -9 | 30.61% · 3.0 · 78.7 | 23.02% · 1.9 · 96.8 | 20.39% · 2.3 · 109.2 | 9.78% · 3.6 · 164.1 | 22.47% · 2.0 · 99.0 |
| zstd --ultra -22 -T1 | 31.58% · 2.8 · 310.8 | — | — | 9.34% · 1.3 · 884.5 | — |
| zstd --ultra -22 -T0 | 31.58% · 2.8 · 313.8 | — | — | 9.34% · 1.3 · 893.1 | — |

All aggregate results and per-file data are also available in [aggregate.csv](../bench/neutral/results/aggregate.csv) and [per_file.csv](../bench/neutral/results/per_file.csv).

![Compression ratio versus compression speed across corpora](../bench/neutral/results/ratio-vs-speed.png)

The dashed line is the Pareto frontier: no other measured configuration is both at least as small and at least as fast to compress, and better in one of the two. `/1` means `-T1`, and `/all` means `-T0`. lpgz -1 is omitted from the chart because its compressed size matches lpgz -3; it remains in the data.

## Where lpgz does well

- **Size compared with default zstd.** lpgz -6 beat zstd -3 on size on **19 of 23 files**, and was smaller in aggregate on all four corpora. lpgz -19 was smaller than zstd -3 on 22 of 23 files. lpgz -6 and -19 beat zstd -1 on size for every file.
- **Pareto frontier for binary and JSON data.** lpgz -6 is on the frontier for the binary corpus, where it compressed to 25.84% at 62.8 MB/s, and for the JSON log, where it compressed to 12.08% at 69.9 MB/s. In both cases it compressed faster than zstd -9 -T1, giving an intermediate trade-off between zstd -3 and zstd -9.
- **Faster compression than the highest-ratio settings.** lpgz -6 compressed the combined data at 46.9 MB/s, compared with 2.3 MB/s for zstd -19 -T0 and 2.0 MB/s for xz -9.
- **Individual wins against higher zstd levels.** lpgz -6 beat zstd -9 on the arXiv PDF. lpgz -19 also beat zstd -9 on Silesia's mozilla, ooffice, and osdb files.
- **Build and verification.** lpgz builds with zero external crate dependencies. `cargo test` and the CPU-only release tests each passed 17 tests, and the C99 ABI test suite passed. `lake build` succeeded for `lean/`, and the 37 printed axiom reports used only the standard axioms `propext`, `Classical.choice`, and `Quot.sound`.
- **Round trips.** All **1,308 of 1,308** timed round trips restored data with a matching SHA-256. Another 218 memory-measurement round trips and 23 default-build round trips also passed.

Combined over all 23 files, with default lpgz threading and zstd `-T0`:

| lpgz | zstd | lpgz ratio / zstd ratio | lpgz compressed-size change | lpgz / zstd compression time | lpgz / zstd decompression time | Files where lpgz is smaller |
|---|---|---:|---:|---:|---:|---:|
| lpgz -3 | zstd -1 | 32.17% / 33.57% | -4.2% | 7.00× | 6.54× | 13/23 |
| lpgz -3 | zstd -3 | 32.17% / 30.34% | +6.0% | 2.61× | 5.71× | 3/23 |
| lpgz -6 | zstd -3 | 28.58% / 30.34% | -5.8% | 6.19× | 6.14× | 19/23 |
| lpgz -6 | zstd -9 | 28.58% / 27.07% | +5.6% | 1.34× | 6.07× | 1/23 |
| lpgz -19 | zstd -9 | 27.79% / 27.07% | +2.7% | 2.62× | 5.84× | 4/23 |
| lpgz -19 | zstd -19 | 27.79% / 24.21% | +14.8% | 0.10× | 4.99× | 0/23 |

## Memory

Maximum resident memory observed during the separate memory pass, which covered the eight upstream files and the largest file in each other corpus:

| Configuration | Compression peak (MiB) | Decompression peak (MiB) |
|---|---:|---:|
| lpgz -3 | 106.5 | 81.2 |
| lpgz -6 | 241.5 | 82.0 |
| lpgz -6 -T1 | 99.6 | 80.8 |
| lpgz -19 | 241.8 | 80.8 |
| zstd -3 -T0 | 78.1 | 6.8 |
| zstd -9 -T0 | 111.0 | 8.9 |
| zstd -19 -T0 | 230.4 | 12.6 |
| xz -9 | 567.6 | 112.4 |

## Caveats

- **Higher zstd levels and xz compress further.** No lpgz configuration beat zstd -9 in aggregate on any of the four corpora. zstd -19 and xz produced smaller output than every tested lpgz configuration in aggregate, at the cost of slower compression. No lpgz configuration is on the combined or Silesia Pareto frontier.
- **Decompression.** Across all files, lpgz decompressed at 114–124 MB/s, while zstd decompressed at 586–817 MB/s.
- **Levels 1 and 3.** lpgz -1 and -3 produced the same compressed size for every file and threading mode, consistent with both belonging to the first tier.
- **Format and ABI compatibility.** lpgz writes its own LPZF format. Its CLI and `ZSTD_decompress` C function rejected a real `.zst` file, and zstd could not read lpgz output. Without an explicit output name, lpgz writes this output with a `.zst` suffix in its zstd-style mode. The tested lpgz library exported 14 `ZSTD_` symbols, compared with 175 in the system's libzstd; streaming and dictionary functions are among those not exported. See [compatibility.txt](../bench/neutral/results/compatibility.txt).
- **Scope of the Lean proofs.** The Lean development proves properties of its own model of the algorithm. No extraction, refinement proof, or differential test connecting that model to the Rust implementation was found, so the proofs alone do not establish properties of the compiled Rust code.
- **One machine, CPU only.** The test machine was a shared virtualized x86_64 system with some background activity. GPU acceleration, ARM, and macOS were not measured, so these timings are not directly comparable with timings from other hardware. On this machine, lpgz -3 compressed the arXiv PDF at 99.0 MB/s.
- **Corpus and timing.** Silesia accounts for about 81% of the combined data, so it dominates the overall totals. The ELF sample depends on locally installed binaries, and some of the upstream files are downloaded from URLs that change over time. The JSON input for this run was 608 KB, compared with 281 KB in the README. Small files are more affected by process startup overhead.
