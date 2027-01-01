#!/usr/bin/env python3
"""
Compare two `lpgz` binaries (target branch vs incoming PR branch) across
multiple compression levels (-1, -3, -6, -12, -19) and file categories.

Zero external dependencies (Python 3 stdlib only).
"""

from __future__ import annotations

import argparse
import hashlib
import os
import random
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def generate_corpus(corpus_dir: Path, repo_root: Path) -> list[tuple[str, str, Path]]:
    """Create a deterministic 6-category corpus (~3.3 MB total) with zero network deps."""
    corpus_dir.mkdir(parents=True, exist_ok=True)
    files: list[tuple[str, str, Path]] = []

    # 1. Source Code (real Rust source from repo, deterministic order)
    src_parts: list[bytes] = []
    src_dir = repo_root / "rust" / "src"
    if src_dir.is_dir():
        for p in sorted(src_dir.rglob("*.rs")):
            src_parts.append(p.read_bytes())
    src_blob = b"\n".join(src_parts) if src_parts else (b"fn main() { println!(\"lpgz\"); }\n" * 4000)
    while len(src_blob) < 380_000:
        src_blob += src_blob
    src_path = corpus_dir / "source_code.rs"
    src_path.write_bytes(src_blob[:400_000])
    files.append(("Source Code", "source_code.rs", src_path))

    # 2. Structured JSON (~512 KB)
    rng = random.Random(20270102)
    json_rows = ['{"records":[']
    statuses = ["active", "pending", "verified", "archived"]
    regions = ["us-east-1", "us-west-2", "eu-central-1", "ap-northeast-1"]
    for i in range(3600):
        comma = "," if i > 0 else ""
        json_rows.append(
            f'{comma}{{"id":{i},"uid":"usr_{i:06d}","region":"{regions[i % 4]}",'
            f'"status":"{statuses[(i * 7) % 4]}","score":{rng.randint(100, 9999)},'
            f'"latency_ms":{round(rng.uniform(0.4, 48.5), 2)},"tags":["lpgz","bench","v{(i % 5) + 1}"]}}'
        )
    json_rows.append("]}")
    json_path = corpus_dir / "structured.json"
    json_path.write_bytes("".join(json_rows).encode("utf-8"))
    files.append(("JSON", "structured.json", json_path))

    # 3. Tabular CSV (~640 KB)
    rng = random.Random(20270103)
    csv_lines = ["timestamp,sensor_id,region,temp_c,humidity,pressure_hpa,ratio_pct,status\n"]
    for i in range(11_500):
        ts = 1798800000 + i * 5
        csv_lines.append(
            f"{ts},sns-{i % 64:03d},{regions[i % 4]},{18.0 + (i % 150) * 0.1:.1f},"
            f"{40 + (i % 50)},{1005.0 + (i % 30) * 0.25:.2f},{32.5 + (i % 40) * 0.12:.2f},"
            f"{statuses[i % 4]}\n"
        )
    csv_path = corpus_dir / "tabular.csv"
    csv_path.write_bytes("".join(csv_lines).encode("utf-8"))
    files.append(("Tabular CSV", "tabular.csv", csv_path))

    # 4. HTML Markup (~512 KB)
    html_parts = ["<!DOCTYPE html><html><head><title>LPGZ Benchmark</title></head><body>\n"]
    for i in range(1700):
        html_parts.append(
            f'<article class="entry" data-id="{i}"><h2>Section {i}: Neural Entropy Coding</h2>'
            f'<p class="summary">Block {i} encodes 4-way interleaved rANS super-chunks with '
            f'<code class="metric">tier={(i % 3) + 1}</code> and verified SHA-256 parity.</p>'
            f'<ul><li>Ratio: {30 + (i % 18)}.{(i * 7) % 100:02d}%</li>'
            f'<li>Checksum: 0x{(i * 2654435761) & 0xFFFFFFFF:08x}</li></ul></article>\n'
        )
    html_parts.append("</body></html>\n")
    html_path = corpus_dir / "markup.html"
    html_path.write_bytes("".join(html_parts).encode("utf-8"))
    files.append(("HTML", "markup.html", html_path))

    # 5. Technical Prose (~512 KB)
    rng = random.Random(20270104)
    sentences = [
        "Lossless compression maps arbitrary byte sequences into compact bitstreams with exact invertibility.",
        "Causal online adaptation updates quantized fast-weight rows immediately after each nibble is coded.",
        "Four-way interleaved asymmetric numeral systems hide instruction latency across independent streams.",
        "Sliding-window back-references capture long-distance repetition before neural entropy coding.",
        "Formal verification in Lean 4 proves that decompression always recovers the original input byte-for-byte.",
        "Deterministic integer arithmetic ensures identical probability distributions across ARM64 and x86_64.",
        "Adaptive chunk framing selects raw, pure neural, or hybrid mode per five-megabyte window.",
        "Compact binary footprints keep instruction caches warm during high-throughput compression workloads.",
    ]
    prose_out: list[str] = []
    size = 0
    idx = 0
    while size < 512_000:
        line = f"[{idx:05d}] {sentences[rng.randrange(len(sentences))]} {sentences[(idx * 3 + 1) % len(sentences)]}\n"
        prose_out.append(line)
        size += len(line)
        idx += 1
    prose_path = corpus_dir / "prose.txt"
    prose_path.write_bytes("".join(prose_out).encode("utf-8"))
    files.append(("Technical Prose", "prose.txt", prose_path))

    # 6. Mixed Binary (~768 KB: structured headers + periodic waveforms + high-entropy segments)
    rng = random.Random(20270105)
    bin_buf = bytearray()
    for blk in range(48):
        # 8 KB structured repeating records
        hdr = f"BLK{blk:04d}".encode("ascii")
        rec = hdr + bytes((blk + j * 3) & 0xFF for j in range(56))
        bin_buf.extend(rec * 128)
        # 4 KB smooth ramp / delta-compressible signal
        bin_buf.extend(bytes(((blk * 17 + j // 4) & 0xFF) for j in range(4096)))
        # 4 KB pseudo-random high-entropy payload
        bin_buf.extend(rng.randbytes(4096))
    bin_path = corpus_dir / "mixed_binary.bin"
    bin_path.write_bytes(bytes(bin_buf))
    files.append(("Mixed Binary", "mixed_binary.bin", bin_path))

    return files


def bench_pair_file(
    base_bin: Path,
    head_bin: Path,
    src_path: Path,
    level: int,
    runs: int,
    tmp_dir: Path,
) -> tuple[dict, dict]:
    """Interleave base and head runs on the same file/level to minimize thermal/scheduler drift."""
    raw = src_path.read_bytes()
    orig_size = len(raw)
    orig_hash = sha256_bytes(raw)

    def run_once(binary: Path, tag: str, verify: bool) -> tuple[int, float, float]:
        comp_path = tmp_dir / f"{src_path.name}.l{level}.{tag}.lpgz"
        dec_path = tmp_dir / f"{src_path.name}.l{level}.{tag}.dec"
        t0 = time.perf_counter()
        subprocess.run(
            [str(binary), f"-{level}", "-f", str(src_path), "-o", str(comp_path)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        t1 = time.perf_counter()
        comp_size = comp_path.stat().st_size
        t2 = time.perf_counter()
        subprocess.run(
            [str(binary), "-d", "-f", str(comp_path), "-o", str(dec_path)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        t3 = time.perf_counter()
        if verify:
            dec_hash = sha256_bytes(dec_path.read_bytes())
            if dec_hash != orig_hash:
                raise RuntimeError(
                    f"SHA-256 mismatch for {binary} -{level} on {src_path.name}: "
                    f"expected {orig_hash}, got {dec_hash}"
                )
        return comp_size, t1 - t0, t3 - t2

    # Warmup + SHA-256 verification on both binaries
    b_size, _, _ = run_once(base_bin, "base", True)
    h_size, _, _ = run_once(head_bin, "head", True)

    b_c, b_d, h_c, h_d = [], [], [], []
    for r in range(runs):
        if r % 2 == 0:
            _, ct, dt = run_once(base_bin, "base", False)
            b_c.append(ct)
            b_d.append(dt)
            _, ct, dt = run_once(head_bin, "head", False)
            h_c.append(ct)
            h_d.append(dt)
        else:
            _, ct, dt = run_once(head_bin, "head", False)
            h_c.append(ct)
            h_d.append(dt)
            _, ct, dt = run_once(base_bin, "base", False)
            b_c.append(ct)
            b_d.append(dt)

    mb = orig_size / (1024.0 * 1024.0)

    def summarize(comp_size: int, c_times: list[float], d_times: list[float]) -> dict:
        c_med = statistics.median(c_times)
        d_med = statistics.median(d_times)
        return {
            "orig_size": orig_size,
            "comp_size": comp_size,
            "ratio_pct": (comp_size / orig_size) * 100.0,
            "c_mbs": mb / c_med if c_med > 0 else 0.0,
            "d_mbs": mb / d_med if d_med > 0 else 0.0,
            "c_sec": c_med,
            "d_sec": d_med,
        }

    return summarize(b_size, b_c, b_d), summarize(h_size, h_c, h_d)


def bench_pair_suite(
    base_bin: Path,
    head_bin: Path,
    corpus: list[tuple[str, str, Path]],
    levels: list[int],
    runs: int,
    tmp_dir: Path,
) -> tuple[dict[int, dict], dict[int, dict]]:
    tmp_dir.mkdir(parents=True, exist_ok=True)
    base_results: dict[int, dict] = {}
    head_results: dict[int, dict] = {}
    for lvl in levels:
        b_pf, h_pf = {}, {}
        tot_orig = b_tot_comp = h_tot_comp = 0
        b_c_sec = b_d_sec = h_c_sec = h_d_sec = 0.0
        for cat, fname, fpath in corpus:
            br, hr = bench_pair_file(base_bin, head_bin, fpath, lvl, runs, tmp_dir)
            b_pf[cat] = {"file": fname, **br}
            h_pf[cat] = {"file": fname, **hr}
            tot_orig += br["orig_size"]
            b_tot_comp += br["comp_size"]
            h_tot_comp += hr["comp_size"]
            b_c_sec += br["c_sec"]
            b_d_sec += br["d_sec"]
            h_c_sec += hr["c_sec"]
            h_d_sec += hr["d_sec"]
        tot_mb = tot_orig / (1024.0 * 1024.0)
        base_results[lvl] = {
            "orig_size": tot_orig,
            "comp_size": b_tot_comp,
            "ratio_pct": (b_tot_comp / tot_orig) * 100.0,
            "c_mbs": tot_mb / b_c_sec if b_c_sec > 0 else 0.0,
            "d_mbs": tot_mb / b_d_sec if b_d_sec > 0 else 0.0,
            "per_file": b_pf,
        }
        head_results[lvl] = {
            "orig_size": tot_orig,
            "comp_size": h_tot_comp,
            "ratio_pct": (h_tot_comp / tot_orig) * 100.0,
            "c_mbs": tot_mb / h_c_sec if h_c_sec > 0 else 0.0,
            "d_mbs": tot_mb / h_d_sec if h_d_sec > 0 else 0.0,
            "per_file": h_pf,
        }
    return base_results, head_results


def fmt_pct_delta(base_val: float, head_val: float, higher_is_better: bool = True) -> str:
    if base_val == 0:
        return "n/a"
    diff = ((head_val - base_val) / base_val) * 100.0
    sign = "+" if diff >= 0 else ""
    if abs(diff) < 1.5:
        badge = ""
    elif (diff > 0) == higher_is_better:
        badge = " (faster)" if higher_is_better else " (smaller)"
    else:
        badge = " (slower)" if higher_is_better else " (larger)"
    return f"{sign}{diff:.1f}%{badge}"


def fmt_ratio_delta(base_ratio: float, head_ratio: float) -> str:
    diff = head_ratio - base_ratio
    sign = "+" if diff >= 0 else ""
    if abs(diff) < 0.02:
        return f"{sign}{diff:.2f} pp"
    tag = " (better)" if diff < 0 else " (worse)"
    return f"{sign}{diff:.2f} pp{tag}"


def file_kb(path_str: str | None) -> float | None:
    if not path_str:
        return None
    p = Path(path_str)
    return (p.stat().st_size / 1024.0) if p.is_file() else None


def render_markdown(
    base_label: str,
    head_label: str,
    levels: list[int],
    runs: int,
    base_res: dict[int, dict],
    head_res: dict[int, dict],
    base_bin_kb: float | None,
    head_bin_kb: float | None,
    base_lib_kb: float | None,
    head_lib_kb: float | None,
) -> str:
    tot_mb = base_res[levels[0]]["orig_size"] / (1024.0 * 1024.0)
    lines: list[str] = [
        "<!-- lpgz-pr-benchmark -->",
        "## LPGZ PR Benchmark: Target vs. Incoming Branch",
        "",
        f"- **Target (`base`)**: `{base_label}`",
        f"- **Incoming (`head`)**: `{head_label}`",
        f"- **Corpus**: 6 categories ({tot_mb:.2f} MB total) · {runs}-run warmed median · SHA-256 verified",
        "",
    ]

    # Binary size table
    if base_bin_kb is not None and head_bin_kb is not None:
        lines.extend([
            "### Binary Footprint",
            "",
            "| Artifact | Target (`base`) | Incoming (`head`) | Delta |",
            "|---|---:|---:|---:|",
            f"| `lpgz` CLI | {base_bin_kb:.1f} KB | {head_bin_kb:.1f} KB | {head_bin_kb - base_bin_kb:+.1f} KB |",
        ])
        if base_lib_kb is not None and head_lib_kb is not None:
            lines.append(
                f"| `liblpgz` shared lib | {base_lib_kb:.1f} KB | {head_lib_kb:.1f} KB | {head_lib_kb - base_lib_kb:+.1f} KB |"
            )
        lines.append("")

    # Aggregate table across all levels
    lines.extend([
        "### Aggregate Performance by Compression Level",
        "",
        "| Level | Ratio (`base` → `head`) | Δ Ratio | Compress MB/s (`base` → `head`) | Δ Comp | Decompress MB/s (`base` → `head`) | Δ Decomp |",
        "|:---:|---:|---:|---:|---:|---:|---:|",
    ])
    for lvl in levels:
        b = base_res[lvl]
        h = head_res[lvl]
        lines.append(
            f"| `-{lvl}` | {b['ratio_pct']:.2f}% → **{h['ratio_pct']:.2f}%** | {fmt_ratio_delta(b['ratio_pct'], h['ratio_pct'])} "
            f"| {b['c_mbs']:.1f} → **{h['c_mbs']:.1f}** | {fmt_pct_delta(b['c_mbs'], h['c_mbs'], True)} "
            f"| {b['d_mbs']:.1f} → **{h['d_mbs']:.1f}** | {fmt_pct_delta(b['d_mbs'], h['d_mbs'], True)} |"
        )
    lines.append("")

    # Per-category collapsible breakdown for key levels
    detail_levels = [l for l in (3, 6) if l in levels] or [levels[0]]
    for lvl in detail_levels:
        lines.extend([
            f"<details><summary>Per-Category Breakdown (level <code>-{lvl}</code>)</summary>",
            "",
            "| Category | Ratio (`base` → `head`) | Compress MB/s (`base` → `head`) | Decompress MB/s (`base` → `head`) |",
            "|---|---:|---:|---:|",
        ])
        b_pf = base_res[lvl]["per_file"]
        h_pf = head_res[lvl]["per_file"]
        for cat in b_pf:
            bf = b_pf[cat]
            hf = h_pf[cat]
            lines.append(
                f"| {cat} | {bf['ratio_pct']:.2f}% → {hf['ratio_pct']:.2f}% ({hf['ratio_pct'] - bf['ratio_pct']:+.2f} pp) "
                f"| {bf['c_mbs']:.1f} → {hf['c_mbs']:.1f} ({fmt_pct_delta(bf['c_mbs'], hf['c_mbs'], True)}) "
                f"| {bf['d_mbs']:.1f} → {hf['d_mbs']:.1f} ({fmt_pct_delta(bf['d_mbs'], hf['d_mbs'], True)}) |"
            )
        lines.extend(["", "</details>", ""])

    return "\n".join(lines)


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description="Benchmark base vs head lpgz binaries across compression levels.")
    ap.add_argument("--base-bin", required=True, help="Path to target (base) lpgz binary")
    ap.add_argument("--head-bin", required=True, help="Path to incoming (head) lpgz binary")
    ap.add_argument("--base-lib", default=None, help="Optional path to target shared library")
    ap.add_argument("--head-lib", default=None, help="Optional path to incoming shared library")
    ap.add_argument("--base-label", default="main", help="Display label for target ref")
    ap.add_argument("--head-label", default="PR", help="Display label for incoming ref")
    ap.add_argument("--levels", default="1,3,6,12,19", help="Comma-separated compression levels")
    ap.add_argument("--runs", type=int, default=3, help="Timed runs per file/level (after 1 warmup)")
    ap.add_argument("--repo-root", default=".", help="Repo root for sourcing real Rust code into corpus")
    ap.add_argument("--out-md", default=None, help="Optional path to write Markdown report")
    args = ap.parse_args()

    levels = [int(x.strip()) for x in args.levels.split(",") if x.strip()]
    base_bin = Path(args.base_bin).resolve()
    head_bin = Path(args.head_bin).resolve()
    repo_root = Path(args.repo_root).resolve()

    with tempfile.TemporaryDirectory(prefix="lpgz_pr_bench_") as td:
        td_path = Path(td)
        corpus = generate_corpus(td_path / "corpus", repo_root)
        base_res, head_res = bench_pair_suite(
            base_bin, head_bin, corpus, levels, args.runs, td_path / "run_tmp"
        )

    md = render_markdown(
        base_label=args.base_label,
        head_label=args.head_label,
        levels=levels,
        runs=args.runs,
        base_res=base_res,
        head_res=head_res,
        base_bin_kb=file_kb(args.base_bin),
        head_bin_kb=file_kb(args.head_bin),
        base_lib_kb=file_kb(args.base_lib),
        head_lib_kb=file_kb(args.head_lib),
    )

    if args.out_md:
        Path(args.out_md).write_text(md, encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
