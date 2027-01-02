#!/usr/bin/env python3
"""
Compare two `lpgz` binaries (target branch vs incoming PR branch) — plus optional
`zstd` reference — across multiple compression levels (-1, -3, -6, -12, -19)
on 8 real-world diverse filetypes (RFC text, Rust, JSON, C, HTML, prose, CSV, PDF).

Zero external dependencies (Python 3 stdlib only).
"""

from __future__ import annotations

import argparse
import hashlib
import os
import random
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

# 8 real-world public files covering diverse formats (cached across CI runs).
REAL_CORPUS_SPEC: list[tuple[str, str, str, int]] = [
    ("Technical Text", "rfc1951.txt", "https://www.rfc-editor.org/rfc/rfc1951.txt", 10_000),
    (
        "Rust Source",
        "rust_lib.rs",
        "https://raw.githubusercontent.com/rust-lang/cargo/f4ff71ccbdaaa1ab8c5f1c317ef29b2d4ce8a96b/src/resolver/mod.rs",
        20_000,
    ),
    (
        "JSON",
        "gitignore_all.json",
        "https://raw.githubusercontent.com/SchemaStore/schemastore/master/src/api/json/catalog.json",
        50_000,
    ),
    (
        "C Source",
        "sqlite_shell.c",
        "https://raw.githubusercontent.com/sqlite/sqlite/master/src/shell.c.in",
        100_000,
    ),
    (
        "HTML",
        "wiki_comp.html",
        "https://en.wikipedia.org/wiki/Data_compression",
        50_000,
    ),
    (
        "English Prose",
        "moby_dick.txt",
        "https://www.gutenberg.org/cache/epub/2701/pg2701.txt",
        200_000,
    ),
    (
        "Tabular CSV",
        "world_cities.csv",
        "https://raw.githubusercontent.com/datasets/world-cities/master/data/world-cities.csv",
        100_000,
    ),
    (
        "PDF Document",
        "arxiv_paper.pdf",
        "https://arxiv.org/pdf/1706.03762.pdf",
        200_000,
    ),
]


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def seed_for(s: str) -> int:
    return int.from_bytes(hashlib.sha256(s.encode()).digest()[:4], "little")


def fallback_payload(filename: str, repo_root: Path) -> bytes:
    """Deterministic fallback payload if an upstream URL is unreachable in CI."""
    rng = random.Random(seed_for(filename))
    if filename.endswith(".rs"):
        src_dir = repo_root / "rust" / "src"
        parts = [p.read_bytes() for p in sorted(src_dir.rglob("*.rs"))] if src_dir.is_dir() else []
        blob = b"\n".join(parts) if parts else (b"fn main() {}\n" * 4000)
        return blob[:200_000]
    if filename.endswith(".json"):
        rows = ['{"items":[']
        for i in range(3000):
            c = "," if i else ""
            rows.append(f'{c}{{"id":{i},"name":"item_{i:05d}","v":{rng.randint(1, 99999)}}}')
        rows.append("]}")
        return "".join(rows).encode()
    if filename.endswith(".csv"):
        lines = ["city,country,subcountry,geonameid\n"]
        for i in range(15_000):
            lines.append(f"City{i % 900},Country{i % 120},Region{i % 45},{100000 + i}\n")
        return "".join(lines).encode()
    if filename.endswith(".html"):
        parts = ["<!doctype html><html><body>"]
        for i in range(2500):
            parts.append(f'<section id="s{i}"><h2>Topic {i}</h2><p>Compression block {i}.</p></section>\n')
        parts.append("</body></html>")
        return "".join(parts).encode()
    if filename.endswith(".pdf"):
        buf = bytearray(b"%PDF-1.7\n")
        for blk in range(32):
            buf.extend(f"{blk} 0 obj\n<< /Length 4096 >>\nstream\n".encode())
            buf.extend(rng.randbytes(4096))
            buf.extend(b"\nendstream\nendobj\n")
        return bytes(buf)
    words = ["compression", "entropy", "model", "stream", "block", "symbol", "context", "frame", "table", "decode"]
    out = []
    for i in range(8000):
        out.append(" ".join(rng.choice(words) for _ in range(12)) + f" [{i}]\n")
    return "".join(out).encode()


def prepare_corpus(corpus_dir: Path, repo_root: Path, offline: bool = False) -> list[tuple[str, str, Path, str]]:
    """
    Ensure all 8 real-world filetypes exist in `corpus_dir` (downloading any missing ones
    with a deterministic fallback only when offline mode is explicitly requested).
    """
    corpus_dir.mkdir(parents=True, exist_ok=True)
    files: list[tuple[str, str, Path, str]] = []

    for cat, fname, url, min_bytes in REAL_CORPUS_SPEC:
        fpath = corpus_dir / fname
        source = "cached"
        if not (fpath.is_file() and fpath.stat().st_size >= min_bytes):
            downloaded = False
            error = "offline mode"
            if not offline:
                try:
                    req = urllib.request.Request(
                        url,
                        headers={"User-Agent": "lpgz-ci-benchmark/1.0 (+https://github.com/ListeningPost/lpgz)"},
                    )
                    with urllib.request.urlopen(req, timeout=25) as resp:
                        data = resp.read()
                    if len(data) >= min_bytes:
                        fpath.write_bytes(data)
                        downloaded = True
                        source = "downloaded"
                    else:
                        error = f"received {len(data)} bytes; expected at least {min_bytes}"
                except Exception as exc:
                    error = str(exc)
            if not downloaded:
                if not offline:
                    raise SystemExit(f"error: failed to fetch benchmark file {fname} ({url}): {error}")
                message = f"Using fallback data for benchmark file {fname}; offline mode was requested."
                if os.environ.get("GITHUB_ACTIONS") == "true":
                    print(f"::warning::{message}", file=sys.stderr)
                else:
                    print(f"[warn] {message}", file=sys.stderr)
                fpath.write_bytes(fallback_payload(fname, repo_root))
                source = "fallback"
        files.append((cat, fname, fpath, source))

    return files


def run_codec_once(
    binary: Path,
    src_path: Path,
    comp_path: Path,
    dec_path: Path,
    level: int | None,
    orig_hash: str,
    verify: bool,
) -> tuple[int, float, float]:
    enc_cmd = [str(binary)]
    if level is not None:
        enc_cmd.append(f"-{level}")
    enc_cmd.extend(["-f", str(src_path), "-o", str(comp_path)])

    t0 = time.perf_counter()
    subprocess.run(enc_cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    t1 = time.perf_counter()
    comp_size = comp_path.stat().st_size

    dec_cmd = [str(binary), "-d", "-f", str(comp_path), "-o", str(dec_path)]
    t2 = time.perf_counter()
    subprocess.run(dec_cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    t3 = time.perf_counter()

    if verify:
        dec_hash = sha256_bytes(dec_path.read_bytes())
        if dec_hash != orig_hash:
            raise RuntimeError(
                f"SHA-256 mismatch for {binary} -{level} on {src_path.name}: "
                f"expected {orig_hash}, got {dec_hash}"
            )
    return comp_size, t1 - t0, t3 - t2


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

    b_comp = tmp_dir / f"{src_path.name}.l{level}.base.lpgz"
    b_dec = tmp_dir / f"{src_path.name}.l{level}.base.dec"
    h_comp = tmp_dir / f"{src_path.name}.l{level}.head.lpgz"
    h_dec = tmp_dir / f"{src_path.name}.l{level}.head.dec"

    b_size, _, _ = run_codec_once(base_bin, src_path, b_comp, b_dec, level, orig_hash, True)
    h_size, _, _ = run_codec_once(head_bin, src_path, h_comp, h_dec, level, orig_hash, True)

    b_c, b_d, h_c, h_d = [], [], [], []
    for r in range(runs):
        if r % 2 == 0:
            _, ct, dt = run_codec_once(base_bin, src_path, b_comp, b_dec, level, orig_hash, False)
            b_c.append(ct)
            b_d.append(dt)
            _, ct, dt = run_codec_once(head_bin, src_path, h_comp, h_dec, level, orig_hash, False)
            h_c.append(ct)
            h_d.append(dt)
        else:
            _, ct, dt = run_codec_once(head_bin, src_path, h_comp, h_dec, level, orig_hash, False)
            h_c.append(ct)
            h_d.append(dt)
            _, ct, dt = run_codec_once(base_bin, src_path, b_comp, b_dec, level, orig_hash, False)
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


def bench_zstd_reference(
    zstd_bin: Path,
    corpus: list[tuple[str, str, Path, str]],
    runs: int,
    tmp_dir: Path,
) -> dict:
    tmp_dir.mkdir(parents=True, exist_ok=True)
    per_file = {}
    tot_orig = tot_comp = 0
    tot_c = tot_d = 0.0
    for cat, fname, fpath, _ in corpus:
        raw = fpath.read_bytes()
        orig_size = len(raw)
        orig_hash = sha256_bytes(raw)
        comp = tmp_dir / f"{fname}.zst"
        dec = tmp_dir / f"{fname}.zst.dec"
        c_size, _, _ = run_codec_once(zstd_bin, fpath, comp, dec, None, orig_hash, True)
        c_times, d_times = [], []
        for _ in range(runs):
            _, ct, dt = run_codec_once(zstd_bin, fpath, comp, dec, None, orig_hash, False)
            c_times.append(ct)
            d_times.append(dt)
        c_med = statistics.median(c_times)
        d_med = statistics.median(d_times)
        mb = orig_size / (1024.0 * 1024.0)
        per_file[cat] = {
            "file": fname,
            "orig_size": orig_size,
            "comp_size": c_size,
            "ratio_pct": (c_size / orig_size) * 100.0,
            "c_mbs": mb / c_med if c_med > 0 else 0.0,
            "d_mbs": mb / d_med if d_med > 0 else 0.0,
        }
        tot_orig += orig_size
        tot_comp += c_size
        tot_c += c_med
        tot_d += d_med
    tot_mb = tot_orig / (1024.0 * 1024.0)
    return {
        "orig_size": tot_orig,
        "comp_size": tot_comp,
        "ratio_pct": (tot_comp / tot_orig) * 100.0,
        "c_mbs": tot_mb / tot_c if tot_c > 0 else 0.0,
        "d_mbs": tot_mb / tot_d if tot_d > 0 else 0.0,
        "per_file": per_file,
    }


def bench_pair_suite(
    base_bin: Path,
    head_bin: Path,
    corpus: list[tuple[str, str, Path, str]],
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
        for cat, fname, fpath, _ in corpus:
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
    corpus: list[tuple[str, str, Path, str]],
    base_res: dict[int, dict],
    head_res: dict[int, dict],
    zstd_res: dict | None,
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
        f"- **Corpus**: {len(corpus)} real-world filetypes ({tot_mb:.2f} MB total) · {runs}-run interleaved median · SHA-256 verified",
        "",
    ]

    fallbacks = [fname for _, fname, _, source in corpus if source == "fallback"]
    if fallbacks:
        lines[6:6] = [f"- **Warning**: fallback data used for: {', '.join(fallbacks)}", ""]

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

    lines.extend([
        "### Aggregate Performance by Compression Level",
        "",
        "| Level | Ratio (`base` → `head`) | Δ Ratio | Compress MB/s (`base` → `head`) | Δ Comp | Decompress MB/s (`base` → `head`) | Δ Decomp |",
        "|:---:|---:|---:|---:|---:|---:|---:|",
    ])
    if zstd_res is not None:
        lines.append(
            f"| `zstd` *(ref)* | {zstd_res['ratio_pct']:.2f}% | — | {zstd_res['c_mbs']:.1f} | — | {zstd_res['d_mbs']:.1f} | — |"
        )
    for lvl in levels:
        b = base_res[lvl]
        h = head_res[lvl]
        lines.append(
            f"| `-{lvl}` | {b['ratio_pct']:.2f}% → **{h['ratio_pct']:.2f}%** | {fmt_ratio_delta(b['ratio_pct'], h['ratio_pct'])} "
            f"| {b['c_mbs']:.1f} → **{h['c_mbs']:.1f}** | {fmt_pct_delta(b['c_mbs'], h['c_mbs'], True)} "
            f"| {b['d_mbs']:.1f} → **{h['d_mbs']:.1f}** | {fmt_pct_delta(b['d_mbs'], h['d_mbs'], True)} |"
        )
    lines.append("")

    detail_levels = [l for l in (3, 6) if l in levels] or [levels[0]]
    for lvl in detail_levels:
        lines.extend([
            f"<details><summary>Per-Filetype Breakdown (level <code>-{lvl}</code>)</summary>",
            "",
        ])
        if zstd_res is not None:
            lines.extend([
                "| Filetype | File | Size | `zstd` Ratio | `lpgz` Ratio (`base` → `head`) | Compress MB/s (`base` → `head`) | Decompress MB/s (`base` → `head`) |",
                "|---|---|---:|---:|---:|---:|---:|",
            ])
        else:
            lines.extend([
                "| Filetype | File | Size | Ratio (`base` → `head`) | Compress MB/s (`base` → `head`) | Decompress MB/s (`base` → `head`) |",
                "|---|---|---:|---:|---:|---:|",
            ])
        b_pf = base_res[lvl]["per_file"]
        h_pf = head_res[lvl]["per_file"]
        for cat in b_pf:
            bf = b_pf[cat]
            hf = h_pf[cat]
            sz_str = (
                f"{bf['orig_size'] / (1024 * 1024):.2f} MB"
                if bf["orig_size"] >= 1024 * 1024
                else f"{bf['orig_size'] / 1024:.0f} KB"
            )
            if zstd_res is not None:
                zf = zstd_res["per_file"][cat]
                lines.append(
                    f"| {cat} | `{bf['file']}` | {sz_str} | {zf['ratio_pct']:.2f}% "
                    f"| {bf['ratio_pct']:.2f}% → {hf['ratio_pct']:.2f}% ({hf['ratio_pct'] - bf['ratio_pct']:+.2f} pp) "
                    f"| {bf['c_mbs']:.1f} → {hf['c_mbs']:.1f} ({fmt_pct_delta(bf['c_mbs'], hf['c_mbs'], True)}) "
                    f"| {bf['d_mbs']:.1f} → {hf['d_mbs']:.1f} ({fmt_pct_delta(bf['d_mbs'], hf['d_mbs'], True)}) |"
                )
            else:
                lines.append(
                    f"| {cat} | `{bf['file']}` | {sz_str} "
                    f"| {bf['ratio_pct']:.2f}% → {hf['ratio_pct']:.2f}% ({hf['ratio_pct'] - bf['ratio_pct']:+.2f} pp) "
                    f"| {bf['c_mbs']:.1f} → {hf['c_mbs']:.1f} ({fmt_pct_delta(bf['c_mbs'], hf['c_mbs'], True)}) "
                    f"| {bf['d_mbs']:.1f} → {hf['d_mbs']:.1f} ({fmt_pct_delta(bf['d_mbs'], hf['d_mbs'], True)}) |"
                )
        lines.extend(["", "</details>", ""])

    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description="Benchmark base vs head lpgz binaries across real-world filetypes.")
    ap.add_argument("--base-bin", required=True, help="Path to target (base) lpgz binary")
    ap.add_argument("--head-bin", required=True, help="Path to incoming (head) lpgz binary")
    ap.add_argument("--base-lib", default=None, help="Optional path to target shared library")
    ap.add_argument("--head-lib", default=None, help="Optional path to incoming shared library")
    ap.add_argument("--base-label", default="main", help="Display label for target ref")
    ap.add_argument("--head-label", default="PR", help="Display label for incoming ref")
    ap.add_argument("--levels", default="1,3,6,12,19", help="Comma-separated compression levels")
    ap.add_argument("--runs", type=int, default=3, help="Timed runs per file/level (after 1 warmup)")
    ap.add_argument("--repo-root", default=".", help="Repo root for fallback Rust source")
    ap.add_argument("--corpus-dir", default=None, help="Persistent directory to cache the 8 real-world files")
    ap.add_argument("--offline", action="store_true", help="Do not download missing corpus files")
    ap.add_argument("--with-zstd", action="store_true", help="Include system zstd reference row if available")
    ap.add_argument("--out-md", default=None, help="Optional path to write Markdown report")
    args = ap.parse_args()

    levels = [int(x.strip()) for x in args.levels.split(",") if x.strip()]
    base_bin = Path(args.base_bin).resolve()
    head_bin = Path(args.head_bin).resolve()
    repo_root = Path(args.repo_root).resolve()

    with tempfile.TemporaryDirectory(prefix="lpgz_pr_bench_") as td:
        td_path = Path(td)
        c_dir = Path(args.corpus_dir).expanduser().resolve() if args.corpus_dir else (td_path / "corpus")
        corpus = prepare_corpus(c_dir, repo_root, offline=args.offline)
        zstd_res = None
        if args.with_zstd:
            zstd_exe = shutil.which("zstd")
            if zstd_exe:
                zstd_res = bench_zstd_reference(Path(zstd_exe), corpus, args.runs, td_path / "zstd_tmp")
        base_res, head_res = bench_pair_suite(
            base_bin, head_bin, corpus, levels, args.runs, td_path / "run_tmp"
        )

    md = render_markdown(
        base_label=args.base_label,
        head_label=args.head_label,
        levels=levels,
        runs=args.runs,
        corpus=corpus,
        base_res=base_res,
        head_res=head_res,
        zstd_res=zstd_res,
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
