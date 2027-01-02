#!/usr/bin/env python3
"""Download and generate the benchmark corpus."""
import urllib.error
import argparse, concurrent.futures, csv, hashlib, json, os, random, shutil, subprocess, sys, urllib.request, zipfile
from pathlib import Path
import sys, shutil
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.dont_write_bytecode = True
from bench_paths import REPO, REFERENCE, ROOT, OUT, LPGZ, resolve_exe, protect

p = argparse.ArgumentParser()
p.add_argument("--root", type=Path, default=ROOT, help="directory for downloads and corpus")
p.add_argument("--scratch", type=Path, help="download cache (default: ROOT/downloads)")
p.add_argument("--out", type=Path, default=OUT, help="directory for the generated corpus.csv")
p.add_argument("--elf-file", type=Path, help="use a previously saved ELF corpus file")
a = p.parse_args()
protect(a.out)
for existing in ("raw.csv", "memory.csv"):
    if (a.out / existing).exists():
        raise SystemExit(f"{a.out / existing} already exists. Use a new --out directory to prepare a new corpus.")
a.scratch = a.scratch or a.root / "downloads"
a.scratch.mkdir(parents=True, exist_ok=True)
a.out.mkdir(parents=True, exist_ok=True)
corpus = a.root / "corpus"
rows = []

def fetch(url, dest):
    dest = Path(dest)
    if dest.exists() and dest.stat().st_size:
        return dest
    req = urllib.request.Request(url, headers={"User-Agent": "compression-benchmark/1.0"})
    with urllib.request.urlopen(req, timeout=120) as r, open(str(dest) + ".part", "wb") as f:
        shutil.copyfileobj(r, f)
    os.replace(str(dest) + ".part", dest)
    return dest

def add(group, name, data, source):
    d = corpus / group
    d.mkdir(parents=True, exist_ok=True)
    (d / name).write_bytes(data)
    rows.append(dict(corpus=group, file=name, bytes=len(data), sha256=hashlib.sha256(data).hexdigest(), source=source))

sys.dont_write_bytecode = True
# The URLs used for the published benchmark, independent of later CI changes.
REAL_CORPUS_SPEC = [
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


def upstream(spec):
    _, name, url, minimum = spec
    # No synthetic fallbacks: fail if a real public file cannot be fetched.
    dest = a.scratch / ("upstream-" + name)
    meta = a.scratch / ("upstream-" + name + ".source")
    if dest.exists() and meta.exists():
        return name, meta.read_text(), dest.read_bytes()
    if name != "rust_lib.rs":
        return name, url, fetch(url, dest).read_bytes()
    base = "https://raw.githubusercontent.com/rust-lang/cargo/f4ff71ccbdaaa1ab8c5f1c317ef29b2d4ce8a96b/src/resolver/"
    parts = ["mod.rs", "features.rs", "errors.rs", "dep_cache.rs", "encode.rs"]
    chunks = [fetch(base + n, a.scratch / ("cargo-resolver-" + n)).read_bytes() for n in parts]
    data = b"\n".join(chunks)
    dest.write_bytes(data)
    source = "concatenation of " + base + "{" + ",".join(parts) + "}"
    meta.write_text(source)
    return name, source, data

with concurrent.futures.ThreadPoolExecutor(10) as ex:
    sil_url = "https://sun.aei.polsl.pl/~sdeor/corpus/silesia.zip"
    sil = ex.submit(fetch, sil_url, a.scratch / "silesia.zip")
    kernel_url = "https://cdn.kernel.org/pub/linux/kernel/v6.x/linux-6.1.1.tar.xz"
    ker = ex.submit(fetch, kernel_url, a.scratch / "linux-6.1.1.tar.xz")
    for name, url, data in ex.map(upstream, REAL_CORPUS_SPEC):
        add("upstream", name, data, url)
    with zipfile.ZipFile(sil.result()) as z:
        for name in sorted(z.namelist()):
            if not name.endswith("/"):
                add("silesia", Path(name).name, z.read(name), sil_url)

    # Fixed prefix of the uncompressed kernel tar keeps the slow levels tractable.
    data = subprocess.Popen(["xz", "-dc", str(ker.result())], stdout=subprocess.PIPE)
    prefix = data.stdout.read(16 * 1024 * 1024)
    data.stdout.close()
    data.terminate()
    data.wait()
    assert len(prefix) == 16 * 1024 * 1024
    add("binary", "linux-6.1.1-first16MiB.tar", prefix, kernel_url + " (decompressed; first 16777216 bytes)")

if a.elf_file:
    elf = bytearray(a.elf_file.read_bytes())
    used = ["user-supplied ELF file"]
else:
    # ELF executables installed on this machine, concatenated up to 16 MiB.
    elf = bytearray()
    used = []
    for c in ["/usr/bin/rustc", "/usr/bin/cargo", "/usr/bin/git", "/usr/bin/bash", "/usr/bin/python3"]:
        real = os.path.realpath(c if os.path.isfile(c) else (shutil.which(Path(c).name) or c))
        if not os.path.isfile(real):
            continue
        b = Path(real).read_bytes()
        if b[:4] == bytes([0x7f, 0x45, 0x4c, 0x46]):
            chunk = b[:16 * 1024 * 1024 - len(elf)]
            elf.extend(chunk)
            used.append(f"{Path(c).name} ({len(chunk)} bytes)")
        if len(elf) >= 16 * 1024 * 1024:
            break

    # If the packaged executables are small, include shared libraries as well.
    if len(elf) < 16 * 1024 * 1024:
        dirs = [Path("/usr/lib/x86_64-linux-gnu"), Path("/usr/lib"), Path("/lib/x86_64-linux-gnu")]
        seen = set()
        libs = []
        for d in dirs:
            if d.is_dir():
                for f in sorted(d.glob("*.so*")):
                    real = os.path.realpath(f)
                    if real not in seen and os.path.isfile(real):
                        seen.add(real)
                        libs.append(Path(real))
        for f in libs:
            with open(f, "rb") as h:
                if h.read(4) != bytes([0x7f, 0x45, 0x4c, 0x46]):
                    continue
                h.seek(0)
                chunk = h.read(16 * 1024 * 1024 - len(elf))
            elf.extend(chunk)
            used.append(f"{f.name} ({len(chunk)} bytes)")
            if len(elf) >= 16 * 1024 * 1024:
                break

if elf:
    add("binary", "elf-binaries.bin", bytes(elf), "concatenated local ELF files: " + ", ".join(used))

rng = random.Random(123)
services = ["auth-api", "billing-worker", "search-indexer", "edge-proxy", "ml-inference", "storage-node"]
paths = ["/v1/users", "/v1/orders", "/v1/search", "/health", "/v1/login", "/v1/items"]
out = []
size = 0
i = 0
while size < 8 * 1024 * 1024:
    rec = {
        "time": f"2026-12-31T{12 + (i // 36000) % 12:02d}:{(i // 600) % 60:02d}:{(i // 10) % 60:02d}.{i % 10}00Z",
        "level": rng.choices(["INFO", "WARN", "ERROR", "DEBUG"], [80, 10, 2, 8])[0],
        "service": rng.choice(services),
        "host": f"node-{rng.randrange(1, 20):02d}",
        "request_id": f"{rng.getrandbits(64):016x}",
        "method": rng.choice(["GET", "GET", "GET", "POST"]),
        "path": rng.choice(paths),
        "status": rng.choices([200, 201, 304, 404, 500], [80, 8, 5, 5, 2])[0],
        "latency_ms": round(rng.lognormvariate(3, 0.7), 2),
        "bytes": rng.randrange(0, 50000),
        "message": rng.choice(["request completed", "request completed", "cache miss", "retrying upstream request"]),
    }
    line = (json.dumps(rec, separators=(",", ":")) + "\n").encode()
    out.append(line)
    size += len(line)
    i += 1
add("logs", "json-service.jsonl", b"".join(out), "deterministic synthetic JSON service log, seed 123")

with open(a.out / "corpus.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["corpus", "file", "bytes", "sha256", "source"])
    w.writeheader()
    w.writerows(rows)
for r in rows:
    print(f'{r["corpus"]:10} {r["file"]:32} {r["bytes"]:12,}')

if (REFERENCE / "corpus.csv").exists():
    with open(REFERENCE / "corpus.csv", newline="") as f:
        reference = {(r["corpus"], r["file"]): r["sha256"] for r in csv.DictReader(f)}
    current = {(r["corpus"], r["file"]): r["sha256"] for r in rows}
    matched = sum(reference[k] == current.get(k) for k in reference)
    print(f"SHA-256 matches published corpus: {matched}/{len(reference)}")
    for k in sorted(set(reference) | set(current)):
        if reference.get(k) != current.get(k):
            print(f"Note: {k[0]}/{k[1]} differs from the published corpus.")
