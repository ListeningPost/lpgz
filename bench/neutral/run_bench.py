#!/usr/bin/env python3
"""Sequential, resumable compression benchmark."""
import argparse, csv, hashlib, os, subprocess, time
from pathlib import Path
import sys, shutil
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.dont_write_bytecode = True
from bench_paths import REPO, REFERENCE, ROOT, OUT, LPGZ, resolve_exe, protect

p = argparse.ArgumentParser()
p.add_argument("--root", type=Path, default=ROOT)
p.add_argument("--out", type=Path, default=OUT)
p.add_argument("--lpgz", default=str(LPGZ))
p.add_argument("--runs", type=int, default=3)
p.add_argument("--limit-files", type=int)
p.add_argument("--only-config", action="append")
a = p.parse_args()

# name, tool, compression flags, Ultra subset only
configs = []
for level in (1, 3, 6, 19):
    configs.append((f"lpgz -{level}", "lpgz", [f"-{level}"], False))
for level in (1, 3, 6, 19):
    configs.append((f"lpgz -{level} -T1", "lpgz", [f"-{level}", "-T1"], False))
for t in (1, 0):
    for level in (1, 3, 9, 19):
        configs.append((f"zstd -{level} -T{t}", "zstd", [f"-{level}", f"-T{t}"], False))
for level in (6, 9):
    configs.append((f"xz -{level}", "xz", [f"-{level}", "-T0"], False))
configs.append(("zstd --ultra -22 -T1", "zstd", ["--ultra", "-22", "-T1"], True))
configs.append(("zstd --ultra -22 -T0", "zstd", ["--ultra", "-22", "-T0"], True))
if a.only_config:
    configs = [c for c in configs if c[0] in a.only_config]

protect(a.out)
bins = {"lpgz": resolve_exe(a.lpgz), "zstd": resolve_exe("zstd"), "xz": resolve_exe("xz")}
for tool, binary in bins.items():
    if not (os.path.isfile(binary) and os.access(binary, os.X_OK)):
        raise SystemExit(f"Executable not found for {tool}: {binary}")
work = a.root / "work"
work.mkdir(parents=True, exist_ok=True)
comp = work / "compressed.bin"
dec = work / "decoded.bin"
fields = ["corpus","file","config","run","original_bytes","compressed_bytes",
          "compress_s","decompress_s",
          "compress_cpu_s","decompress_cpu_s","original_sha256","decoded_sha256","verified","status","error"]
env = dict(os.environ, LC_ALL="C")
for k in ("LPGZ_MODEL","ZSTD_CLEVEL","XZ_DEFAULTS","XZ_OPT","ZSTD_NBTHREADS"):
    env.pop(k, None)

def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(1024 * 1024):
            h.update(b)
    return h.hexdigest()

def measure(cmd, source, dest):
    # Warm the input into the page cache outside the measured interval.
    with open(source, "rb") as f:
        while f.read(1024 * 1024):
            pass
    errpath = work / "stderr.txt"
    with open(errpath, "wb") as err, open(dest, "wb") as dst:
        t0 = time.perf_counter()
        proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=dst, stderr=err, env=env)
        _, status, usage = os.wait4(proc.pid, 0)
        t1 = time.perf_counter()
        proc.returncode = os.waitstatus_to_exitcode(status)
    if proc.returncode:
        raise RuntimeError(f"{cmd!r} exited {proc.returncode}: {errpath.read_text(errors='replace')[-1000:]}")
    return t1-t0, usage.ru_maxrss, usage.ru_utime+usage.ru_stime

with open(a.out/"corpus.csv", newline="") as f:
    files = list(csv.DictReader(f))
if a.limit_files:
    files = files[:a.limit_files]

ultra = set()
for group in dict.fromkeys(f["corpus"] for f in files):
    groupfiles = [f for f in files if f["corpus"] == group]
    if group == "upstream":
        ultra.update((f["corpus"],f["file"]) for f in groupfiles)
    else:
        smallest = min(groupfiles, key=lambda f:int(f["bytes"]))
        ultra.add((smallest["corpus"],smallest["file"]))

raw = a.out/"raw.csv"
done = set()
if raw.exists():
    with open(raw, newline="") as f:
        for r in csv.DictReader(f):
            done.add((r["corpus"],r["file"],r["config"],int(r["run"])))
new = not raw.exists()
start = time.time()
with open(raw,"a",newline="") as out:
    w = csv.DictWriter(out,fieldnames=fields)
    if new:
        w.writeheader()
    for fi, f in enumerate(files):
        src=a.root/"corpus"/f["corpus"]/f["file"]
        if sha(src) != f["sha256"]:
            raise SystemExit(f"Input checksum changed: {src}")
        active=[c for c in configs if not c[3] or (f["corpus"],f["file"]) in ultra]
        fs=time.time()
        for run in range(1,a.runs+1):
            shift=(run-1+fi) % max(1,len(active))
            ordered=active[shift:]+active[:shift]
            if run % 2 == 0:
                ordered=list(reversed(ordered))
            for name,tool,flags,_ in ordered:
                if (f["corpus"],f["file"],name,run) in done:
                    continue
                row=dict(corpus=f["corpus"],file=f["file"],config=name,run=run,
                         original_bytes=f["bytes"],original_sha256=f["sha256"],verified="FAIL",status="ERROR",error="")
                try:
                    comp.unlink(missing_ok=True)
                    dec.unlink(missing_ok=True)
                    binary=bins[tool]
                    ct,cm,cc=measure([binary,*flags,"-q","-c",str(src)],src,comp)
                    row.update(compressed_bytes=comp.stat().st_size,compress_s=f"{ct:.6f}",
                               compress_cpu_s=f"{cc:.6f}")
                    dt,dm,dc=measure([binary,"-d","-q","-c",str(comp)],comp,dec)
                    row.update(decompress_s=f"{dt:.6f}",decompress_cpu_s=f"{dc:.6f}")
                    dh=sha(dec)
                    row["decoded_sha256"]=dh
                    row["verified"]="PASS" if dh==f["sha256"] else "FAIL"
                    row["status"]="OK" if dh==f["sha256"] else "MISMATCH"
                except Exception as e:
                    row["error"]=str(e)
                    print("ERROR",f["file"],name,e,flush=True)
                w.writerow(row)
                out.flush()
        print(f"[{time.time()-start:.1f}s] {fi+1}/{len(files)} {f['corpus']}/{f['file']} ({int(f['bytes']):,} bytes) {time.time()-fs:.1f}s",flush=True)
print("DONE",flush=True)
with open(raw,newline="") as f:
    failed=sum(r["verified"]!="PASS" for r in csv.DictReader(f))
if failed:
    raise SystemExit(f"{failed} benchmark rows failed; see {raw}")
