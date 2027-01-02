#!/usr/bin/env python3
import argparse, ctypes.util, sysconfig, ctypes, subprocess, tempfile, hashlib
from pathlib import Path

import sys, shutil
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.dont_write_bytecode = True
from bench_paths import REPO, REFERENCE, ROOT, OUT, LPGZ, resolve_exe, protect
ap=argparse.ArgumentParser()
ap.add_argument("--repo",type=Path,default=REPO)
ap.add_argument("--root",type=Path,default=ROOT)
ap.add_argument("--lpgz",type=Path,default=LPGZ)
ap.add_argument("--libzstd",help="path to the system libzstd shared library")
a=ap.parse_args()
repo=a.repo.resolve()
L=str(a.lpgz.resolve())
build=Path(L).parent
lib=str(build/"liblpgz.so")
sample=a.root/"corpus"/"upstream"/"rfc1951.txt"
data=sample.read_bytes() if sample.is_file() else (b"Lossless compression compatibility test.\n" * 2000)

def run(label, cmd, cwd, inp=None):
    p = subprocess.run(cmd, cwd=cwd, input=inp, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=30)
    err = p.stderr.decode(errors="replace").strip().replace(str(cwd), "<tmp>")
    print(f"{label}: exit={p.returncode}; stdout={len(p.stdout)} bytes; "
          f"stdout_matches_original={p.stdout == data}; stderr={err!r}")
    return p

with tempfile.TemporaryDirectory() as td:
    d = Path(td)
    (d/"in").write_bytes(data)
    subprocess.run(["zstd", "-q", "-3", "-f", "in", "-o", "real.zst"], cwd=d, check=True)
    subprocess.run([L, "-q", "-3", "-f", "in", "-o", "own.lp"], cwd=d, check=True)
    z = (d/"real.zst").read_bytes()
    o = (d/"own.lp").read_bytes()
    print("zstd magic:", z[:4].hex(), "lpgz magic:", repr(o[:4]))
    run("lpgz -d real.zst to file", [L,"-d","-f","real.zst","-o","out1"], d)
    print("file out1 exists:", (d/"out1").exists())
    run("lpgz -dc < real.zst", [L,"-dc"], d, z)
    run("lpgz -t real.zst", [L,"-t","real.zst"], d)
    run("zstd -dc < own.lp", ["zstd","-dc"], d, o)
    run("lpgz -dc < own.lp", [L,"-dc"], d, o)

    nm = subprocess.run(["nm","-D","--defined-only",lib], capture_output=True,text=True,check=True).stdout
    syms = sorted(line.split()[-1] for line in nm.splitlines() if line.strip())
    zs = [s for s in syms if s.startswith("ZSTD_")]
    print(f"dynamic exports: {len(syms)} total; {len(zs)} ZSTD_ symbols")
    print(" ".join(zs))
    real = None
    if a.libzstd:
        real = Path(a.libzstd)
    else:
        multiarch = sysconfig.get_config_var("MULTIARCH") or ""
        for directory in [Path("/usr/lib")/multiarch, Path("/lib")/multiarch, Path("/usr/lib64"),
                          Path("/usr/lib"), Path("/lib"), Path("/usr/local/lib")]:
            candidates = sorted(directory.glob("libzstd.so*"))
            if candidates:
                real = candidates[-1]
                break
        if real is None and shutil.which("ldconfig"):
            cache = subprocess.run(["ldconfig","-p"],capture_output=True,text=True).stdout
            for line in cache.splitlines():
                if line.strip().startswith("libzstd.so") and "=>" in line:
                    real = Path(line.split("=>",1)[1].strip())
                    break
    if real is None:
        print("System libzstd was not found; pass --libzstd PATH to compare exported symbols.")
    if real:
        rn = subprocess.run(["nm","-D","--defined-only",str(real)],capture_output=True,text=True).stdout
        rz = {line.split()[-1].split("@")[0] for line in rn.splitlines() if line.strip()}
        rz = {s for s in rz if s.startswith("ZSTD_")}
        print(f"system {real.name}: {len(rz)} ZSTD_ symbols; {len(set(zs)&rz)} shared with lpgz; {len(rz-set(zs))} not exported by lpgz")
        missing = sorted(rz-set(zs))
        print("examples missing:", " ".join(missing[:30]))
    static = subprocess.run(["nm","--defined-only",str(build/"liblpgz.a")],capture_output=True,text=True).stdout
    ss = {line.split()[-1] for line in static.splitlines() if len(line.split()) == 3 and line.split()[-1].startswith("ZSTD_")}
    print("static archive ZSTD_ symbols:",len(ss))

    h = ctypes.CDLL(lib)
    h.ZSTD_compress.restype = ctypes.c_size_t
    h.ZSTD_compress.argtypes = [ctypes.c_void_p,ctypes.c_size_t,ctypes.c_void_p,ctypes.c_size_t,ctypes.c_int]
    h.ZSTD_decompress.restype = ctypes.c_size_t
    h.ZSTD_decompress.argtypes = [ctypes.c_void_p,ctypes.c_size_t,ctypes.c_void_p,ctypes.c_size_t]
    h.ZSTD_isError.restype = ctypes.c_uint
    h.ZSTD_isError.argtypes = [ctypes.c_size_t]
    for label, blob in [("C library decode real zstd",z),("C API decode own lpgz",o)]:
        dst=ctypes.create_string_buffer(len(data)+1024)
        src=ctypes.create_string_buffer(blob)
        n=h.ZSTD_decompress(dst,len(dst),src,len(blob))
        print(f"{label}: return={n}; isError={h.ZSTD_isError(n)}; matches={not h.ZSTD_isError(n) and dst.raw[:n]==data}")
    dst=ctypes.create_string_buffer(len(data)*2+65536)
    src=ctypes.create_string_buffer(data)
    n=h.ZSTD_compress(dst,len(dst),src,len(data),3)
    print(f"C API compress: return={n}; isError={h.ZSTD_isError(n)}; magic={dst.raw[:4]!r}")

    for label, libs in [("lpgz only",["-L"+str(build),"-llpgz"])]:
        p=subprocess.run(["cc","-std=c99","-O2","-Wall","-Wextra","-Werror","-I"+str(repo/"include"),str(repo/"tests/c_abi_test.c"),*libs,"-Wl,-rpath,"+str(build),"-o",str(d/"c_test")],capture_output=True,text=True)
        print("compile C ABI test:",p.returncode,p.stderr.strip())
        if p.returncode==0:
            q=subprocess.run([str(d/"c_test")],capture_output=True,text=True,timeout=60)
            print("run C ABI test:",q.returncode,q.stdout.strip(),q.stderr.strip())
