#!/usr/bin/env python3
"""Separate peak-RSS pass with GNU time, so its wrapper does not affect timed runs.
Measures every upstream file plus the largest file in each other corpus."""
import csv, hashlib, os, subprocess
from pathlib import Path

import sys, shutil
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.dont_write_bytecode = True
from bench_paths import REPO, REFERENCE, ROOT, OUT, LPGZ, resolve_exe, protect
import argparse
ap=argparse.ArgumentParser()
ap.add_argument("--root",type=Path,default=ROOT)
ap.add_argument("--out",type=Path,default=OUT)
ap.add_argument("--lpgz",default=str(LPGZ))
a=ap.parse_args()
protect(a.out)
P=a.out
root=a.root
work=root/"work"
comp=work/"mem-compressed"
dec=work/"mem-decoded"
tf=work/"mem-time.txt"
work.mkdir(parents=True,exist_ok=True)
timer=None
for candidate in (shutil.which("gtime"),"/usr/bin/time",shutil.which("time")):
 if candidate and os.path.isfile(candidate):
  check=subprocess.run([candidate,"--version"],capture_output=True,text=True)
  if "GNU" in check.stdout:
   timer=candidate
   break
if timer is None:
 raise SystemExit("GNU time is required for memory measurements.")

def load(p):
 with open(p,newline="") as f: return list(csv.DictReader(f))

corpus=load(P/"corpus.csv")
selected=[]
for g in dict.fromkeys(f["corpus"] for f in corpus):
 fs=[f for f in corpus if f["corpus"]==g]
 selected += fs if g=="upstream" else [max(fs,key=lambda f:int(f["bytes"]))]

raw=load(P/"raw.csv")
available={}
for r in raw:
 available.setdefault((r["corpus"],r["file"]),[])
 if r["config"] not in available[(r["corpus"],r["file"])]:
  available[(r["corpus"],r["file"])].append(r["config"])

env=dict(os.environ,LC_ALL="C")
for k in ("LPGZ_MODEL","ZSTD_CLEVEL","XZ_DEFAULTS","XZ_OPT","ZSTD_NBTHREADS"):
 env.pop(k,None)

def run(cmd,dest):
 with open(dest,"wb") as out:
  subprocess.run([timer,"-v","-o",str(tf),*cmd],stdout=out,stderr=subprocess.PIPE,env=env,check=True)
 for line in tf.read_text().splitlines():
  if "Maximum resident set size" in line:
   return int(line.rsplit(":",1)[1])
 raise RuntimeError("GNU time did not report RSS")

fields=["corpus","file","config","compress_maxrss_kb","decompress_maxrss_kb","verified"]
outp=P/"memory.csv"
done=set()
if outp.exists():
 done={(r["corpus"],r["file"],r["config"]) for r in load(outp)}
new=not outp.exists()
with open(outp,"a",newline="") as out:
 w=csv.DictWriter(out,fieldnames=fields);
 if new:w.writeheader()
 for f in selected:
  src=root/"corpus"/f["corpus"]/f["file"]
  for c in available.get((f["corpus"],f["file"]),[]):
   if (f["corpus"],f["file"],c) in done:continue
   tool,*flags=c.split()
   if tool=="xz":flags.append("-T0")
   binary=resolve_exe(a.lpgz) if tool=="lpgz" else resolve_exe(tool)
   cm=run([binary,*flags,"-q","-c",str(src)],comp)
   dm=run([binary,"-d","-q","-c",str(comp)],dec)
   h=hashlib.sha256()
   with open(dec,"rb") as d:
    while b:=d.read(1024*1024):h.update(b)
   ok=h.hexdigest()==f["sha256"]
   w.writerow(dict(corpus=f["corpus"],file=f["file"],config=c,compress_maxrss_kb=cm,decompress_maxrss_kb=dm,verified="PASS" if ok else "FAIL"))
   out.flush()
  print("memory",f["corpus"],f["file"],flush=True)
with open(outp,newline="") as f:
 if any(r["verified"]!="PASS" for r in csv.DictReader(f)):
  raise SystemExit("Memory pass contained failed round trips.")
