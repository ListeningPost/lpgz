#!/usr/bin/env python3
import csv
from pathlib import Path
import sys
P=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent/"results"
def load(n):
 with open(P/n,newline="") as f:return list(csv.DictReader(f))
A=load("aggregate.csv")
d={(r["corpus"],r["config"]):r for r in A}
groups=["upstream","silesia","binary","logs","all"]
configs=list(dict.fromkeys(r["config"] for r in A))
print("| Configuration | "+" | ".join(groups)+" |")
print("|---|"+"---:|"*len(groups))
for c in configs:
 vals=[]
 for g in groups:
  r=d.get((g,c))
  vals.append(f'{float(r["ratio_pct"]):.2f}% · {float(r["compress_MBps"]):.1f} · {float(r["decompress_MBps"]):.1f}' if r else "—")
 print("| "+c+" | "+" | ".join(vals)+" |")
