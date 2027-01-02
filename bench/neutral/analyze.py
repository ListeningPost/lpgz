#!/usr/bin/env python3
import csv, statistics, json
from collections import defaultdict, OrderedDict
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

import argparse
ap=argparse.ArgumentParser(description="Generate tables and the Pareto chart from benchmark CSVs.")
ap.add_argument("directory",nargs="?",type=Path,default=Path(__file__).resolve().parent/"results",
                help="results directory (default: published results/)")
P=ap.parse_args().directory
P.mkdir(parents=True,exist_ok=True)
def load(name):
    with open(P/name,newline="") as f:
        return list(csv.DictReader(f))
def save(name, rows):
    if not rows: return
    with open(P/name,"w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)

raw=load("raw.csv")
corpus=load("corpus.csv")
configs=list(dict.fromkeys(r["config"] for r in raw))
# Stable, human-readable configuration order.
order=[f"lpgz -{l}" for l in (1,3,6,19)] + [f"lpgz -{l} -T1" for l in (1,3,6,19)]
order += [f"zstd -{l} -T{t}" for t in (1,0) for l in (1,3,9,19)]
order += ["xz -6","xz -9","zstd --ultra -22 -T1","zstd --ultra -22 -T0"]

groups=defaultdict(list)
for r in raw:
    groups[(r["corpus"],r["file"],r["config"])].append(r)
per={}
memory={}
if (P/"memory.csv").exists():
    memory={(r["corpus"],r["file"],r["config"]):r for r in load("memory.csv")}
for (g,f,c),rs in groups.items():
    ok=[r for r in rs if r["status"]=="OK" and r["verified"]=="PASS"]
    if len(ok)!=len(rs): continue
    n=int(rs[0]["original_bytes"])
    sizes={int(r["compressed_bytes"]) for r in rs}
    cs=statistics.median(int(r["compressed_bytes"]) for r in rs)
    ct=statistics.median(float(r["compress_s"]) for r in rs)
    dt=statistics.median(float(r["decompress_s"]) for r in rs)
    cpu=statistics.median(float(r["compress_cpu_s"]) for r in rs)
    m=memory.get((g,f,c),{})
    per[(g,f,c)]=dict(corpus=g,file=f,config=c,runs=len(rs),original_bytes=n,compressed_bytes=int(cs),
        ratio_pct=round(100*cs/n,4),compress_s=ct,decompress_s=dt,
        compress_MBps=round(n/1e6/ct,3),decompress_MBps=round(n/1e6/dt,3),
        compress_cpu_s=cpu,distinct_compressed_sizes=len(sizes),
        compress_maxrss_kb=m.get("compress_maxrss_kb",""),decompress_maxrss_kb=m.get("decompress_maxrss_kb",""))
save("per_file.csv",list(per.values()))

def aggregate(label,selected,c):
    rs=[]
    for f in selected:
        x=per.get((f["corpus"],f["file"],c))
        if x is None: return None
        rs.append(x)
    if not rs: return None
    n=sum(x["original_bytes"] for x in rs)
    z=sum(x["compressed_bytes"] for x in rs)
    ct=sum(x["compress_s"] for x in rs)
    dt=sum(x["decompress_s"] for x in rs)
    cpu=sum(x["compress_cpu_s"] for x in rs)
    cm=[int(x["compress_maxrss_kb"]) for x in rs if str(x["compress_maxrss_kb"])]
    dm=[int(x["decompress_maxrss_kb"]) for x in rs if str(x["decompress_maxrss_kb"])]
    return dict(corpus=label,config=c,files=len(rs),original_bytes=n,compressed_bytes=z,
        ratio_pct=round(100*z/n,4),compress_s=round(ct,6),decompress_s=round(dt,6),
        compress_MBps=round(n/1e6/ct,3),decompress_MBps=round(n/1e6/dt,3),
        compress_cpu_parallelism=round(cpu/ct,3),
        compress_maxrss_kb=max(cm) if cm else "",decompress_maxrss_kb=max(dm) if dm else "")

agg={}
corpnames=list(dict.fromkeys(f["corpus"] for f in corpus))
sets={g:[f for f in corpus if f["corpus"]==g] for g in corpnames}
sets["all"]=corpus
ultra={(r["corpus"],r["file"]) for r in raw if "--ultra" in r["config"]}
subset=[f for f in corpus if (f["corpus"],f["file"]) in ultra]
sets["ultra-subset"]=subset

rows=[]
for g,sel in sets.items():
    for c in order:
        a=aggregate(g,sel,c)
        if a:
            agg[(g,c)]=a
            rows.append(a)
save("aggregate.csv",rows)

comp=[]
for g in list(corpnames)+["all","ultra-subset"]:
    for l in order:
        if not l.startswith("lpgz") or (g,l) not in agg: continue
        a=agg[(g,l)]
        for z in order:
            if not z.startswith("zstd") or (g,z) not in agg: continue
            b=agg[(g,z)]
            wins=ties=total=0
            winfiles=[]
            for f in sets[g]:
                x=per.get((f["corpus"],f["file"],l)); y=per.get((f["corpus"],f["file"],z))
                if x and y:
                    total+=1
                    if x["compressed_bytes"]<y["compressed_bytes"]:
                        wins+=1; winfiles.append(f["corpus"]+"/"+f["file"])
                    elif x["compressed_bytes"]==y["compressed_bytes"]:
                        ties+=1
            comp.append(dict(corpus=g,lpgz=l,zstd=z,
                lpgz_ratio_pct=a["ratio_pct"],zstd_ratio_pct=b["ratio_pct"],
                lpgz_beats_zstd=a["compressed_bytes"]<b["compressed_bytes"],
                lpgz_size_change_pct=round(100*(a["compressed_bytes"]/b["compressed_bytes"]-1),3),
                compress_time_ratio=round(a["compress_s"]/b["compress_s"],3),
                decompress_time_ratio=round(a["decompress_s"]/b["decompress_s"],3),
                files_won=wins,files_tied=ties,files=total,winning_files=";".join(winfiles)))
save("comparisons.csv",comp)

def pareto(points):
    front=[]
    for a in points:
        dominated=any(
            b["compressed_bytes"]<=a["compressed_bytes"] and b["compress_s"]<=a["compress_s"] and
            (b["compressed_bytes"]<a["compressed_bytes"] or b["compress_s"]<a["compress_s"])
            for b in points)
        if not dominated: front.append(a)
    return sorted(front,key=lambda x:x["compress_MBps"])

colors={"lpgz":"#d1492e","zstd -":"#1769aa","zstd -T0":"#1769aa","xz":"#238443"}
def color(c):
    return "#d1492e" if c.startswith("lpgz") else "#238443" if c.startswith("xz") else "#1769aa"
def short(c):
    return c.replace("zstd --ultra ","zstd ultra ").replace(" -T1","/1").replace(" -T0","/all")

panels=["all","upstream","silesia","binary","logs","ultra-subset"]
titles={"all":"All files combined","upstream":"Upstream CI files (8; Rust substitute)",
        "silesia":"Silesia (full 12 files)","binary":"Linux kernel tar prefix + ELF binaries",
        "logs":"Synthetic JSON service log","ultra-subset":"Ultra subset, including zstd -22"}
fig,axes=plt.subplots(2,3,figsize=(20,12))
pareto_rows=[]
for ax,g in zip(axes.flat,panels):
    pts=[agg[(g,c)] for c in order if (g,c) in agg]
    # Hide duplicate lpgz -1 on chart only when it is redundant with -3.
    # All configurations remain in the CSVs and still participate in Pareto calculation.
    front=pareto(pts)
    frontnames={x["config"] for x in front}
    for a in front: pareto_rows.append(dict(corpus=g,config=a["config"],ratio_pct=a["ratio_pct"],compress_MBps=a["compress_MBps"]))
    if front:
        ax.plot([x["compress_MBps"] for x in front],[x["ratio_pct"] for x in front],
                color="#333333",lw=1.2,ls="--",alpha=.65,zorder=1)
    ax.set_xscale("log")
    for a in pts:
        c=a["config"]
        if c in ("lpgz -1","lpgz -1 -T1"): continue
        single="-T1" in c
        marker="D" if c.startswith("lpgz") else "^" if c.startswith("xz") else "o"
        on=c in frontnames
        ax.scatter(a["compress_MBps"],a["ratio_pct"],s=65 if on else 43,marker=marker,
                   facecolors="none" if single else color(c),edgecolors=color(c),
                   linewidths=1.5,zorder=3)
    ax.set_title(titles[g],fontsize=13,fontweight="bold")
    ax.set_xlabel("Compression throughput, MB/s (log scale; higher is faster)")
    ax.set_ylabel("Compressed / original size, % (lower is smaller)")
    ax.grid(True,which="major",alpha=.25)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v,pos:f"{v:g}"))
    ax.margins(x=.15,y=.15)

fig.suptitle("lpgz vs. zstd vs. xz — compression ratio and speed",fontsize=19,fontweight="bold",y=.985)
from matplotlib.lines import Line2D
handles=[
 Line2D([],[],marker="D",ls="",color="#d1492e",label="lpgz"),
 Line2D([],[],marker="o",ls="",color="#1769aa",label="zstd"),
 Line2D([],[],marker="^",ls="",color="#238443",label="xz (default multithreading)"),
 Line2D([],[],marker="o",ls="",markerfacecolor="#555",markeredgecolor="#555",label="Default lpgz / multithreaded zstd (-T0)"),
 Line2D([],[],marker="o",ls="",markerfacecolor="none",markeredgecolor="#555",label="Single-thread (-T1), labelled /1"),
 Line2D([],[],ls="--",color="#333",label="Pareto frontier")]
fig.legend(handles=handles,loc="lower center",ncol=6,frameon=False,fontsize=11)
fig.tight_layout(rect=[0,.045,1,.955])

# Greedy label placement in display coordinates.
fig.canvas.draw()
renderer=fig.canvas.get_renderer()
for ax,g in zip(axes.flat,panels):
    pts=[agg[(g,c)] for c in order if (g,c) in agg and c not in ("lpgz -1","lpgz -1 -T1")]
    occupied=[]
    markers=[ax.transData.transform((a["compress_MBps"],a["ratio_pct"])) for a in pts]
    bounds=ax.get_window_extent(renderer)
    for a in pts:
        best=None
        for radius in (1,2,3):
            for dx,dy in [(5,5),(5,-12),(-5,5),(-5,-12),(0,12),(0,-18),(12,0),(-12,0),(10,15),(-10,15),(10,-22),(-10,-22)]:
                ha="left" if dx>0 else "right" if dx<0 else "center"
                t=ax.annotate(short(a["config"]),(a["compress_MBps"],a["ratio_pct"]),
                    xytext=(dx*radius,dy*radius),textcoords="offset points",fontsize=7.7,color=color(a["config"]),ha=ha,va="center")
                bb=t.get_window_extent(renderer).expanded(1.03,1.12)
                score=0
                for o in occupied:
                    iw=max(0,min(bb.x1,o.x1)-max(bb.x0,o.x0))
                    ih=max(0,min(bb.y1,o.y1)-max(bb.y0,o.y0))
                    score+=iw*ih*10
                for mx,my in markers:
                    if bb.x0-3<mx<bb.x1+3 and bb.y0-3<my<bb.y1+3: score+=100
                if bb.x0<bounds.x0 or bb.x1>bounds.x1 or bb.y0<bounds.y0 or bb.y1>bounds.y1: score+=10000
                score+=radius*8
                t.remove()
                if best is None or score<best[0]:
                    best=(score,dx*radius,dy*radius,ha,bb)
            if best[0]<100: break
        _,dx,dy,ha,bb=best
        arrow=dict(arrowstyle="-",color=color(a["config"]),lw=.45,alpha=.55) if abs(dx)>15 or abs(dy)>25 else None
        ax.annotate(short(a["config"]),(a["compress_MBps"],a["ratio_pct"]),xytext=(dx,dy),
                    textcoords="offset points",fontsize=7.7,color=color(a["config"]),ha=ha,va="center",arrowprops=arrow,zorder=4)
        occupied.append(bb)
fig.savefig(P/"ratio-vs-speed.png",dpi=150)
save("pareto.csv",pareto_rows)

md=[]
for g in ["all"]+corpnames+["ultra-subset"]:
    sel=sets[g]
    md += [f"### {g} — {len(sel)} files, {sum(int(f['bytes']) for f in sel):,} bytes","",
           "| Configuration | Ratio % | Compression MB/s | Decompression MB/s | Peak compression RSS MiB |",
           "|---|---:|---:|---:|---:|"]
    for c in order:
        a=agg.get((g,c))
        if a:
            mem=f'{a["compress_maxrss_kb"]/1024:.1f}' if a["compress_maxrss_kb"]!="" else "—"
            md.append(f'| {c} | {a["ratio_pct"]:.2f} | {a["compress_MBps"]:.1f} | {a["decompress_MBps"]:.1f} | {mem} |')
    md.append("")
(P/"results.md").write_text("\n".join(md))
passed=sum(r["verified"]=="PASS" and r["original_sha256"]==r["decoded_sha256"] for r in raw)
summary=dict(rows=len(raw),passed=passed,failed=len(raw)-passed,
             memory_rows=len(memory),memory_failed=sum(r.get("verified")!="PASS" for r in memory.values()),
             changed_sizes=sum(x["distinct_compressed_sizes"]>1 for x in per.values()))
(P/"verification.json").write_text(json.dumps(summary,indent=2)+"\n")
print(json.dumps(summary))
