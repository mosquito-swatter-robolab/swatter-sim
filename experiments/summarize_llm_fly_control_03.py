"""Aggregate llm-fly-control-03 (12 s window, seeds 0-9) and judge it with PREREG-03.md. Counts only *_main dirs whose trajectory is complete (reached 11.99 s, or ended by itself after the sated-fly DESCANSA phase). Writes results_03.csv/json and results_table_03.md."""
import csv, json, statistics, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
B3=ROOT/"reports/llm-fly-control-03"; B2=ROOT/"reports/llm-fly-control-02"
NAMES={"llm_bd":"LLM 방위·거리","llm_odor":"LLM 냄새","brain":"BRAIN(스톡)","prop_bearing":"비례(방위)","prop_odor":"비례(냄새)","zero":"0 명령","random":"랜덤"}
def complete(rows):
    t_end=float(rows[-1][0])
    if t_end>=11.99: return True
    if rows[-1][5]=="DESCANSA":
        t0=next(float(r[0]) for r in rows if r[5]=="DESCANSA")
        return 1.6<=t_end-t0<=1.8
    return False
def load(base,window):
    out={}
    for d in sorted(base.glob("*_main")):
        mode,seed,layout,_=d.name.rsplit("_",3)
        rows=[l.split(",") for l in (d/"trajectory.csv").read_text().splitlines()[1:]]
        if not rows: continue
        if not (complete(rows) or float(rows[-1][0])>=window-0.01): continue
        t=[float(r[0]) for r in rows]; dist=[float(r[6]) for r in rows]; m=[r[5] for r in rows]
        vs=next((i for i,x in enumerate(m) if x=="VUELA"),None)
        win=[i for i in range(vs,len(t)) if t[i]<=window] if vs is not None else []
        entry=next((t[i] for i in win if dist[i]<2.0),None)
        calls=fail=0
        cf=d/"llm_calls.csv"
        if cf.exists():
            cr=list(csv.DictReader(cf.open(encoding="utf-8"))); calls=len(cr); fail=sum(1 for r in cr if r["status"] not in("ok","ctl"))
        valid=mode not in("llm_bd","llm_odor") or (calls>0 and fail/calls<=0.2)
        out[(mode,int(seed),layout)]=dict(mode=mode,seed=int(seed),layout=layout,entered=entry is not None,entry_s=entry,min_cm=min(dist[i] for i in win) if win else None,landed="ATERRIZA" in m,calls=calls,fail=fail,valid=valid,t_end=t[-1],flight_start=t[vs] if vs is not None else None)
    return out
r3=load(B3,12.0)
rows=list(r3.values())
json.dump(rows,(B3/"results_03.json").open("w"),indent=1)
if rows:
    with (B3/"results_03.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
def med(v): return statistics.median(v) if v else None   # mean of the two middle values for even counts
L=["# llm-fly-control-03 results (12 s window)",""]
L.append(f"complete runs: {len(rows)} of 140; invalid LLM runs (>20% failed calls): {sum(1 for r in rows if not r['valid'])}")
L+=["","| 조건 | 구분 | 완료 | 진입 | 진입률 | 착륙 | 최소거리 중앙값 |","|---|---|---|---|---|---|---|"]
for m,n in NAMES.items():
    for lay in ("all","original","mirror"):
        rs=[r for r in rows if r["mode"]==m and r["valid"] and (lay=="all" or r["layout"]==lay)]
        if not rs: continue
        e=sum(r["entered"] for r in rs); L.append(f"| {n} | {lay} | {len(rs)} | {e} | {e/len(rs):.2f} | {sum(r['landed'] for r in rs)} | {med([r['min_cm'] for r in rs if r['min_cm'] is not None]):.2f} |")
# criteria
L+=["","## PREREG-03 판정",""]
def rate(m): 
    rs=[r for r in rows if r["mode"]==m and r["valid"]]; return (sum(r["entered"] for r in rs)/len(rs),len(rs)) if rs else (None,0)
z=rate("zero")
for m in ("llm_bd","llm_odor","brain","prop_bearing","prop_odor"):
    r,n=rate(m); L.append(f"(a) {NAMES[m]}: 진입률 {r} (n={n}) vs 0명령 {z[0]} (n={z[1]}) -> "+("지지" if r is not None and z[0] is not None and r>z[0] else "미지지/미완"))
for llm,prop in (("llm_bd","prop_bearing"),("llm_odor","prop_odor")):
    keys=[(s,l) for s in range(10) for l in ("original","mirror") if (llm,s,l) in r3 and (prop,s,l) in r3 and r3[(llm,s,l)]["valid"]]
    a=sum(r3[(llm,s,l)]["entered"] for s,l in keys); b=sum(r3[(prop,s,l)]["entered"] for s,l in keys)
    lo=sum(1 for s,l in keys if r3[(llm,s,l)]["entered"] and not r3[(prop,s,l)]["entered"]); po=sum(1 for s,l in keys if r3[(prop,s,l)]["entered"] and not r3[(llm,s,l)]["entered"])
    ok=len(keys)==20 and a-b>=3 and lo>po
    L.append(f"(b) {NAMES[llm]} vs {NAMES[prop]}: 짝 {len(keys)}/20, LLM 진입 {a}, 비례 진입 {b}, LLM만 {lo}, 비례만 {po} -> "+("LLM 이점" if ok else ("이점 없음" if len(keys)==20 else "짝 미완(판정 보류)")))
# comparison with 02 (seeds 0-4, 8 s window)
if B2.exists():
    r2=load(B2,8.0)
    L+=["","## 02(8초 창) 대비, 시드 0~4","","| 조건 | 시드·배치 | 02 | 03 |","|---|---|---|---|"]
    for k,v in sorted(r2.items()):
        if k in r3 and v["entered"]!=r3[k]["entered"]:
            L.append(f"| {NAMES[k[0]]} | s{k[1]} {k[2]} | {'진입 %.2fs'%v['entry_s'] if v['entered'] else '미진입'} | {'진입 %.2fs'%r3[k]['entry_s'] if r3[k]['entered'] else '미진입'} |")
open(B3/"results_table_03.md","w",encoding="utf-8").write("\n".join(L)+"\n")
print("\n".join(L))
