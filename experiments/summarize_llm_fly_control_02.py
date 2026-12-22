"""Result table for llm_fly_control_02 (reads reports/llm-fly-control-02/*_main)."""
import csv, json, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/"reports/llm-fly-control-02"
ORDER=["llm_bd","llm_odor","brain","prop_bearing","prop_odor","zero","random"]
rows=[]
for d in sorted(BASE.glob("*_main")):
    mode,seed,layout,_=d.name.split("_",3) if d.name.count("_")==3 else (None,)*4
    parts=d.name.rsplit("_",3); mode,seed,layout=parts[0],int(parts[1]),parts[2]
    tr=list(csv.DictReader((d/"trajectory.csv").open()))
    if not tr: continue
    t=[float(r["t"]) for r in tr]; dist=[float(r["distance_cm"]) for r in tr]; m=[r["mode"] for r in tr]
    vs=next((i for i,x in enumerate(m) if x=="VUELA"),None)
    # flight start = last transition into VUELA preceding landing, as in verify_fruit_steering_18 (first VUELA after the ESCAPA phase)
    if vs is None: rec=dict(entry_s=None,min_cm=None,final_cm=dist[-1],landed=False,start_s=None)
    else:
        win=dist[vs:]; ent=next((t[vs+i] for i,x in enumerate(win) if x<2.0),None)
        rec=dict(entry_s=ent,min_cm=min(win),final_cm=dist[-1],landed=any(x=="ATERRIZA" for x in m),start_s=t[vs])
    calls=0; fail=0
    cf=d/"llm_calls.csv"
    if cf.exists():
        cr=list(csv.DictReader(cf.open(encoding="utf-8")))
        calls=len(cr); fail=sum(1 for r in cr if r["status"] not in("ok","ctl"))
    complete=t[-1]>=7.99
    valid=complete and (mode not in("llm_bd","llm_odor") or (calls>0 and fail/calls<=0.2))
    rows.append(dict(mode=mode,seed=seed,layout=layout,complete=complete,valid=valid,calls=calls,fail=fail,**rec))
json.dump(rows,(BASE/"results.json").open("w"),indent=1)
with (BASE/"results.csv").open("w",newline="") as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
def fmt(r): return ("진입 %.2fs"%r["entry_s"] if r["entry_s"] is not None else "미진입")+f" min{r['min_cm']:.2f}"+(" 착륙" if r["landed"] else "")+(f" 실패{r['fail']}/{r['calls']}" if r["calls"] else "")+("" if r["valid"] else " [무효]")
print("| 조건 | "+" | ".join(f"s{s} {l[:4]}" for s in range(5) for l in ("original","mirror"))+" |")
print("|---|"+"---|"*10)
idx={(r["mode"],r["seed"],r["layout"]):r for r in rows}
for mo in ORDER:
    print(f"| {mo} | "+" | ".join(fmt(idx[(mo,s,l)]) if (mo,s,l) in idx else "-" for s in range(5) for l in ("original","mirror"))+" |")
print()
for mo in ORDER:
    rs=[r for r in rows if r["mode"]==mo]
    if not rs: continue
    v=[r for r in rs if r["valid"]]
    print(f"{mo}: runs {len(rs)} valid {len(v)} entered {sum(1 for r in v if r['entry_s'] is not None)} landed {sum(1 for r in v if r['landed'])} median_min_cm {sorted(r['min_cm'] for r in v)[len(v)//2] if v else None}")
