"""Combine complete verified strata; maintain links to reused source trajectories."""
import csv
import json
import math
from verify_fruit_steering_18 import ROOT, OUT, BASE, OLD, trajectory, score, read, validate_pair

rows=[]
def add(arm,seed,layout,folder,metrics,valid):
    rows.append(dict(arm=arm,seed=seed,layout=layout,valid=valid,flight=metrics["flight"],
                     entry_s=metrics["entry_s"],min_cm=metrics["min_cm"],final_cm=metrics["final_cm"],
                     raw=folder.relative_to(ROOT).as_posix()))
for arm,folder in (("AA",BASE),("PP",OLD)):
    add(arm,0,"original",folder,score(trajectory(folder),(24.,-5.,.1)),True)
for seed,layout,arms in ((0,"original",("AP","PA")),(0,"mirror",("PA","PP")),(1,"original",("PA","PP")),(1,"mirror",("PA","PP"))):
    for arm in arms:
        validate_pair(arm,seed,layout)
        folder=OUT/f"{arm}_{seed}_{layout}"
        metrics=json.loads((folder/"audit.json").read_text())
        valid=bool(metrics["flight"] and metrics["samples"] and metrics["prefix_equal"])
        add(arm,seed,layout,folder,metrics,valid)
with (OUT/"results.csv").open("w",newline="") as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
matched=[]
for ref,arm in ((BASE,"PA"),(OLD,"AP")):
    baseline=trajectory(ref)
    candidate=trajectory(OUT/f"{arm}_0_original")
    assert len(baseline)==len(candidate)==40000
    count=sum(x==y for x,y in zip(baseline,candidate))
    max_cm=max(math.dist(x[1:4],y[1:4]) for x,y in zip(baseline,candidate))
    print(arm,"full-case matching rows",count,"max positional difference cm",max_cm)

    matched.append(dict(new_arm=arm,reference=ref.relative_to(ROOT).as_posix(),samples=len(baseline),
                        identical_tuples=count,max_position_difference_cm=max_cm))
(OUT/"trajectory_comparison.json").write_text(json.dumps(matched,indent=2))
