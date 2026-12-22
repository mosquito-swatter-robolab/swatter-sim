"""Audit the crossed fruit-odor inputs using traces and an independent scalar formula."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import median

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"reports/fruit-steering-18"
OLD=ROOT/"reports/landed-fruit-feeding-17/flight/antenna_0"
BASE=ROOT/"reports/public-bedroom-pair-01/fruit"
MIRROR=(-4.301468691314175,16.298335621430617,.1)


def read(path):
    with path.open() as f: return list(csv.DictReader(f))


def trajectory(folder):
    rows=read(folder/"trajectory.csv")[:40000]
    assert len(rows)==40000
    fields=(("sim_time_s","x_cm","y_cm","z_cm","heading_rad","distance_to_target_3d_cm")
            if "sim_time_s" in rows[0] else ("t","x","y","z","yaw","distance_cm"))
    return [tuple(float(r[k]) for k in fields)+(r["mode"],) for r in rows]


def score(rows,target):
    start=next((i for i,r in enumerate(rows) if r[-1]=="VUELA"),None)
    assert max(abs(r[5]-math.dist(r[1:4],target)) for r in rows)<1e-9
    if start is None:return dict(flight=False,entry_s=None,min_cm=None,final_cm=rows[-1][5])
    flight=rows[start:]
    first=next((r for r in flight if r[5]<=2),None)
    nearest=min(flight,key=lambda r:r[5])
    return dict(flight=True,start_s=flight[0][0],entry_s=first[0] if first else None,
                entry_mode=first[-1] if first else None,min_cm=nearest[5],nearest_s=nearest[0],final_cm=rows[-1][5])


def audit(arm,seed,layout):
    folder=OUT/f"{arm}_{seed}_{layout}"
    target=MIRROR if layout=="mirror" else (24.,-5.,.1)
    raw=read(folder/"orn.csv")
    max_error=0.
    mean_changes=[]
    contrast_changes=[]
    first=None
    for r in raw:
        x,y,yaw,lam,hz=map(float,(r[k] for k in ("x","y","yaw","lambda_cm","scale_hz")))
        dx,dy=target[0]-x,target[1]-y
        az=math.atan2(dy,dx)-yaw
        ma=hz*math.exp(-math.hypot(dx,dy)/lam)
        ca=.6*math.sin(az)
        pl,pr=(hz*math.exp(-math.hypot(dx+sign*.03*math.sin(yaw),dy-sign*.03*math.cos(yaw))/lam) for sign in (1,-1))
        mp,cp=(pl+pr)/2,(pl-pr)/(pl+pr)
        m=ma if arm[0]=="A" else mp
        c=ca if arm[1]=="A" else cp
        expected=[m*(1+c),m*(1-c),ma,ca,mp,cp]
        observed=[float(r[k]) for k in ("sent_L","sent_R","a_mean","a_contrast","p_mean","p_contrast")]
        max_error=max(max_error,*[abs(a-b) for a,b in zip(expected,observed)])
        mean_changes.append(abs(mp-ma));contrast_changes.append(abs(cp-ca))
        if first is None:
            first=dict(time_s=float(r["t"]),bearing_deg=math.degrees(math.atan2(math.sin(az),math.cos(az))),
                       distance_xy_cm=math.hypot(dx,dy),a_mean=ma,p_mean=mp,a_contrast=ca,p_contrast=cp,
                       sent_L=observed[0],sent_R=observed[1])
    assert max_error<1e-9
    return dict(arm=arm,seed=seed,layout=layout,target_cm=target,raw=folder.relative_to(ROOT).as_posix(),
                **score(trajectory(folder),target),samples=len(raw),first=first,max_component_or_rate_error=max_error,
                median_abs_mean_difference_hz=median(mean_changes) if raw else None,
                median_abs_contrast_difference=median(contrast_changes) if raw else None)


def validate_pair(arm,seed,layout):
    a=audit(arm,seed,layout)
    ref=BASE if seed==0 and layout=="original" else OUT/f"PP_{seed}_{layout}"
    baseline=trajectory(ref)
    candidate=trajectory(ROOT/a["raw"])
    before=a["first"]["time_s"] if a["first"] else 8
    prefix=[(x,y) for x,y in zip(baseline,candidate) if x[0]<before]
    assert all(x==y for x,y in prefix), "pre-intervention trajectories diverged"
    a.update(prefix_rows=len(prefix),prefix_equal=True,reference=ref.relative_to(ROOT).as_posix())
    (OUT/f"{arm}_{seed}_{layout}"/"audit.json").write_text(json.dumps(a,indent=2))
    print(a)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("mode")
    parser.add_argument("seed",type=int)
    parser.add_argument("layout")
    args=parser.parse_args()
    validate_pair(args.mode,args.seed,args.layout)
