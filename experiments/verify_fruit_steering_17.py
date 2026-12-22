"""Score fixed-window fruit approach and verify the pre-intervention trajectory."""
import argparse
import csv
import json
import math
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"reports/landed-fruit-feeding-17/flight"
TARGET=(24.,-5.,.1)
def read(path):
    with path.open() as f:return list(csv.DictReader(f))

def unpack(row):
    if "sim_time_s" in row:
        fields=("sim_time_s","x_cm","y_cm","z_cm","heading_rad","distance_to_target_3d_cm")
    else:fields=("t","x","y","z","yaw","distance_cm")
    return tuple(float(row[k]) for k in fields)+(row["mode"],)

def score(rows):
    flight=next((i for i,r in enumerate(rows) if r[-1]=="VUELA"),None)
    if flight is None:return dict(flight_start=None,entry=None,min_cm=None)
    eligible=rows[flight:]
    assert max(abs(math.dist(r[1:4],TARGET)-r[5]) for r in eligible)<1e-10
    nearest=min(eligible,key=lambda r:r[5])
    entry=next((r for r in eligible if r[5]<=2),None)
    return dict(flight_start=eligible[0][0],entry=None if entry is None else entry[0],
                entry_mode=None if entry is None else entry[-1],min_cm=nearest[5],nearest_s=nearest[0])

if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("seed",type=int);args=ap.parse_args()
    base=(ROOT/"reports/public-bedroom-pair-01/fruit" if args.seed==0 else OUT/f"angular_{args.seed}")
    test=OUT/f"antenna_{args.seed}"
    a=list(map(unpack,read(base/"trajectory.csv")[:40000]))
    b=list(map(unpack,read(test/"trajectory.csv")))
    assert len(a)==len(b)==40000
    samples=read(test/"orn.csv")
    changes=[r for r in samples if any(float(r["orig_"+s])!=float(r["sent_"+s]) for s in ("L","R"))]
    t0=float(changes[0]["t"]) if changes else None
    prefix=[(x,y) for x,y in zip(a,b) if t0 is None or x[0]<t0]
    first=next((x[0] for x,y in zip(a,b) if x!=y),None)
    equal=all(x==y for x,y in prefix)
    maxerr=0.
    for r in samples:
        x,y,yaw,lam,scale=(float(r[k]) for k in ("x","y","yaw","lambda_cm","scale_hz"))
        for sign,s in ((1,"L"),(-1,"R")):
            dist=math.hypot(x-sign*.03*math.sin(yaw)-24,y+sign*.03*math.cos(yaw)+5)
            maxerr=max(maxerr,abs(float(r["sent_"+s])-scale*math.exp(-dist/lam)))
    result=dict(seed=args.seed,control=score(a),physical=score(b),valid=equal and bool(changes) and maxerr<1e-9,
                prefix_count=len(prefix),prefix_equal=equal,first_changed_orn_s=t0,first_trajectory_difference_s=first,
                changed_orn_samples=len(changes),max_orn_check_error_hz=maxerr,
                control_source=base.relative_to(ROOT).as_posix(),physical_source=test.relative_to(ROOT).as_posix())
    (OUT/f"comparison_{args.seed}.json").write_text(json.dumps(result,indent=2))
    print(result)
