"""Audit the 8 s prefixes, actual heading signs and flight/ground entries."""
import argparse
import csv
import itertools
import json
import math
from pathlib import Path
from verify_fruit_steering_18 import MIRROR,read

ROOT=Path(__file__).resolve().parents[1]
OLD=ROOT/"reports/fruit-steering-18"
OUT=ROOT/"reports/fruit-steering-19"
DT=.0002
def first(rows,test):
    return next((float(r["t"]) for r in rows if test(r)),None)

def snapshot(rows,target):
    near=min(rows,key=lambda r:float(r["distance_cm"]))
    hit=next((row for row in rows if float(row["distance_cm"])<=2),None)
    return dict(entry_mode=hit["mode"] if hit else None,closest_cm=float(near["distance_cm"]),time_s=float(near["t"]),mode=near["mode"],
                end_cm=float(rows[-1]["distance_cm"]),end_mode=rows[-1]["mode"],
                entry_s=first(rows,lambda r:float(r["distance_cm"])<=2),
                flight_entry_s=first(rows,lambda r:r["mode"]=="VUELA" and float(r["distance_cm"])<=2))

def audit(path,baseline=None):
    rr=read(path/"trajectory.csv");oo=read(path/"orn.csv")
    r=oo[0]; seed=int(path.name.split("_")[1]);layout=path.name.split("_")[2]
    target=(float(r["target_x"]),float(r["target_y"]),.1)
    assert len(rr)>=40000 and max(abs(float(row["distance_cm"])-math.dist(tuple(float(row[k]) for k in "xyz"),target)) for row in rr)<1e-9
    t=float(r["t"]);i=round(t/DT)
    yaw=float(r["yaw"]);x,y=map(float,(r["x"],r["y"]))
    az=math.remainder(math.atan2(target[1]-y,target[0]-x)-yaw,2*math.pi)
    # Positions in ORN rows are pre-step. Previous post-step pose is simultaneous.
    before=rr[i-1]
    incoming_yaw_rate=math.remainder(float(before["yaw"])-float(rr[i-2]["yaw"]),2*math.pi)/DT
    assert max(abs(float(before[k])-float(r[k])) for k in ("x","y","yaw"))<1e-12
    windows=[]
    for n in (500,1250,2500):
        w=rr[i:i+n]
        assert len(w)==n and all(row["mode"]=="VUELA" and row["yaw_cmd"]!="" for row in w)
        windows.append(dict(duration_ms=n*.2,command_integral_deg=math.degrees(sum(float(row["yaw_cmd"])*DT for row in w)),
                            yaw_change_deg=math.degrees(math.remainder(float(w[-1]["yaw"])-yaw,2*math.pi))))
    tr=[dict(mode=k,time_s=float(next(group)["t"])) for k,group in itertools.groupby(rr,key=lambda y:y["mode"])]
    flight=next(j for j,row in enumerate(rr) if row["mode"]=="VUELA")
    scores=snapshot(rr[flight:],target)
    near_inside=first(rr[flight:],lambda row:row["mode"]=="VUELA" and math.hypot(float(row["x"])-target[0],float(row["y"])-target[1])<3)
    data=dict(source=str(path.relative_to(ROOT)),seed=seed,layout=layout,target_cm=target,count=len(rr),
              start_pose_cm=[x,y,float(before["z"])],start_yaw_rad=yaw,incoming_yaw_rate_rad_s=incoming_yaw_rate,prior_10ms_mean_yaw_rate_rad_s=math.remainder(yaw-float(rr[i-51]["yaw"]),2*math.pi)/.010,start_s=t,
              actual_bearing_deg=math.degrees(az),start_distance_xy_cm=math.hypot(target[0]-x,target[1]-y),
              sent_L_hz=float(r["sent_L"]),sent_R_hz=float(r["sent_R"]),first_cmd_rad_s=float(rr[i]["yaw_cmd"]),
              heading_windows=windows,transitions=tr,first_flight_xy_3cm_s=near_inside,**scores)
    if baseline:
        assert len(rr)==60000 or (path/"videos/final/vida_de_mosca_log.txt").is_file()
        old=read(baseline/"trajectory.csv");old_orn=read(baseline/"orn.csv")
        assert len(old)==40000 and rr[:40000]==old
        assert [s for s in oo if float(s["t"])<8]==old_orn
        data.update(same_first_40000_rows=True,same_original_orn_samples=len(old_orn),first8=snapshot(rr[flight:40000],target))
    return data

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--extensions",action="store_true")
    args=parser.parse_args()
    data=[audit(OLD/f"PA_{s}_{layout}") for s in (0,1) for layout in ("original","mirror")]
    (OUT/"direction.json").write_text(json.dumps(data,indent=2))
    if args.extensions:
        data=[audit(OUT/f"PA_{s}_mirror",OLD/f"PA_{s}_mirror") for s in (0,1)]
        (OUT/"extension.json").write_text(json.dumps(data,indent=2))
    for v in data: print(v["seed"],v["layout"],v["actual_bearing_deg"],v["heading_windows"][-1],v["entry_s"],v["flight_entry_s"],v["closest_cm"],v["transitions"][-2:])
