"""Score walking radius interventions at matched ground events and verify the public replay."""
import csv
import json
import math
import os
from pathlib import Path

import numpy as np
from verify_mouth_25 import bounds, read

ROOT=Path(__file__).resolve().parents[1]
OUT=Path(os.environ.get("FRUIT26_OUT",ROOT/"reports/fruit-steering-26")).resolve()
DT=.0002


def raw(seed,radius):
    if seed==5 and radius==.6:
        return ROOT/"reports/fruit-steering-25/PG_5_original_existing_L12_natural"
    return OUT/f"{'AA' if seed==0 else 'PG'}_{seed}_original_existing_L12_natural_stop{radius:.2f}"


def same_public(folder,rows):
    base=ROOT/"reports/public-bedroom-pair-01/fruit"
    public=read(base/"trajectory.csv")
    assert len(public)==len(rows)
    fields=dict(t="sim_time_s",x="x_cm",y="y_cm",z="z_cm",yaw="heading_rad",distance_cm="distance_to_target_3d_cm")
    for r,s in zip(rows,public):
        assert r["mode"]==s["mode"] and all(float(r[k])==float(s[v]) for k,v in fields.items())
    orns={float(r["sim_time_s"]):r for r in read(base/"odor_adapter.csv") if r["mode"]=="VUELA"}
    current=read(folder/"orn.csv")
    assert len(current)==len(orns) and all(all(float(r["sent_"+side])==float(orns[float(r["t"])]["supplied_orn_"+side+"_hz"]) for side in ("L","R")) for r in current)
    return dict(ticks=len(rows),flight_orn_ms=len(current))


def bearing(v,yaw):
    return math.degrees(math.remainder(math.atan2(v[1],v[0])-yaw,2*math.pi))


def score(seed,radius,folder=None):
    baseline = folder is None
    folder=raw(seed,radius) if baseline else folder
    rows=read(folder/"trajectory.csv")
    target=np.array([24.,-5.] if seed==0 else [20.,-3.])
    assert (folder/"videos/final/vida_de_mosca_log.txt").is_file()
    pub=same_public(folder,rows) if baseline and seed==0 and radius==.6 else None
    meta=json.loads((folder/"geometry.json").read_text())
    geom=np.load(folder/"subtick_geometry.npz")["values"]
    coverage=json.loads((folder/"distal_coverage.json").read_text())
    assert len(geom)==len(rows)*4==coverage["subticks"]
    assert np.isfinite(geom).all()
    low,high=bounds(geom,meta)
    violation=max(0.,float(np.max(low-geom[:,6])),float(np.max(geom[:,6]-high)))
    assert violation < 1e-5
    contact=read(folder/"distal_contacts.csv")
    hit={int(r["subtick"]) for r in contact if float(r["dist_cm"])<=0 and int(r["efc_address"])>=0 and float(r["normal_force_native"])>1e-9}
    def first(test,begin=0):
        return next((i for i in range(begin,len(rows)) if test(rows[i])),None)
    flight=first(lambda r:r["mode"]=="VUELA")
    land=first(lambda r:r["mode"]=="ATERRIZA" and r["food_index"]=="1")
    ground=first(lambda r:r["mode"]=="BUSCA",land) if land is not None else None
    entry=next((i for i in range(flight,land if land is not None else len(rows)) if rows[i]["mode"]=="VUELA" and rows[i]["food_index"]=="1" and float(rows[i]["distance_cm"])<=2),None) if flight is not None else None
    taste=first(lambda r:r["taste_zone_pre"]=="1" and r["food_index"]=="1",ground) if ground is not None else None
    feed=first(lambda r:r["mode"]=="COME" and r["food_index"]=="1",ground) if ground is not None else None
    rest=first(lambda r:r["mode"]=="DESCANSA" and float(r["hunger"])==0 and int(r["meals"])>=1,feed) if feed is not None else None
    def event(i,subtick=None):
        if i is None:return None
        k=4*i if subtick is None else subtick
        pose=rows[i-1]
        yaw=float(pose["yaw"])
        body=np.array([float(pose[z]) for z in "xyz"])
        sample=geom[k]
        tid=meta["tip_ids"].index(int(sample[7]))
        center=sample[3*tid:3*tid+3]
        ends=sample[9:15].reshape(2,3)
        order=np.argsort(np.linalg.norm(ends-center,axis=1))
        tip,surface=ends[order]
        return dict(t_s=k*.00005,body_pre_cm=body.tolist(),yaw_deg=math.degrees(yaw),
                    body_target_xy_cm=float(np.linalg.norm(target-body[:2])),center_bearing_deg=bearing(target-body[:2],yaw),
                    tip_center_cm=center.tolist(),tip_surface_cm=tip.tolist(),fruit_surface_cm=surface.tolist(),
                    tip_id=int(sample[7]),fruit_id=int(sample[8]),tip_surface_bearing_deg=bearing(surface-tip,yaw),gap_mm=sample[6]*10)
    mask=np.array([r["food_index"]=="1" and r["mode"] in ("BUSCA","COME","ATERRIZA") and land is not None and i>=land for i,r in enumerate(rows)])
    subset=np.flatnonzero(np.repeat(mask,4))
    nearest=int(subset[np.argmin(geom[subset,6])]) if len(subset) else None
    def section(mask):
        idx=np.flatnonzero(np.repeat(mask,4))
        return dict(subticks=len(idx),gap_mm=float(geom[idx,6].min()*10) if len(idx) else None,
                    lower_mm=float(low[idx].min()*10) if len(idx) else None,positive_subticks=sum(bool(mask[k//4]) for k in hit))
    events=dict(land=event(land),ground=event(ground),taste=event(taste),feed=event(feed),rest=event(rest),
                nearest_ground=event(nearest//4,nearest) if nearest is not None else None)
    ground_gap=section(mask)
    taste_gap=section(np.array([r["food_index"]=="1" and r["taste_zone_pre"]=="1" for r in rows]))
    feed_gap=section(np.array([r["food_index"]=="1" and r["mode"]=="COME" for r in rows]))
    commands=read(folder/"ground_commands.csv") if (folder/"ground_commands.csv").is_file() else []
    changed=[r for r in commands if r["in_taste"]=="1" and r["walk"]=="1"]
    assert all(r["in_taste"]=="1" and .35<=float(r["xy_cm"])<.6 and float(r["leg_hz"])>1.5 and float(r["speed"])==2 for r in changed)
    if radius==.6:assert not changed
    trajectory_xy=np.array([[float(r["x"]),float(r["y"])] for r in rows])
    end=feed if feed is not None else len(rows)-1
    travel=float(np.linalg.norm(np.diff(trajectory_xy[ground-1:end],axis=0),axis=1).sum()) if ground is not None else None
    return dict(seed=seed,stop_cm=radius,raw=os.path.relpath(folder,ROOT).replace(os.sep,"/"),ticks=len(rows),public_match=pub,
                flight_entry_s=None if entry is None else entry*DT,events=events,ground=ground_gap,taste=taste_gap,feed=feed_gap,
                all_positive_subticks=len(hit),ground_xy_path_until_feed_cm=travel,
                added_walk_updates=len(changed),first_added_walk_s=float(changed[0]["t"]) if changed else None,
                complete=all(x is not None for x in (entry,land,ground,taste,feed,rest)),
                max_geom_bound_violation_cm=violation)


if __name__=="__main__":
    results=[score(s,r) for s in (0,5) for r in (.6,.35)]
    for b,t in zip(results[::2],results[1::2]):
        prefix=round(t["first_added_walk_s"]/DT) if t["first_added_walk_s"] is not None else min(b["ticks"],t["ticks"])
        with (ROOT/b["raw"]/"trajectory.csv").open("rb") as a,(ROOT/t["raw"]/"trajectory.csv").open("rb") as c:
            assert all(next(a)==next(c) for _ in range(prefix+1))
        t["equal_prefix_ticks"]=prefix
        assert (ROOT/b["raw"]/"fruit_geometry.json").read_bytes()==(ROOT/t["raw"]/"fruit_geometry.json").read_bytes()
        t["contact_and_task_success"]=not b["ground"]["positive_subticks"] and t["ground"]["positive_subticks"]>0 and t["complete"]
    (OUT/"analysis.json").write_text(json.dumps(results,indent=2))
    for d in results:print(d["seed"],d["stop_cm"],d["ground"],d["feed"],d["added_walk_updates"],d["complete"])
