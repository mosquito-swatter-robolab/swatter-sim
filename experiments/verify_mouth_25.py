"""Independent capsule/ellipsoid bounds, same-solve compression and closed-loop outcome."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"reports/fruit-steering-25"


def read(path):
    with path.open() as f:return list(csv.DictReader(f))


def bounds(x,meta):
    geoms={g["id"]:g for g in meta["geoms"].values()}
    lower=np.full(len(x),np.inf)
    upper=lower.copy()
    for ti,tip in enumerate(meta["tip_ids"]):
        t=geoms[tip]
        points=x[:,3*ti:3*ti+3]
        for gid in meta["capsule_ids"]:
            g=geoms[gid]
            assert (g["contype"] & t["conaffinity"]) or (t["contype"] & g["conaffinity"])
            assert g["type"]==3 and t["type"]==4
            axis=np.array(g["world_matrix"])[:,2]
            delta=points-np.array(g["pos_cm"])
            r,half=g["size_cm"][:2]
            proj=np.clip(np.sum(delta*axis,axis=1),-half,half)
            center_gap=np.linalg.norm(delta-proj[:,None]*axis,axis=1)-r
            lower=np.minimum(lower,center_gap-max(t["size_cm"]))
            upper=np.minimum(upper,center_gap-min(t["size_cm"]))
    return lower,upper


def audit(seed,arm):
    stem=f"PG_{seed}_original_existing_L12"
    p=OUT/(stem+"_"+arm)
    base=ROOT/"reports/fruit-steering-24"/stem
    rows=read(p/"trajectory.csv")
    original=read(base/"trajectory.csv")
    odor=read(p/"orn.csv")
    assert (p/"videos/final/vida_de_mosca_log.txt").is_file()
    prefix=round(float(odor[0]["t"])/.0002)
    assert rows[:prefix]==original[:prefix]
    if arm=="natural":
        for name in ("trajectory.csv","fruit_geometry.json","orn.csv","distal_contacts.csv","distal_coverage.json"):
            assert hashlib.sha256((p/name).read_bytes()).digest()==hashlib.sha256((base/name).read_bytes()).digest()
    else:
        assert all(float(r["sent_L"])/1000==float(r["sent_R"])/1000==0 for r in odor)
    meta=json.loads((p/"geometry.json").read_text())
    coverage=json.loads((p/"distal_coverage.json").read_text())
    contact=read(p/"distal_contacts.csv")
    hits={int(r["subtick"]) for r in contact if int(r["efc_address"])>=0 and float(r["dist_cm"])<=0 and float(r["normal_force_native"])>1e-9}
    x=np.load(p/"subtick_geometry.npz")["values"]
    assert len(rows)*4==len(x)==coverage["subticks"] and np.isfinite(x).all()
    lo,hi=bounds(x,meta)
    separation=np.linalg.norm(x[:,9:12]-x[:,12:15],axis=1)
    pair_error=float(np.max(np.abs(separation-np.abs(x[:,6]))))
    masks=dict(all=np.ones(len(rows),dtype=bool))
    masks["target_ground"]=np.array([r["food_index"]=="1" and r["mode"] in ("BUSCA","COME","ATERRIZA") for r in rows])
    masks["target_taste"]=np.array([r["food_index"]=="1" and r["taste_zone_pre"]=="1" for r in rows])
    masks["target_come"]=np.array([r["food_index"]=="1" and r["mode"]=="COME" for r in rows])
    sections={}
    meta["columns"][9:15]=[f"engine_endpoint{k}_{axis}" for k in (0,1) for axis in "xyz"]
    (p/"geometry_columns_corrected.json").write_text(json.dumps(meta["columns"],indent=2))
    for k,mask in masks.items():
        ix=np.flatnonzero(np.repeat(mask,4))
        s={"subticks":len(ix)}
        if len(ix):
            i=int(ix[np.argmin(x[ix,6])])
            tip_index=meta["tip_ids"].index(int(x[i,7]))
            center=x[i,3*tip_index:3*tip_index+3]
            witnesses=x[i,9:15].reshape(2,3)
            order=np.argsort(np.linalg.norm(witnesses-center,axis=1))
            assert np.linalg.norm(witnesses[order[0]]-center)<=.0131+1e-5
            s.update(min_gap_cm=float(x[i,6]),guaranteed_lower_cm=float(lo[ix].min()),
                     subtick=i,t_start_s=i*.00005,state=rows[i//4]["mode"],target_xy_pre_cm=float(rows[i//4]["food_distance_xy_pre_cm"]),
                     tip_id=int(x[i,7]),fruit_id=int(x[i,8]),both_tip_centers_cm=x[i,:6].reshape(2,3).tolist(),
                     nearest_surface_points_tip_then_fruit_cm=witnesses[order].tolist(),
                     joint_min_rad=x[ix,15:].min(axis=0).tolist(),joint_max_rad=x[ix,15:].max(axis=0).tolist(),
                     positive_subticks=sum(bool(mask[j//4]) for j in hits))
        sections[k]=s
    first=lambda pred: next((float(r["t"]) for r in rows if pred(r)),None)
    first_flight=next((i for i,r in enumerate(rows) if r["mode"]=="VUELA"),len(rows))
    end=next((j for j in range(first_flight,len(rows)) if rows[j]["mode"]!="VUELA"),len(rows))
    flight=rows[first_flight:min(end,60000)]
    return dict(seed=seed,arm=arm,raw=p.name,unchanged_prefix_ticks=prefix,active_ms=len(odor),
                flight_entry_s=next((float(r["t"]) for r in flight if float(r["distance_cm"])<=2),None),
                min_flight_cm=min((float(r["distance_cm"]) for r in flight),default=None),
                land_s=first(lambda r:r["mode"]=="ATERRIZA" and r["food_index"]=="1"),
                taste_s=first(lambda r:r["taste_zone_pre"]=="1" and r["food_index"]=="1"),
                feed_s=first(lambda r:r["mode"]=="COME" and r["food_index"]=="1"),
                rest_s=first(lambda r:r["mode"]=="DESCANSA"),subticks=len(x),contact_rows=len(contact),positive_subticks=len(hits),
                max_witness_discrepancy_cm=pair_error,max_violation_of_bounds_cm=max(0.,float(np.max(lo-x[:,6])),float(np.max(x[:,6]-hi))),
                sections=sections,grid=json.loads((p/"pose_range.json").read_text()) if (p/"pose_range.json").exists() else None)


if __name__=="__main__":
    results=[audit(s,a) for s,a in ((4,"natural"),(5,"natural"),(4,"flight_orn_off"))]
    (OUT/"mouth_validation.json").write_text(json.dumps(results,indent=2))
    for r in results:
        print(r["raw"],r["feed_s"],r["sections"]["all"]["min_gap_cm"],r["max_violation_of_bounds_cm"],r["positive_subticks"])

