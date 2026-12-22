"""Conservative continuous-joint reach bounds at recorded poses, in native cm."""
import csv
import json
from pathlib import Path

import numpy as np

from verify_ground_26 import ROOT, raw, read
OUT=ROOT/"reports/fruit-steering-28"


def capsule_distance(points, meta):
    """Signed distance from points to the union of all nine capsules."""
    distances=[]
    for geom in meta["geoms"].values():
        if geom["id"] not in meta["capsule_ids"]:
            continue
        radius, half=geom["size_cm"][:2]
        delta=points-np.array(geom["pos_cm"])
        axis=np.array(geom["world_matrix"])[:,2]
        u=np.clip(np.einsum("ij,j->i",delta,axis),-half,half)
        distances.append(np.linalg.norm(delta-u[:,None]*axis,axis=1)-radius)
    assert len(distances)==9
    return np.min(distances,axis=0)


def analyze(seed, arm, folder, chains):
    rows=read(folder/"trajectory.csv")
    meta=json.loads((folder/"geometry.json").read_text())
    idx=np.array([i for i,r in enumerate(rows) if r["food_index"]=="1" and r["mode"]==("BUSCA" if arm=="ground_search" else "COME")],dtype=int)
    rec=dict(seed=seed,arm=arm,raw=folder.relative_to(ROOT).as_posix(),sampled_subticks=len(idx)*4,phase="BUSCA" if arm=="ground_search" else "COME")
    if not idx.size:return rec,None
    g=np.load(folder/"subtick_geometry.npz")["values"]
    assert len(g)==len(rows)*4
    ticks=(4*idx[:,None]+np.arange(4)).ravel()
    g=g[ticks]
    # The logged root translation is post-step. Match the next step's first solve.
    roots=np.array([[float(rows[i-1][k]) for k in "xyz"] for i in idx])
    yaw=np.rad2deg([float(rows[i-1]["yaw"]) for i in idx])
    root_distance=capsule_distance(roots,meta)
    fixed_bounds=[]
    measured_bounds=[]
    root_reaches=[]
    dims={}
    for side,entry in chains.items():
        links=entry["chain"]
        names=[l["name"].split("/")[-1] for l in links]
        assert names==["labrum_"+side,"haustellum","rostrum","head","thorax",""]
        for link in links[:-1]:
            for joint in link["joints"]:
                assert joint["kind"]==3 and max(map(abs,joint["pos"]))==0
        assert len(links[-1]["joints"])==1 and links[-1]["joints"][0]["kind"]==0
        tip=meta["geoms"]["walker/labrum_"+side+"_lower_collision"]
        assert entry["radii"]==tip["size_cm"]
        ti=meta["tip_ids"].index(tip["id"])
        center_to_fruit=capsule_distance(g[:,3*ti:3*ti+3],meta)
        r=max(entry["radii"])
        measured_bounds.append(center_to_fruit-r)
        lever=float(np.linalg.norm(entry["center"]))
        displacement=np.zeros(len(g))
        for link in links[:3]:
            for joint in link["joints"]:
                j=next(i for i,item in enumerate(meta["joints"]) if item["name"]==joint["name"])
                assert joint["limited"] and joint["limits"]==meta["joints"][j]["range_rad"]
                angle=g[:,15+j]
                lo,hi=joint["limits"]
                delta=np.maximum(np.abs(angle-lo),np.abs(angle-hi))
                displacement+=2*lever*np.sin(np.minimum(delta,np.pi)/2)
            if link["name"]!="walker/rostrum":
                lever+=np.linalg.norm(link["offset"])
        # Any admissible center and the current center share one rostrum pivot.
        displacement=np.minimum(displacement,2*lever)
        fixed_bounds.append(center_to_fruit-r-displacement)
        root_reach=float(np.linalg.norm(entry["center"])+r+sum(np.linalg.norm(l["offset"]) for l in links[:-1]))
        root_reaches.append(root_reach)
        dims[side]=dict(rostrum_to_surface_upper_mm=10*(lever+r),root_to_surface_upper_mm=10*root_reach,
                        center_motion_upper_mm=float(10*displacement.max()))
    fixed=np.min(fixed_bounds,axis=0)*10
    freeroot=(root_distance-max(root_reaches))*10
    assert np.all(np.min(measured_bounds,axis=0)<=g[:,6]+1e-6)
    assert np.all(fixed<=g[:,6]*10+1e-6) and np.all(freeroot<=g[::4,6]*10+1e-6)
    rec.update(observed_min_mm=float(10*g[:,6].min()),fixed_pose_lower_mm=float(fixed.min()),
               any_heading_lower_mm=float(freeroot.min()),root_surface_min_mm=float(10*root_distance.min()),
               root_samples=len(idx),root_lower_witness_s=float(idx[np.argmin(freeroot)]*.0002),
               actual_heading_deg_at_witness=float(yaw[np.argmin(freeroot)]),
               fixed_pose_unresolved_subticks=int(sum(fixed<=0)),any_heading_unresolved_root_samples=int(sum(freeroot<=0)),reach=dims)
    return rec,dict(subtick=ticks,observed_gap_mm=g[:,6]*10,fixed_pose_lower_mm=fixed,
                    control_tick=idx,root_cm=roots,yaw_deg=yaw,any_heading_lower_mm=freeroot)


if __name__=="__main__":
    chains=json.loads((OUT/"compiled_chain.json").read_text())
    results=[]
    for seed in (0,5):
        model="AA" if seed==0 else "PG"
        for arm,folder in (("natural",raw(seed,.6)),("ground_search",raw(seed,.6)),("stop035",raw(seed,.35)),
                           *((a,ROOT/"reports/fruit-steering-27"/f"{model}_{seed}_original_existing_L12_natural_stop0.60_{a}") for a in ("yaw","height"))):
            row,series=analyze(seed,arm,folder,chains)
            results.append(row)
            if series:np.savez_compressed(OUT/f"{seed}_{arm}.npz",**series)
            print(seed,arm,row.get("observed_min_mm"),row.get("fixed_pose_lower_mm"),row.get("any_heading_lower_mm"))
    (OUT/"reach.json").write_text(json.dumps(results,indent=2))
