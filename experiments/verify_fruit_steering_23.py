"""Verify experiment 23 mixed ORN inputs and score flight, controller and taste evidence."""
import csv
import itertools
import json
import math
from pathlib import Path

from verify_fruit_steering_20 import audit, read, ROOT

OUT=ROOT/"reports/fruit-steering-23"
BASE=ROOT/"reports/fruit-steering-22"
TARGETS={"original":(20.,-3.,.1),"mirror":(-7.,20.,.1)}
DT=.0002


def feeding():
    analyses=[]
    for seed in (4,5):
        folder=BASE/f"PG_{seed}_original_existing_L12"
        rows=read(folder/"trajectory.csv")
        start=next(i for i in range(1,len(rows)) if rows[i-1]["mode"]=="ATERRIZA" and rows[i]["mode"]=="BUSCA")
        ground=rows[start:]
        first_feed=next((i for i,r in enumerate(ground) if r["mode"]=="COME" and r["food_index"]=="1"),len(ground))
        search=ground[:first_feed+1]
        episodes=[]
        def taste(r):
            return r["food_index"]=="1" and r["taste_zone_pre"]=="1"
        for valid,group in itertools.groupby(search,key=taste):
            if not valid: continue
            group=list(group)
            baseline=float(group[0]["proboscis_hz"])
            threshold=max(6.,1.5*baseline+3.)
            peak=max(float(r["proboscis_hz"]) for r in group)
            episodes.append(dict(start_s=float(group[0]["t"]),duration_s=len(group)*DT,
                                 onset_hz=baseline,threshold_hz=threshold,peak_hz=peak,margin_hz=peak-threshold))
        assert any(e["margin_hz"]>0 for e in episodes)==(first_feed<len(ground))
        contacts=read(folder/"banana_contacts.csv")
        analyses.append(dict(seed=seed,raw=folder.name,ground_start_s=float(ground[0]["t"]),
                             pre_feed_min_xy_cm=min(float(r["food_distance_xy_pre_cm"]) for r in search),
                             onset_hunger=float(search[0]["hunger"]),end_hunger=float(ground[-1]["hunger"]),
                             feed_s=float(ground[first_feed]["t"]) if first_feed<len(ground) else None,
                             rest_s=next((float(r["t"]) for r in ground if r["mode"]=="DESCANSA"),None),
                             pre_feed_taste_s=sum(e["duration_s"] for e in episodes),episodes=episodes,
                             logged_banana_pairs_after_ground=sorted({r["fly_geom"] for r in contacts if float(r["post_s"])>=float(ground[0]["t"])})))
    (OUT/"feeding.json").write_text(json.dumps(analyses,indent=2))
    return analyses


def assess(folder,layout,restore):
    rows=read(folder/"trajectory.csv")
    score,initial,errors=audit(folder,"PG",TARGETS[layout],restore)
    assert max(errors)<1e-9
    assert len(rows)==80001 or rows[-1]["mode"]=="DESCANSA"
    assert (folder/"videos/final/vida_de_mosca_log.txt").is_file()
    score["raw"]=folder.relative_to(ROOT).as_posix()
    result=dict(layout=layout,condition=restore or folder.name.split("_")[-1],**score,
                max_rate_error_hz=errors[0],start_bearing_deg=initial["bearing_deg"],
                landing_s=next((float(r["t"]) for r in rows if r["mode"]=="ATERRIZA"),None),
                feed_s=next((float(r["t"]) for r in rows if r["mode"]=="COME" and r["food_index"]=="1"),None))
    flight=[r for i,r in enumerate(rows) if i>0 and rows[i-1]["mode"]=="VUELA" and r["food_index"]=="1"]
    ds=[float(r["food_distance_xy_pre_cm"]) for r in flight]
    result["same_pose_speed_conc_threshold_crossings"]=sum((math.exp(-d/12)<.05)!=(math.exp(-d/18)<.05) for d in ds)
    result["same_pose_odor_threshold_crossings"]=sum((math.exp(-d/12)>.01)!=(math.exp(-d/18)>.01) for d in ds)
    return result,initial


def controller(folder):
    policy=read(folder/"policy.csv")
    speed_switches=0
    odor_switches=0
    entries=[]
    within=[]
    blocked=0
    for r in policy:
        d=float(r["food_xy_cm"])
        near=d<3 and float(r["dn_hz"])>3
        c12,c18=(math.exp(-d/l) for l in (12,18))
        speed=lambda c: 7. if near else (15. if c<.05 else 10.)
        assert abs(float(r["center_conc"])-c18)<1e-10 and bool(int(r["near"]))==near
        assert speed(c18)==float(r["speed"])
        if near: assert float(r["z_rate"])==-1.6
        speed_switches+=speed(c12)!=speed(c18)
        odor_switches+=(c12>.01)!=(c18>.01)
        if d<3:
            within.append(float(r["t"]))
            blocked+=not near
        if near: entries.append(float(r["t"]))
    return dict(n=len(policy),direct_speed_switch_ticks=speed_switches,direct_odor_gate_switch_ticks=odor_switches,
                first_near_descent_s=min(entries,default=None),first_3cm_xy_s=min(within,default=None),
                within_3cm_without_descent_ticks=blocked)


def main():
    feeding()
    records=[]
    tests={}
    history={}
    for layout,target in TARGETS.items():
        suffix="existing" if layout=="original" else "reflected"
        prefix=f"PG_4_{layout}_{suffix}_L"
        base12,base18=(BASE/(prefix+str(d)) for d in (12,18))
        standard,initial=assess(base18,layout,None)
        reference,initial12=assess(base12,layout,None)
        records.extend((reference,standard))
        cells={}
        for restore in ("M","C","MC","MC_pre12"):
            folder=OUT/(prefix+"18_"+restore)
            result,first=assess(folder,layout,restore.split("_")[0])
            result["condition"]=restore
            pre12=restore=="MC_pre12"
            if pre12:
                assert first["pose"]==initial12["pose"] and first["tick"]==initial12["tick"]
                assert float((folder/"field_switch_s.txt").read_text())<=first["tick"]*DT
                history[layout]=abs(result["entry_12s_label"]-reference["entry_12s_label"])<=DT+1e-12 if result["entry_12s_label"] is not None else False
            else:
                assert initial==first
            prefix_base=base12 if pre12 else base18
            with (prefix_base/"trajectory.csv").open("rb") as a,(folder/"trajectory.csv").open("rb") as b:
                assert all(next(a)==next(b) for _ in range(first["tick"]+1))
            assert (folder/"fruit_geometry.json").read_bytes()==(base18/"fruit_geometry.json").read_bytes()
            baseline=read(base12/"trajectory.csv")
            fresh=read(folder/"trajectory.csv")
            n=min(len(fresh),len(baseline))
            first_diff=next((i for i in range(n) if any(fresh[i][k]!=baseline[i][k] for k in ("x","y","z","yaw","mode","yaw_cmd"))),None)
            result.update(controller(folder))
            result.update(first_pose_or_cmd_diff_vs_all12_s=first_diff*DT if first_diff is not None else None,
                          trajectory_identical_vs_all12=first_diff is None and len(baseline)==len(fresh))
            cells[restore]=result["entry_12s_label"] is not None
            records.append(result)
        tests[layout]=cells["C"] and not cells["M"]
    columns=list(dict.fromkeys(k for r in records for k in r))
    with (OUT/"results.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=columns);w.writeheader();w.writerows(records)
    (OUT/"validation.json").write_text(json.dumps(dict(layout_hypothesis=tests,joint=all(tests.values()),preflight_time_recovered=history),indent=2))
    print(tests)


if __name__=="__main__":
    main()



