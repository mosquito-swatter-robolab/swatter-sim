"""Verify all 16 preregistered cells against the original target-food state machine."""
import csv
import hashlib
import json
import math
from pathlib import Path

from verify_fruit_steering_20 import ROOT, DT, audit, read

OUT = ROOT / "reports/fruit-steering-22"
TARGETS = {"original": (20.,-3.,.1), "mirror": (-7.,20.,.1)}
EVENT_LOG = Path("videos/final/vida_de_mosca_log.txt")


def analyze(path, arm, seed, layout, decay):
    target = TARGETS[layout]
    score, initial, errors = audit(path, arm, target)
    rows = read(path/"trajectory.csv")
    odor = read(path/"orn.csv")
    assert all(float(r["lambda_cm"]) == decay and float(r["scale_hz"])==120 for r in odor)
    mean_error = max((abs((float(r["sent_L"])+float(r["sent_R"]))/2-float(r["p_mean"])) for r in odor),default=0)
    assert max(errors+[mean_error]) < 1e-9
    assert all(0<=float(r[k])<=192+1e-9 for r in odor for k in ("sent_L","sent_R"))
    log = (path/EVENT_LOG).read_text(encoding="utf8")
    assert "Video:" in log
    duration=len(rows)*DT
    assert len(rows)==80001 or (rows[-1]["mode"]=="DESCANSA" and "descansa" in log)
    stages={}
    previous=None
    feed_rate=feed_threshold=None
    entry_full=next((float(r["t"]) for r in rows if r["mode"]=="VUELA" and float(r["t"])<score["flight_end_exclusive"] and float(r["distance_cm"])<=2),None)
    for i,r in enumerate(rows):
        mode=r["mode"]
        if previous is None or mode!=previous["mode"]:
            before=previous["mode"] if previous else ""
            t=float(r["t"])
            at_target=int(r["food_index"])==1
            if mode=="ATERRIZA" and before=="VUELA" and at_target and "land" not in stages:
                assert float(r["food_distance_xy_pre_cm"])<3
                stages["land"]=t
            if mode=="BUSCA" and before=="ATERRIZA" and "land" in stages:
                stages.setdefault("ground",t)
            if mode=="COME" and before=="BUSCA" and at_target and "ground" in stages:
                assert float(r["food_distance_xy_pre_cm"])<.6 and int(r["taste_zone_pre"])==1 and float(r["hunger"])>.2
                first_taste=i
                while first_taste>0 and int(rows[first_taste-1]["taste_zone_pre"]) and rows[first_taste-1]["mode"]=="BUSCA":
                    first_taste-=1
                feed_threshold=max(6.,1.5*float(rows[first_taste]["proboscis_hz"])+3.)
                feed_rate=float(r["proboscis_hz"])
                assert feed_rate>feed_threshold
                stages.setdefault("feed",t)
            if mode=="DESCANSA" and before=="COME" and at_target and "feed" in stages:
                assert int(r["meals"])>int(previous["meals"]) and float(r["hunger"])==0
                stages.setdefault("rest",t)
        previous=r
    for key,txt in (("land","de la comida #2"),("feed","llegó a la comida #2"),("rest","saciada de la comida #2")):
        if key in stages: assert txt in log
    entry=score["entry_12s_label"]
    complete=entry is not None and "rest" in stages and entry<stages["land"]<stages["ground"]<stages["feed"]<stages["rest"]
    prefix_n=initial.get("tick",len(rows))
    h=hashlib.sha256()
    with (path/"trajectory.csv").open("rb") as f:
        for _ in range(prefix_n+1):h.update(next(f))
    yaw500=None
    if initial and prefix_n+2500<=len(rows):
        window=rows[prefix_n:prefix_n+2500]
        if all(r["mode"]=="VUELA" for r in window):
            yaws=[initial["pose"][-1]]+[float(r["yaw"]) for r in window]
            yaw500=math.degrees(sum(math.remainder(b-a,2*math.pi) for a,b in zip(yaws,yaws[1:])))
    result=dict(seed=seed,layout=layout,lambda_cm=decay,arm=arm,**score,
                duration_s=duration,bearing_deg=initial.get("bearing_deg"),
                onset_xy_cm=math.dist(initial["pose"][:2],target[:2]) if initial else None,
                onset_3d_cm=math.dist(initial["pose"][:3],target) if initial else None,
                first_L_hz=float(odor[0]["sent_L"]) if odor else None,
                first_R_hz=float(odor[0]["sent_R"]) if odor else None,
                first_half_s_turn_deg=yaw500,max_rate_error_hz=errors[0],mean_error_hz=mean_error,
                target_landing_s=stages.get("land"),ground_search_s=stages.get("ground"),
                target_feed_s=stages.get("feed"),feed_rate_hz=feed_rate,feed_threshold_hz=feed_threshold,
                first_flight_entry_full_s=entry_full,ordered_by_end=entry_full is not None and "rest" in stages and entry_full<stages["land"],
                target_rest_s=stages.get("rest"),ordered_complete=complete)
    return result,initial,h.digest()


def main():
    results,pairs=[],[]
    for decay in (12,18):
        for seed in (4,5):
            for layout in TARGETS:
                suffix="existing" if layout=="original" else "reflected"
                folders=[OUT/f"{arm}_{seed}_{layout}_{suffix}_L{decay}" for arm in ("PP","PG")]
                p,g=[analyze(f,arm,seed,layout,decay) for f,arm in zip(folders,("PP","PG"))]
                assert (folders[0]/"fruit_geometry.json").read_bytes()==(folders[1]/"fruit_geometry.json").read_bytes()
                control,gain=p[0],g[0]
                assert p[1:]==g[1:]
                active=bool(p[1])
                c,h=control["entry_12s_label"],gain["entry_12s_label"]
                pairs.append(dict(seed=seed,layout=layout,lambda_cm=decay,active=active,
                                  prefix_ticks=p[1].get("tick"),matched_prefix=True,
                                  gain_win=active and h is not None and (c is None or h<c)))
                results.extend((control,gain))
    with (OUT/"results.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(results[0]));w.writeheader();w.writerows(results)
    verdict={str(d):all(p["gain_win"] for p in pairs if p["lambda_cm"]==d) for d in (12,18)}
    (OUT/"validation.json").write_text(json.dumps(dict(pairs=pairs,all_four_gain_wins=verdict),indent=2))
    print(verdict)


if __name__=="__main__":
    main()

