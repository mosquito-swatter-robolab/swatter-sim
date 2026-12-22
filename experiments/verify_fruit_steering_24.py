"""Align the independent neural replays to control ticks and audit model feeding and physical contact."""
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path
from statistics import mean

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"reports/fruit-steering-24"
DT=.0002


def read(path):
    with path.open() as f:return list(csv.DictReader(f))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit(seed):
    folder=OUT/f"PG_{seed}_original_existing_L12"
    base=ROOT/"reports/fruit-steering-22"/folder.name
    for f in ("trajectory.csv","orn.csv","fruit_geometry.json"):
        assert digest(folder/f)==digest(base/f)
    rows=read(folder/"trajectory.csv")
    with (folder/"neural.jsonl").open() as f:sens=[json.loads(line) for line in f]
    n=read(folder/"natural/rates.csv");o=read(folder/"flight_orn_off/rates.csv")
    ft=read(folder/"first_taste_off/rates.csv")
    ends=[json.loads((folder/a/"end.json").read_text()) for a in ("natural","flight_orn_off","first_taste_off")]
    assert ends[0]["rng"]==ends[1]["rng"] and ends[0]["ms"]==ends[1]["ms"]==len(sens)==len(n)==len(o)
    assert ends[2]["rng"]==ends[0]["rng"] and ends[2]["ms"]==len(ft)==len(sens)
    first_change=None
    rates={}
    taste_started=False
    for a,b,c,r in zip(n,o,ft,sens):
        tick=round(r["t"]/DT)
        assert float(a["t"])==float(b["t"])==r["t"] and float(a["proboscis_hz"])==r["rate"]==float(rows[tick]["proboscis_hz"])
        active=r["mode"]=="VUELA" and r["food"]==1 and "orn_L" in dict(r["inputs"])
        assert int(b["odor_suppressed"])==active
        assert float(c["t"])==r["t"]
        suppress_taste=r["food"]==0 and dict(r["inputs"]).get("gusto",0)>0
        assert int(c["taste_suppressed"])==suppress_taste and int(c["odor_suppressed"])==0
        taste_started=taste_started or suppress_taste
        if not taste_started: assert c["proboscis_hz"]==a["proboscis_hz"]
        if first_change is None and a["proboscis_hz"]!=b["proboscis_hz"]:
            assert active
            first_change=r["t"]
        rates[tick]=(float(a["proboscis_hz"]),float(b["proboscis_hz"]),float(c["proboscis_hz"]))
    current=(0.,0.,0.)
    aligned=[]
    for i,r in enumerate(rows):
        current=rates.get(i,current)
        assert current[0]==float(r["proboscis_hz"])
        aligned.append(current)
    land=next(i for i,r in enumerate(rows) if r["mode"]=="ATERRIZA")
    ground=next(i for i in range(land,len(rows)) if rows[i]["mode"]=="BUSCA")
    feed=next((i for i in range(ground,len(rows)) if rows[i]["mode"]=="COME"),None)
    stop=feed+1 if feed is not None else len(rows)
    def taste(i):
        r=rows[i]
        return r["food_index"]=="1" and int(r["taste_zone_pre"]) and float(r["hunger"])>.2
    episodes=[]
    for truth,g in itertools.groupby(range(ground,stop),key=taste):
        if not truth:continue
        ticks=list(g);start=ticks[0]
        e=dict(start_s=float(rows[start]["t"]),duration_s=len(ticks)*DT,hunger=float(rows[start]["hunger"]))
        for arm,j in (("natural",0),("off",1),("first_taste_off",2)):
            threshold=max(6.,1.5*aligned[start][j]+3)
            hit=next((i for i in ticks if aligned[i][j]>threshold),None)
            e[arm]=dict(arrival_hz=aligned[start][j],threshold_hz=threshold,peak_hz=max(aligned[i][j] for i in ticks),
                        gate_hit_s=float(rows[hit]["t"]) if hit is not None else None)
        episodes.append(e)
    assert next((e["natural"]["gate_hit_s"] for e in episodes if e["natural"]["gate_hit_s"] is not None),None)==(float(rows[feed]["t"]) if feed is not None else None)
    phases=[]
    first_taste=episodes[0]["start_s"]
    for phase,g in itertools.groupby((r for r in sens if r["t"]<first_taste),key=lambda r:r["mode"]):
        window=list(g)
        inputs=[dict(r["inputs"]) for r in window]
        channels={k:dict(positive_ms=sum(v.get(k,0)>0 for v in inputs),mean_hz=mean(v.get(k,0.) for v in inputs)) for k in sorted(set().union(*inputs))}
        phases.append(dict(mode=phase,start_s=window[0]["t"],end_s=window[-1]["t"],ms=len(window),channels=channels,
                           tactile_samples=sum(r["touch"] is not None for r in window),touch_nonzero_ms=sum(any(r["touch"] or []) for r in window),
                           start_hz=window[0]["rate"],end_hz=window[-1]["rate"],mean_hz=mean(r["rate"] for r in window)))
    coverage=json.loads((folder/"distal_coverage.json").read_text())
    assert coverage["subticks"]==len(rows)*4 and sum(coverage["by_mode"].values())==coverage["subticks"]
    contacts=read(folder/"distal_contacts.csv")
    pos={int(r["subtick"]) for r in contacts if float(r["dist_cm"])<=0 and int(r["efc_address"])>=0 and float(r["normal_force_native"])>1e-9}
    assert all(0<=k<coverage["subticks"] for k in pos)
    feed_pos={k for k in pos if rows[k//4]["mode"]=="COME" and rows[k//4]["food_index"]=="1"}
    flight_end=aligned[land-1]
    first_food_end=next(i-1 for i in range(1,len(rows)) if rows[i]["mode"]=="ESCAPA" and rows[i-1]["mode"]=="COME")
    first_food_end_rates=aligned[first_food_end]
    down=flight_end[1]<flight_end[0] and episodes[0]["off"]["arrival_hz"]<episodes[0]["natural"]["arrival_hz"]
    gate=any(e["off"]["gate_hit_s"] is not None for e in episodes)
    return dict(seed=seed,raw=folder.name,trajectory_sha256=digest(folder/"trajectory.csv"),neural_samples=len(sens),
                masked_ms=ends[1]["changed"],first_food_taste_masked_ms=ends[2]["changed"],first_food_end_hz=first_food_end_rates,
                first_taste_parts=dict(both_rates_lower=first_food_end_rates[2]<first_food_end_rates[0] and episodes[0]["first_taste_off"]["arrival_hz"]<episodes[0]["natural"]["arrival_hz"],
                                      gate_crossed=any(e["first_taste_off"]["gate_hit_s"] is not None for e in episodes)),population_size=ends[0]["population_size"],first_rate_diff_s=first_change,
                flight_end_hz=flight_end,ground_onset_hz=aligned[ground],episodes=episodes,
                phases=phases,hypothesis_parts=dict(both_rates_lower=down,off_gate_crossed=gate),
                model_feed_s=float(rows[feed]["t"]) if feed is not None else None,
                rest_s=next((float(r["t"]) for r in rows if r["mode"]=="DESCANSA"),None),
                distal_subticks=coverage["subticks"],all_contact_pair_rows=len(contacts),positive_subticks=len(pos),
                target_feeding_subticks=sum(r["mode"]=="COME" and r["food_index"]=="1" for r in rows)*4,
                positive_in_target_feeding=len(feed_pos),contact_ms=len(pos)*.05)


if __name__=="__main__":
    data=[audit(s) for s in (4,5)]
    (OUT/"analysis.json").write_text(json.dumps(data,indent=2))
    for d in data:print(d["seed"],d["flight_end_hz"],d["episodes"],d["positive_subticks"])

