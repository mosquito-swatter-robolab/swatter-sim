"""Recompute experiment 21 entry, gain, heading and pair eligibility from raw logs."""
import csv
import json
import math

from verify_fruit_steering_20 import ROOT, TARGETS, DT, audit, read

OUT = ROOT/"reports/fruit-steering-21"
OLD = ROOT/"reports/fruit-steering-20"


def summarize(folder, arm, layout):
    scores, initial, errors = audit(folder,arm,TARGETS[layout])
    odor = read(folder/"orn.csv")
    rows = read(folder/"trajectory.csv")
    max_mean_error = 0.
    clipped = 0
    max_angular_difference = 0.
    for r in odor:
        l,rh,m,pc = (float(r[k]) for k in ("sent_L","sent_R","p_mean","p_contrast"))
        assert float(r["lambda_cm"]) == 12 and float(r["scale_hz"]) == 120 and m>0
        sent_contrast = (l-rh)/(l+rh)
        max_angular_difference = max(max_angular_difference, abs(sent_contrast-float(r["a_contrast"])))
        max_mean_error = max(max_mean_error,abs((l+rh)/2-m))
        assert 0<=m<=120 and min(l,rh)>=0 and max(l,rh)<=192+1e-10
        if arm=="PG":
            clipped += abs(240*pc)>.6
            assert min(l,rh)>=.4*m-1e-10 and max(l,rh)<=1.6*m+1e-10
    assert max(errors+[max_mean_error]) < 1e-9
    scores["raw"] = str(folder.relative_to(ROOT).as_posix())
    scores.update(first_bearing_deg=initial.get("bearing_deg"),clipped=clipped,max_diff_from_angular=max_angular_difference,mean_error_hz=max_mean_error,
                  rate_error_hz=errors[0],contrast_error=errors[1],cmd_500ms_deg=None,yaw_500ms_deg=None)
    tick = initial.get("tick")
    if tick is not None:
        window = rows[tick:tick+2500]
        if len(window)==2500 and all(r["mode"]=="VUELA" and r["yaw_cmd"] for r in window):
            scores["cmd_500ms_deg"] = math.degrees(sum(float(r["yaw_cmd"])*DT for r in window))
            yaws = [initial["pose"][-1]]+[float(r["yaw"]) for r in window]
            scores["yaw_500ms_deg"] = math.degrees(sum(math.remainder(b-a,2*math.pi) for a,b in zip(yaws,yaws[1:])))
    for side in ("L","R"):
        values = [float(r["sent_"+side]) for r in odor]
        scores["first_"+side+"_hz"] = values[0] if values else None
        scores["min_"+side+"_hz"] = min(values,default=None)
        scores["max_"+side+"_hz"] = max(values,default=None)
    return scores,initial


def main():
    results, pairs = [], []
    for seed in (2,3):
        for layout in TARGETS:
            suffix = "existing" if layout=="original" else "reflected"
            folders = [(OLD if seed==2 and arm=="PP" else OUT)/f"{arm}_{seed}_{layout}_{suffix}" for arm in ("PP","PG")]
            pair = [summarize(file,arm,layout) for file,arm in zip(folders,("PP","PG"))]
            (control,a),(gain,b) = pair
            results.extend((control,gain))
            ref_geom = (OLD/f"PP_2_{layout}_{suffix}"/"fruit_geometry.json").read_bytes()
            assert all((f/"fruit_geometry.json").read_bytes()==ref_geom for f in folders)
            n = a.get("tick",0)
            with (folders[0]/"trajectory.csv").open() as left, (folders[1]/"trajectory.csv").open() as right:
                prefix_equal = all(next(left)==next(right) for _ in range(n+1))
            eligible = bool(a and a==b and prefix_equal and control["ticks"]==gain["ticks"]==60000 and
                            gain["first_L_hz"]!=control["first_L_hz"] and all(x["yaw_500ms_deg"] is not None for x,_ in pair))
            cg,gg = control["entry_12s_label"],gain["entry_12s_label"]
            pairs.append(dict(seed=seed,layout=layout,eligible_before_bearing_check=eligible,
                              matched_ticks=n if prefix_equal else None,bearing_deg=a.get("bearing_deg"),
                              gain_entered_earlier=gg is not None and (cg is None or gg<cg)))
    for seed in (2,3):
        group = [p for p in pairs if p["seed"]==seed]
        opposite = math.prod(p["bearing_deg"] or 0 for p in group)<0
        for p in group:
            p["eligible"]=opposite and p["eligible_before_bearing_check"]
    held = [p for p in pairs if p["seed"]==3]
    decision = "invalid" if not all(p["eligible"] for p in held) else (
        "supported" if all(p["gain_entered_earlier"] for p in held) else "rejected")
    with (OUT/"results.csv").open("w",newline="") as f:
        w = csv.DictWriter(f,fieldnames=list(results[0]))
        w.writeheader()
        w.writerows(results)
    (OUT/"pair_validation.json").write_text(json.dumps(dict(pairs=pairs,heldout_decision=decision),indent=2))
    print(decision)


if __name__=="__main__":
    main()

