"""Independently score the frozen seed-2 fruit steering comparison."""
import csv
import json
import math
from pathlib import Path

from verify_fruit_steering_18 import MIRROR, read

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/fruit-steering-20"
TARGETS = {"original": (24., -5., .1), "mirror": MIRROR}
DT = .0002


def audit(folder, arm, target, restore=None):
    rows = read(folder / "trajectory.csv")
    odor = read(folder / "orn.csv")
    assert all(abs(float(r["t"]) - i * DT) < 1e-10 for i, r in enumerate(rows))
    assert all(abs(math.dist(tuple(float(r[k]) for k in "xyz"), target)
                   - float(r["distance_cm"])) < 1e-9 for r in rows)
    first = next((i for i, r in enumerate(rows) if r["mode"] == "VUELA"), len(rows))
    end = next((i for i in range(first, len(rows)) if rows[i]["mode"] != "VUELA"), len(rows))
    scores = {}
    for horizon in (8, 12):
        window = rows[first:min(end, round(horizon / DT))]
        hit = next((r for r in window if float(r["distance_cm"]) <= 2), None)
        scores[f"entry_{horizon}s_label"] = float(hit["t"]) if hit else None
        scores[f"min_{horizon}s_cm"] = min((float(r["distance_cm"]) for r in window), default=None)
    later = next((r for r in rows[end:] if float(r["distance_cm"]) <= 2), None)
    errors = [0., 0.]
    initial = {}
    for i, r in enumerate(odor):
        x, y, yaw, lam, hz = (float(r[k]) for k in ("x","y","yaw","lambda_cm","scale_hz"))
        dx, dy = target[0]-x, target[1]-y
        assert tuple(float(r[k]) for k in ("target_x","target_y")) == target[:2]
        az = math.remainder(math.atan2(dy, dx)-yaw, 2*math.pi)
        left, right = (hz*math.exp(-math.hypot(dx+s*.03*math.sin(yaw),dy-s*.03*math.cos(yaw))/lam)
                       for s in (1,-1))
        mean = (left+right)/2
        contrast = .6*math.sin(az)
        pc = (left-right)/(left+right)
        c = contrast if arm == "PA" else pc
        if arm == "PG":
            c = max(-.6, min(.6, 240*pc))
        sent_mean=mean
        if restore:
            l12,r12=(hz*math.exp(-math.hypot(dx+s*.03*math.sin(yaw),dy-s*.03*math.cos(yaw))/12) for s in (1,-1))
            if "M" in restore: sent_mean=(l12+r12)/2
            if "C" in restore: c=max(-.6,min(.6,240*(l12-r12)/(l12+r12)))
        expected = (sent_mean*(1+c), sent_mean*(1-c), mean, hz*math.exp(-math.hypot(dx,dy)/lam))
        for k, v in zip(("sent_L","sent_R","p_mean","a_mean"), expected):
            errors[0] = max(errors[0], abs(float(r[k])-v))
        errors[1] = max(errors[1], abs(float(r["a_contrast"])-contrast), abs(float(r["p_contrast"])-pc))
        tick = round(float(r["t"])/DT)
        assert tick > 0 and rows[tick-1]["mode"] == "VUELA"
        assert all(abs(float(rows[tick-1][k])-float(r[k])) < 1e-12 for k in ("x","y","yaw"))
        if i == 0:
            initial = dict(tick=tick, bearing_deg=math.degrees(az), mean_hz=mean, ca=contrast, cp=pc,
                           pose=[x,y,float(rows[tick-1]["z"]),yaw])
    summary = dict(raw=folder.name, ticks=len(rows), flight_start_label=first*DT if first<len(rows) else None,
                   flight_end_exclusive=end*DT, orn_samples=len(odor), later_entry_label=float(later["t"]) if later else None,
                   later_entry_mode=later["mode"] if later else None, **scores)
    return summary, initial, errors


def reflect(x,y):
    a = 2*.9256637402090376
    return (math.cos(a)*x+math.sin(a)*y, math.sin(a)*x-math.cos(a)*y)


def endpoints(shape):
    w,x,y,z = shape["orientation_wxyz"]
    direction = (2*(x*z+w*y), 2*(y*z-w*x), 1-2*(x*x+y*y))
    return [tuple(p+s*shape["size"][1]*d for p,d in zip(shape["position_cm"],direction)) for s in (-1,1)]


def main():
    results, checks, shapes = [], {}, {}
    for layout,target in TARGETS.items():
        state = []
        for arm in ("PA","PP"):
            suffix = "existing" if layout=="original" else "reflected"
            folder = OUT / f"{arm}_2_{layout}_{suffix}"
            summary, initial, errors = audit(folder,arm,target)
            results.append(summary)
            state.append((folder,initial))
            checks[folder.name] = dict(initial=initial,max_hz_error=errors[0],max_contrast_error=errors[1])
            assert max(errors) < 1e-9
        (pa,a),(pp,b) = state
        shapes[layout] = json.loads((pa/"fruit_geometry.json").read_text())
        assert shapes[layout] and shapes[layout] == json.loads((pp/"fruit_geometry.json").read_text())
        prefix = a.get("tick",0)
        with (pa/"trajectory.csv").open() as left, (pp/"trajectory.csv").open() as right:
            assert all(next(left)==next(right) for _ in range(prefix+1))
        checks[layout] = dict(equal_pre_input_ticks=prefix, eligible_pair=bool(a and a==b and abs(a["ca"]-a["cp"])>1e-9))
    orig,mir = shapes["original"], shapes["mirror"]
    assert orig.keys()==mir.keys()
    geom_error = 0.
    for name, shape in orig.items():
        assert shape["size"]==mir[name]["size"] or math.dist(shape["size"],mir[name]["size"]) < 1e-10
        dest = endpoints(mir[name])
        for x,y,z in endpoints(shape):
            dx,dy=reflect(x-24,y+5)
            geom_error=max(geom_error,min(math.dist((MIRROR[0]+dx,MIRROR[1]+dy,z),p) for p in dest))
    assert geom_error < 1e-9
    checks["max_reflected_endpoint_error_cm"]=geom_error
    bearings=[checks[r["raw"]]["initial"].get("bearing_deg",0) for r in results[::2]]
    checks["eligible"]=all(r["ticks"]==60000 for r in results) and all(checks[k]["eligible_pair"] for k in TARGETS) and bearings[0]*bearings[1]<0
    with (OUT/"results.csv").open("w",newline="") as handle:
        writer=csv.DictWriter(handle,fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    (OUT/"pair_validation.json").write_text(json.dumps(checks,indent=2))
    print(json.dumps(results,indent=2))
    print("eligible",checks["eligible"])


if __name__=="__main__":
    main()



