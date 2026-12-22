"""Verify single-axis pairs, actual behavior order, force and 3D separation."""
from itertools import groupby
from pathlib import Path
import json
import os

import numpy as np

from verify_ground_26 import DT, ROOT, raw, read, score

OUT = Path(os.environ.get("FRUIT27_OUT", ROOT / "reports/fruit-steering-27")).resolve()


def verify(seed, arm):
    control = raw(seed, .60)
    folder = control if arm == "control" else OUT / f"{'AA' if seed == 0 else 'PG'}_{seed}_original_existing_L12_natural_stop0.60_{arm}"
    result = score(seed,.6,None if arm == "control" else folder)
    rows = read(folder / "trajectory.csv")
    stock = read(control / "trajectory.csv")
    shape = json.loads((folder / "fruit_geometry.json").read_text())
    reference = json.loads((control / "fruit_geometry.json").read_text())
    assert len(shape) == 9 and shape.keys() == reference.keys()
    for name, g in shape.items():
        ref = reference[name]
        np.testing.assert_allclose(np.array(g["position_cm"]) - ref["position_cm"], [0,0,-.1 if arm=="height" else 0], atol=1e-12,rtol=0)
        np.testing.assert_allclose(g["orientation_wxyz"], ref["orientation_wxyz"], atol=1e-12,rtol=0)
        np.testing.assert_allclose(g["size"], ref["size"], atol=1e-12,rtol=0)
    first_diff = next((i for i,(a,b) in enumerate(zip(rows,stock)) if a!=b),min(len(rows),len(stock)))
    result["identical_prefix_ticks"] = first_diff
    commands = read(folder / "ground_commands.csv") if (folder / "ground_commands.csv").exists() else []
    gate = [r for r in commands if r["in_taste"] == "1"]
    if gate:
        assert all(float(r["speed"])==0 and r["walk"]=="0" for r in gate)
        for r in gate:
            expected = np.clip(float(r["bearing_rad"]),-2,2) if arm=="yaw" else 0
            assert abs(float(r["yaw_rate"])-expected) < 1e-12
        if arm=="yaw":
            assert first_diff >= round(float(gate[0]["t"])/DT)
    result["taste_yaw_updates"] = sum(float(r["yaw_rate"])!=0 for r in gate)
    result["gate_first_s"] = float(gate[0]["t"]) if gate else None
    result["flight_orn_file_match"] = (folder/"orn.csv").read_bytes()==(control/"orn.csv").read_bytes()
    taste_trace = [r for r in rows if r["food_index"]=="1" and r["mode"]=="BUSCA" and r["taste_zone_pre"]=="1"]
    result["ground_taste_before_feed_s"]=len(taste_trace)*DT
    result["last_s"]=float(rows[-1]["t"])
    result["last_mode"]=rows[-1]["mode"]
    result["last_hunger"]=float(rows[-1]["hunger"])
    result["taste_visits"]=sum(1 for flag,_ in groupby(rows,lambda r:r["food_index"]=="1" and r["mode"]=="BUSCA" and r["taste_zone_pre"]=="1") if flag)
    first_meal = next((float(r["t"]) for r in rows if r["mode"]=="COME" and r["food_index"]=="0"),None)
    escape = next((float(r["t"]) for r in rows if r["mode"]=="ESCAPA"),None)
    e = result["events"]
    order = [first_meal,escape,result["flight_entry_s"]] + [e[k]["t_s"] if e[k] else None for k in ("land","ground","taste","feed","rest")]
    result["order_s"] = order
    result["ordered"] = all(t is not None for t in order) and order==sorted(order)
    hits = set()
    peak=0.
    for r in read(folder/"distal_contacts.csv"):
        if r["mode"] not in ("ATERRIZA","BUSCA","COME") or r["food_index"]!="1":continue
        if float(r["dist_cm"])<=0 and int(r["efc_address"])>=0 and float(r["normal_force_native"])>1e-9:
            k=int(r["subtick"])
            if e["land"] and k*.00005>=e["land"]["t_s"] and (not e["rest"] or k*.00005<e["rest"]["t_s"]):
                hits.add(k)
                peak=max(peak,float(r["normal_force_native"]))
    assert len(hits)==result["ground"]["positive_subticks"]
    result["compression_ms"]=len(hits)*.05
    result["longest_ms"]=max((sum(1 for _ in g) for _,g in groupby(enumerate(sorted(hits)),lambda it:it[1]-it[0])),default=0)*.05
    result["peak_native"]=peak
    result["arm"]=arm
    if e["feed"]:
        offset=(np.array(e["feed"]["fruit_surface_cm"])-e["feed"]["tip_surface_cm"])*10
        result["feed_offset_mm"]=[float(np.linalg.norm(offset[:2])),float(offset[2])]
    return result


if __name__=="__main__":
    results=[verify(s,a) for s in (0,5) for a in ("control","yaw","height")]
    for d in results:
        c=next(r for r in results if r["arm"]=="control" and r["seed"]==d["seed"])
        d["new_compression_and_order"]=bool(d["compression_ms"]>0 and c["compression_ms"]==0 and d["ordered"])
    (OUT/"analysis.json").write_text(json.dumps(results,indent=2))
    for d in results:
        print(d["seed"],d["arm"],d["ordered"],d["ground"]["gap_mm"],d["compression_ms"])

