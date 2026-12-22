"""Validate each completed arm against its paired control and raw solver records."""
import argparse
import csv
import json
import math
from pathlib import Path

from analyze_landed_fruit_feeding_15 import score

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/landed-fruit-feeding-16"
CONTROL = {r["brain"]:ROOT/r["raw"] for r in json.loads((ROOT/"reports/landed-fruit-feeding-15/approach.json").read_text()) if r["arm"]=="control"}


def verify(seed, arm):
    trial = OUT/f"brain{seed}"/arm/"pose101"/f"brain{seed}_env000"/arm
    control = CONTROL.get(seed, OUT/f"brain{seed}/labrum_zero/pose101/brain{seed}_env000/labrum_zero")
    settings = json.loads((trial/"settings.json").read_text())
    baseline = json.loads((control/"settings.json").read_text())
    for key in ("source_state_sha256","integrator_hash","pose_seed","brain_seed","environment_rng_seed","duration_s","fixed_leg_deltas_rad"):
        assert settings[key] == baseline[key], key
    proof=json.loads((trial/"run_proof.json").read_text())
    assert proof["status"]=="complete" and proof["exact_restore"]
    metrics,_=score(trial)
    with (trial/"joint_commands.csv").open() as stream:
        changes=[i["applied_delta_rad"] for row in csv.DictReader(stream) for i in json.loads(row["intervention_json"])]
    requested=settings["intervention"]["requested_delta_rad"]
    assert any(d*requested>0 for d in changes) if requested else not changes
    with (trial/"contact_force_log.csv").open() as stream:
        ticks={round(float(r["elapsed_s"])*5000) for r in csv.DictReader(stream)
               if float(r["extension_command"])>0 and r["other_geom"] in
               ("walker/labrum_left_lower_collision","walker/labrum_right_lower_collision")
               and int(r["efc_address"])>=0 and float(r["dist_cm"])<=0 and float(r["normal_solver_force"])>1e-9}
    with (trial/"mouth_diagnostics.csv").open() as stream:
        flagged={i for i,r in enumerate(csv.DictReader(stream),1) if r["distal_union_compressive_during_extension"]=="True"}
    assert ticks==flagged
    summary=json.loads((trial/"summary.json").read_text())
    assert math.isclose(metrics["cumulative_s"],summary["distal_compressive_contact_union_s"])
    assert math.isclose(metrics["longest_s"],summary["longest_contiguous_distal_compressive_during_extension_s"])
    metrics.update(raw_compressive_ticks=len(ticks), requested_rad=requested,
                   min_applied_rad=min(changes,default=0),max_applied_rad=max(changes,default=0),
                   changed_ticks=sum(abs(v)>1e-12 for v in changes), control=control.relative_to(ROOT).as_posix())
    (trial/"verification.json").write_text(json.dumps(metrics,indent=2))
    print(json.dumps(metrics))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("seed",type=int)
    parser.add_argument("arm")
    args=parser.parse_args()
    verify(args.seed,args.arm)
