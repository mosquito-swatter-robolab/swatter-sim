"""Re-run or independently audit the recorded short distal compressions."""
import argparse
import csv
import hashlib
import itertools
import json
from pathlib import Path
import shutil
import sys
from analyze_landed_fruit_feeding_15 import score

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"reports/landed-fruit-feeding-17"
ARM="head_pitch_minus005"
def rerun(seed):
    import landed_fruit_feeding_13 as engine
    engine.OUT=OUT/"repeat"/str(seed)
    pose=engine.OUT/"pose101"
    pose.mkdir(parents=True,exist_ok=True)
    if (pose/f"brain{seed}_env000"/ARM/"run_proof.json").exists(): raise FileExistsError("Completed repeat already present")
    for name in ("settled_state.npz","settled_state.json"):
        shutil.copyfile(ROOT/"reports/landed-fruit-feeding-08/seed101"/name,pose/name)
    sys.argv[1:]=["--pose-seed","101","--brain-seed",str(seed),"--environment-seed","0","--condition",ARM]
    engine.main(extra_conditions=(ARM,),head_delta=-0.05)

def digest(path):
    with path.open("rb") as f: return hashlib.file_digest(f,"sha256").hexdigest()

def audit(seed):
    suffix=Path("pose101")/f"brain{seed}_env000"/ARM
    a=ROOT/"reports/landed-fruit-feeding-16"/f"brain{seed}"/ARM/suffix
    b=OUT/"repeat"/str(seed)/suffix
    hashes={}
    for name in ("mouth_diagnostics","joint_commands","trajectory","contact_force_log","brain_input","qpos_100hz"):
        hashes[name]=digest(b/(name+".csv"))
        assert hashes[name]==digest(a/(name+".csv")),name
    metrics,_=score(b)
    control,_=score(ROOT/f"reports/landed-fruit-feeding-14/p101_b{seed}_labrum_zero/pose101/brain{seed}_env000/labrum_zero")
    with (b/"contact_force_log.csv").open() as f:
        distal=[r for r in csv.DictReader(f) if r["distal_labrum"]=="True" and float(r["extension_command"])>0]
    positive=[r for r in distal if int(r["efc_address"])>=0 and float(r["dist_cm"])<=0 and float(r["normal_solver_force"])>1e-9]
    ticks=sorted({round(float(r["elapsed_s"])*5000) for r in positive})
    assert abs(len(ticks)*0.0002-metrics["cumulative_s"])<1e-10
    return dict(seed=seed,original=str(a.relative_to(ROOT)),matched_sha256=hashes,metrics=metrics,control=control,
                positive_contact_ticks=ticks,positive_solver_rows=len(positive),
                positive_force_native_range=[min(float(r["normal_solver_force"]) for r in positive),max(float(r["normal_solver_force"]) for r in positive)],
                positive_geoms=sorted({r["other_geom"] for r in positive}),
                negative_distal_force_rows=sum(float(r["normal_solver_force"])<0 for r in distal))

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--rerun",type=int,choices=(101,104))
    args=parser.parse_args()
    if args.rerun: rerun(args.rerun)
    else:
        result=[audit(s) for s in (101,104)]
        (OUT/"repeat_audit.json").write_text(json.dumps(result,indent=2))
        for r in result: print(r["seed"],r["metrics"]["latency_ms"],r["positive_force_native_range"],r["positive_geoms"],r["negative_distal_force_rows"])
