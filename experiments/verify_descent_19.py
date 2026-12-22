"""Compare the one-branch policy perturbation with the unchanged 12-second trace."""
import argparse
import json
import math
from verify_fruit_steering_19 import OUT, DT, audit, read

p=argparse.ArgumentParser();p.add_argument("seed",type=int);args=p.parse_args()
ref=OUT/f"PA_{args.seed}_mirror"
new=OUT/(ref.name+"_late")
a,b=audit(ref),audit(new)
change_path=new/"first_descent_change.json"
delta=json.loads(change_path.read_text()) if change_path.is_file() else None
ta=read(ref/"trajectory.csv");tb=read(new/"trajectory.csv")
assert len(tb)==60000 or (new/"videos/final/vida_de_mosca_log.txt").is_file()
idx=round(delta["t"]/DT) if delta else min(len(ta),len(tb))
assert ta[:idx]==tb[:idx]
keys=("t","orig_L","orig_R","sent_L","sent_R","x","y","yaw","lambda_cm","scale_hz","a_mean","a_contrast","p_mean","p_contrast","target_x","target_y")
def prefix(path):
    return [tuple(r[k] for k in keys) for r in read(path/"orn.csv") if not delta or float(r["t"])<=delta["t"]]
assert prefix(ref)==prefix(new)
if delta: assert 2<=delta["d_food"]<3 and delta["z_rate"]!=-1.6
def first_flight_leg(data):
    tland=next((r["time_s"] for r in data["transitions"] if r["mode"]=="ATERRIZA"), float("inf"))
    return data["flight_entry_s"] is not None and data["flight_entry_s"]<tland
result=dict(seed=args.seed,baseline=a,treatment=b,first_changed_command=delta,verified_prefix_ticks=idx,
            matching_orn_prefix_samples=len(prefix(new)),intervention_applied=bool(delta),
            primary_pass=bool(delta) and first_flight_leg(b) and not first_flight_leg(a))
(new/"audit.json").write_text(json.dumps(result,indent=2))
print(result["primary_pass"],delta,{k:b[k] for k in ("entry_s","flight_entry_s","closest_cm","end_cm","transitions")})
