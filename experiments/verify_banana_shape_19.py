"""Compare rigid fruit shape reflection with archived fixed-shape dynamics."""
import csv,json,math,hashlib,argparse
from verify_fruit_steering_19 import OUT,read,audit
p=argparse.ArgumentParser();p.add_argument("seed",type=int);args=p.parse_args()
base=OUT/f"PA_{args.seed}_mirror"
treated=OUT/(base.name+"_reflected")
instrumented=OUT/(base.name+"_existing")
def extract(path):
    result=audit(path)
    rows=read(path/"trajectory.csv")
    assert len(rows)==60000 or (path/"videos/final/vida_de_mosca_log.txt").is_file()
    if (path/"banana_contacts.csv").exists():
        contacts=read(path/"banana_contacts.csv")
        flight=[r for r in contacts if r["mode"]=="VUELA"]
        # Active nearness contacts may exist at positive distance: only actual signed overlap here.
        actual=[r for r in flight if float(r["dist_cm"])<=0]
        result.update(first_fruit_pair=flight[0] if flight else None,
                      first_fruit_overlap=actual[0] if actual else None,flight_overlap_rows=len(actual))
    return result,rows
a,ar=extract(base)
if instrumented.is_dir():
    a,logged=extract(instrumented)
    assert ar==logged and read(base/"orn.csv")==read(instrumented/"orn.csv")
    a["same_instrumented_trace"]=True
b,br=extract(treated)
idx=next((i for i,(x,y) in enumerate(zip(ar,br)) if x!=y),None)
split_t=float(br[idx]["t"]) if idx is not None else float(br[-1]["t"])
input_prefix=lambda path:[r for r in read(path/"orn.csv") if float(r["t"])<=split_t]
assert input_prefix(base)==input_prefix(treated)
first_landing=next((e["time_s"] for e in b["transitions"] if e["mode"]=="ATERRIZA"),float("inf"))
flight_success=b["flight_entry_s"] is not None and b["flight_entry_s"]<first_landing
baseline_hit=a.get("first_fruit_overlap")
result=dict(seed=args.seed,baseline=a,reflected=b,first_divergent_trajectory_row=idx,
            first_divergence_s=None if idx is None else float(br[idx]["t"]),
            aligned_prefix_ticks=len(ar) if idx is None else idx,identical_orn_prefix_samples=len(input_prefix(base)),
            first_flight_entry_restored=flight_success and a["flight_entry_s"] is None,
            seed0_criterion_met=(flight_success and a["flight_entry_s"] is None and baseline_hit is not None
                                 and float(baseline_hit["post_s"])<7.1354) if args.seed==0 else None)
(treated/"shape_audit.json").write_text(json.dumps(result,indent=2))
print(result["first_divergence_s"],result["first_flight_entry_restored"],result["seed0_criterion_met"],baseline_hit,b.get("first_fruit_overlap"),b["entry_s"],b["flight_entry_s"],b["closest_cm"])
