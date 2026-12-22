"""Independent diagnosis, selection, and final audit for DN 30-degree tuning."""
from __future__ import annotations
import argparse, hashlib, json, math
from pathlib import Path
from typing import Any
ROOT=Path(__file__).resolve().parents[1]; REPORT=ROOT/"reports/dn30-tuning"; BASE=ROOT/"reports/dp1m30/flight/angle30"
SETS=("base","G","S"); SEEDS=(331,337); SIDES=("left","right"); RADIUS=.02; EXPECTED=201; DT=.01

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def canonical(o): return hashlib.sha256(json.dumps(o,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()
def trace_path(setting,seed,side,stage="train"):
 return BASE/f"s{seed}-{side}-r1.json" if setting=="base" else REPORT/stage/setting/"angle30"/f"s{seed}-{side}-r1.json"
def expected_config(setting): return {"base":(3.5,.1),"G":(7.,.1),"S":(3.5,.06)}[setting]
def load_trial(path,setting,seed,side):
 d=json.loads(path.read_text()); m=d["metadata"]; fs=d["frames"]; gain,speed=expected_config(setting)
 checks={"identity":d.get("seed")==seed and d.get("condition")==side and d.get("trial_id")==f"s{seed}-{side}-r1",
 "complete":d.get("status")=="duration_reached" and d["result"].get("complete") is True and len(fs)==EXPECTED and d["result"].get("recorded_frames")==EXPECTED,
 "geometry":(m.get("source_range_m")==.05 and m.get("threshold_m")==RADIUS and m.get("scoring_geometry","").startswith("3D center distance") and m.get("interpolation_dt_s")==.002 and (m.get("source_angle_deg")== (30. if side=="left" else -30.) if side!="blank" else m.get("source_angle_deg") is None and m.get("source_xyz_m") is None)),
 "seed_start":m.get("start_xyz_m")==[-.05,0.,1.4] and m.get("initial_yaw_rad")==0. and d.get("replicate")==1, "no_robot_or_forcing":m.get("robot")=="off" and m.get("forced_dn_spikes") is False,
 "decoder_config":m.get("decoder",{}).get("class")=="AntennaSteering" and m["decoder"].get("tau_s")==.1 and m["decoder"].get("gain")==gain and m["decoder"].get("limit_rad_s")==1.5,
 "speed_config":m.get("speed_m_s")==speed}
 frozen=json.loads((BASE/"s337-left-r1.json").read_text())["metadata"]
 checks["frozen_population"]=m.get("frozen_candidate_ids")==frozen["frozen_candidate_ids"] and m.get("frozen_candidate_order")==["DNb09","DNge125"] and m.get("frozen_manifest_sha256")==frozen["frozen_manifest_sha256"]
 c=0.; err=0.
 for f in fs:
  vals=f.get("dn_type_means",{}); L=sum(vals[t][0] for t in ("DNb09","DNge125")); R=sum(vals[t][1] for t in ("DNb09","DNge125")); raw=(L-R)/(L+R) if L+R else 0.; c+=DT/.11*(raw-c); cmd=max(-1.5,min(1.5,gain*c)); err=max(err,abs(cmd-f.get("command_rad_s",float("nan"))))
 checks["decoder_recurrence"]=err<1e-10
 pts=m["scoring_points_xyz_m"]; mins={s:float("inf") for s in ("left","right")}; enters={s:None for s in mins}
 for a,b in zip(fs,fs[1:]):
  for k in range(1,6):
   q=[a["xyz_m"][j]+(b["xyz_m"][j]-a["xyz_m"][j])*k/5 for j in range(3)]; t=a["t_s"]+DT*k/5
   for s in mins:
    dist=math.dist(q,pts[s]); mins[s]=min(mins[s],dist)
    if enters[s] is None and dist<=RADIUS: enters[s]=t
 checks["score_reproduction"]=all(abs(mins[s]-d["result"]["minimum_distance_m"][s])<1e-9 and enters[s]==d["result"]["entry_time_s_by_side"][s] for s in mins)
 target_first=False if side=="blank" else enters[side] is not None and (enters["right" if side=="left" else "left"] is None or enters[side]<enters["right" if side=="left" else "left"])
 checks["target_first_matches_stored"]=side=="blank" or d["result"].get("first_entry_side")== (side if target_first else ("right" if enters["right"] is not None else "left" if enters["left"] is not None else None))
 checks["finite_frames"]=all(math.isfinite(f["yaw_rad"]) and math.isfinite(f["command_rad_s"]) and all(math.isfinite(x) for x in f["xyz_m"]) for f in fs)
 measured=[math.dist(fs[i]["xyz_m"],fs[i-1]["xyz_m"])/DT for i in range(1,len(fs))]
 return {"path":path.relative_to(ROOT).as_posix(),"sha256":sha(path),"checks":checks,"valid":all(checks.values()),"minimum_distance_m":mins,"entry_time_s_by_side":enters,"target_first":None if side=="blank" else target_first,"status":d["status"],"metadata_speed_m_s":m.get("speed_m_s"),"decoder_gain":m["decoder"].get("gain"),"measured_mean_displacement_speed_m_s":sum(measured)/len(measured),"measured_speed_min_m_s":min(measured),"measured_speed_max_m_s":max(measured),"measured_speed_first_0_5s_m_s":sum(measured[:50])/min(50,len(measured))}
def summarize(records):
 out={}
 for setting,rs in records.items():
  vals=[r["minimum_distance_m"][r["side"]] for r in rs]; hits=sum(r["entry_time_s_by_side"][r["side"]] is not None and (r["entry_time_s_by_side"]["right" if r["side"]=="left" else "left"] is None or r["entry_time_s_by_side"][r["side"]]<r["entry_time_s_by_side"]["right" if r["side"]=="left" else "left"]) for r in rs)
  passes=sum(all(r["entry_time_s_by_side"][s] is not None and (r["entry_time_s_by_side"]["right" if s=="left" else "left"] is None or r["entry_time_s_by_side"][s]<r["entry_time_s_by_side"]["right" if s=="left" else "left"]) for s in SIDES) for r in rs)
  out[setting]={"complete_traces":len(rs),"both_side_seed_passes":passes,"target_first_entries_of_4":hits,"worst_target_minimum_distance_m":max(vals),"mean_target_minimum_distance_m":sum(vals)/len(vals),"odor_side_minimum_distances_m":vals}
 tie={"base":0,"G":1,"S":2}; ranking=sorted(SETS,key=lambda s:(-out[s]["both_side_seed_passes"],-out[s]["target_first_entries_of_4"],out[s]["worst_target_minimum_distance_m"],out[s]["mean_target_minimum_distance_m"],tie[s]))
 return out,ranking

def main():
 ap=argparse.ArgumentParser(); ap.add_argument("--freeze",action="store_true"); ap.add_argument("--audit",action="store_true"); a=ap.parse_args(); REPORT.mkdir(parents=True,exist_ok=True)
 if a.freeze:
  dest=REPORT/"selection.json"; lock=REPORT/"selection.sha256"
  if dest.exists() or lock.exists(): raise SystemExit("selection already exists; freeze is write-once")
  rec={s:[] for s in SETS}; inputs=[]
  refs=REPORT/"train/base/angle30/references.json"
  refdata=json.loads(refs.read_text(encoding="utf-8")); refmap={x["trial_id"]:x for x in refdata["trials"]}
  if len(refmap)!=4: raise SystemExit("baseline references index must contain exactly four traces")
  for setting in SETS:
   for seed in SEEDS:
    for side in SIDES:
     path=trace_path(setting,seed,side)
     if setting=="base":
      ref=refmap.get(f"s{seed}-{side}-r1")
      if not ref: raise SystemExit(f"missing baseline reference: s{seed}-{side}-r1")
      rp=path.resolve(); lp=(BASE/f"s{seed}-{side}-r1.log").resolve()
      if sha(rp)!=ref["json_sha256"] or sha(lp)!=ref["log_sha256"]: raise SystemExit(f"baseline reference hash/path mismatch: {rp}")
     r=load_trial(path,setting,seed,side); r.update(setting=setting,seed=seed,side=side); inputs.append(r)
     if r["valid"]:rec[setting].append(r)
  bad=[r for r in inputs if not r["valid"]]
  if len(inputs)!=12 or bad: print(json.dumps({"eligible":False,"expected":12,"observed":len(inputs),"invalid":bad},indent=2)); return 2
  metrics,ranking=summarize(rec); obj={"schema_version":1,"status":"frozen","selected_setting":ranking[0],"selection_rule":"both-side passing seeds descending; target entries/4 descending; worst target minimum distance ascending; mean target minimum distance ascending; tie order base,G,S","ranking":ranking,"settings":metrics,"inputs":[{"path":r["path"],"sha256":r["sha256"]} for r in inputs]}; obj["selection_sha256"]=canonical(obj)
  with dest.open("x",encoding="utf-8") as f:f.write(json.dumps(obj,indent=2)+"\n")
  with lock.open("x",encoding="ascii") as f:f.write(obj["selection_sha256"]+"\n")
  print(json.dumps(obj,indent=2)); return 0
 if a.audit:
  dest=REPORT/"selection.json"; lock=REPORT/"selection.sha256"
  if not dest.is_file() or not lock.is_file():raise SystemExit("selection lock absent")
  sel=json.loads(dest.read_text()); digest=canonical({k:v for k,v in sel.items() if k!="selection_sha256"})
  if sel.get("status")!="frozen" or sel.get("selection_sha256")!=digest or lock.read_text().strip()!=digest:raise SystemExit("selection integrity failure")
  rows=[]
  for seed in (347,349):
   for side in ("left","right","blank"):
    p=REPORT/"heldout"/sel["selected_setting"]/"angle30"/f"s{seed}-{side}-r1.json"; d=json.loads(p.read_text())
    if side!="blank":r=load_trial(p,sel["selected_setting"],seed,side)
    else:r=load_trial(p,sel["selected_setting"],seed,"blank"); r["target_first"]=None
    r.update(seed=seed,condition=side); rows.append(r)
  obj={"schema_version":1,"selection_sha256":digest,"selected_setting":sel["selected_setting"],"heldout_results":rows,"seed_joint_passes":{str(seed):all(next(r for r in rows if r["seed"]==seed and r["condition"]==s).get("target_first",False) for s in SIDES) for seed in (347,349)},"artifact_sha256":{r["path"]:r["sha256"] for r in rows}}
  (REPORT/"audit.json").write_text(json.dumps(obj,indent=2)+"\n",encoding="utf-8"); print(json.dumps(obj,indent=2)); return 0 if all(r["valid"] for r in rows) else 2
 ap.print_help(); return 0
if __name__=="__main__":raise SystemExit(main())

