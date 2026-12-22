"""Readout-only side-by-side ALPN+Kenyon versus frozen DN replay on archived ORN bins."""
from __future__ import annotations
import argparse, gc, hashlib, json, math, sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]; EXP=ROOT/"experiments"
if str(EXP) not in sys.path: sys.path.insert(0,str(EXP))
SRC=ROOT/"reports/dp1m30/flight/angle30"; OUT=ROOT/"reports/dn30-tuning/population-replay.json"
SEEDS=(331,337); CONDITIONS=("left","right","blank"); SIDES=("left","right"); DT=.01; N_BINS=45
DECODER={"tau_s":.1,"gain":3.5,"limit_rad_s":1.5}

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def metadata():
 import pandas as pd
 comp=ROOT/"reports/Drosophila_brain_model-main/Completeness_783.csv"
 ids=pd.read_csv(comp,index_col=0).index.astype(str).tolist()
 sidefile=ROOT/"reports/codex783-sides.csv.gz"
 frame=pd.read_csv(sidefile,dtype=str).set_index("root_id").reindex(ids).fillna("")
 classes=frame["class"].astype(str).tolist(); sides=frame["side"].astype(str).tolist()
 return ids,classes,sides,{"completeness_sha256":sha(comp),"side_annotations_sha256":sha(sidefile)}
def replay_one(seed,condition,ids,classes,sides,metadata_sha):
 import flywire783
 p=SRC/f"s{seed}-{condition}-r1.json"; old=json.loads(p.read_text(encoding="utf-8")); orig=old["frames"]
 bins=[f for f in orig if 0<float(f["t_s"])<=N_BINS*DT+1e-10]
 if len(bins)!=N_BINS: raise ValueError(f"{p}: expected {N_BINS} input bins, got {len(bins)}")
 rates=[f["rates_applied_hz_lr"] for f in bins]
 alpn={s:np.asarray([i for i,(c,z) in enumerate(zip(classes,sides)) if c=="ALPN" and z==s],dtype=int) for s in SIDES}
 kc={s:np.asarray([i for i,(c,z) in enumerate(zip(classes,sides)) if c=="Kenyon_Cell" and z==s],dtype=int) for s in SIDES}
 if any(not len(x) for x in (*alpn.values(),*kc.values())): raise ValueError("missing bilateral public population membership")
 chosen=old["metadata"]["frozen_candidate_ids"]; type_order=old["metadata"]["frozen_candidate_order"]
 id_ix={str(x):i for i,x in enumerate(ids)}
 dn={s:np.asarray([id_ix[rid] for typ in type_order for rid in chosen[typ][s]],dtype=int) for s in SIDES}
 np.random.seed(seed); brain=flywire783.Brain(str(ROOT),seed,orn_types=tuple(old["metadata"]["orn_types_recorded"]))
 if len(brain.monitor.count)!=len(ids): raise RuntimeError("brain model/annotation root ID order mismatch")
 indices={"alpn":alpn,"kenyon_cell":kc,"dn":dn}; series={k:{s:[] for s in SIDES} for k in indices}; dp={s:[] for s in SIDES}; dn_type={t:{s:[] for s in SIDES} for t in type_order}
 try:
  for pair in rates:
   before=np.asarray(brain.monitor.count,dtype=np.int64).copy(); brain.step(float(pair[0]),float(pair[1]),ms=10,read_orn=True)
   delta=np.asarray(brain.monitor.count,dtype=np.int64)-before
   for group,by_side in indices.items():
    for side in SIDES: by=by_side[side]; series[group][side].append(float(delta[by].sum()/len(by)))
   dp_ix=brain.type_indices["DP1m_adPN"]
   for side in SIDES:
    ix=dp_ix[brain.sides[dp_ix]==side]; dp[side].append(float(delta[ix].mean()))
   for t in type_order:
    ix=np.asarray([id_ix[rid] for rid in chosen[t]["left"]+chosen[t]["right"]],dtype=int)
    for side in SIDES:
     sx=np.asarray([id_ix[rid] for rid in chosen[t][side]],dtype=int); dn_type[t][side].append(float(delta[sx].mean()))
  checks={}
  for side in SIDES:
   ix=SIDES.index(side); checks[f"DP1m_adPN_{side}"]={"equal":dp[side]==[float(f["pn_type_means"]["DP1m_adPN"][ix]) for f in orig[1:N_BINS+1]],"mismatch_bins":sum(a!=float(f["pn_type_means"]["DP1m_adPN"][ix]) for a,f in zip(dp[side],orig[1:N_BINS+1]))}
   for t in type_order:
    vals=[float(f["dn_type_means"][t][ix]) for f in orig[1:N_BINS+1]]; checks[f"{t}_{side}"]={"equal":dn_type[t][side]==vals,"mismatch_bins":sum(a!=b for a,b in zip(dn_type[t][side],vals))}
  return {"seed":seed,"condition":condition,"source":{"path":p.relative_to(ROOT).as_posix(),"sha256":sha(p)},"input_bins":N_BINS,"time_s":[float(f["t_s"]) for f in bins],"rates_applied_hz_lr":rates,"membership_counts":{"ALPN":{s:int(len(alpn[s])) for s in SIDES},"Kenyon_Cell":{s:int(len(kc[s])) for s in SIDES},"DN_selected":{t:{s:int(len(chosen[t][s])) for s in SIDES} for t in type_order},"DP1m_adPN":{s:int(np.sum(brain.sides[brain.type_indices["DP1m_adPN"]]==s)) for s in SIDES},"source_annotations_sha256":metadata_sha,"missing_class_side_rows_after_reindex":int(sum(not c or not z for c,z in zip(classes,sides))),"v783_root_order_count":len(ids)},"mean_spikes_per_cell_per_10ms":{"alpn":series["alpn"],"kenyon_cell":series["kenyon_cell"],"dn":series["dn"],"dp1m_adPN":dp,"dn_by_type":dn_type},"historical_match":{"all_bins_exact":all(x["equal"] for x in checks.values()),"checks":checks}}
 finally:
  # Avoid retaining Brian network state between six independently seeded replays.
  del brain; gc.collect()
def decode(left,right):
 c=0.; out=[]
 for l,r in zip(left,right):
  raw=(l-r)/(l+r) if l+r>0 else 0.; c+=DT/(DECODER["tau_s"]+DT)*(raw-c); out.append(max(-DECODER["limit_rad_s"],min(DECODER["limit_rad_s"],DECODER["gain"]*c)))
 return out
def main():
 ap=argparse.ArgumentParser(); ap.add_argument("--run",action="store_true"); a=ap.parse_args()
 if not a.run: ap.error("pass --run after confirming training queue has completed")
 ids,classes,sides,msha=metadata(); rows=[]
 for seed in SEEDS:
  for cond in CONDITIONS:
   checkpoint=ROOT/"reports/dn30-tuning/population-replay-runs"/f"s{seed}-{cond}.json"
   if checkpoint.exists(): row=json.loads(checkpoint.read_text(encoding="utf-8"))
   else:
    row=replay_one(seed,cond,ids,classes,sides,msha)
    checkpoint.parent.mkdir(parents=True,exist_ok=True); checkpoint.write_text(json.dumps(row,indent=2,allow_nan=False)+"\n",encoding="utf-8")
   rows.append(row)
 outputs=[]
 for row in rows:
  gs={"public_alpn_kenyon":{s:[(row["membership_counts"]["ALPN"][s]*a+row["membership_counts"]["Kenyon_Cell"][s]*b)/(row["membership_counts"]["ALPN"][s]+row["membership_counts"]["Kenyon_Cell"][s]) for a,b in zip(row["mean_spikes_per_cell_per_10ms"]["alpn"][s],row["mean_spikes_per_cell_per_10ms"]["kenyon_cell"][s])] for s in SIDES},"selected_dn":row["mean_spikes_per_cell_per_10ms"]["dn"]}
  entry={"seed":row["seed"],"condition":row["condition"],"source_sha256":row["source"]["sha256"],"historical_match_all_bins_exact":row["historical_match"]["all_bins_exact"],"readouts":{}}
  for name,vals in gs.items():
   cmd=decode(vals["left"],vals["right"]); entry["readouts"][name]={"integrated_command_rad_at_0_30s":sum(cmd[:30])*DT,"integrated_command_rad_at_0_45s":sum(cmd[:45])*DT,"command_rad_s_first_45_bins":cmd}
   if name=="selected_dn":
    source=json.loads((SRC/f"s{row['seed']}-{row['condition']}-r1.json").read_text())
    stored=[float(f["command_rad_s"]) for f in source["frames"][1:46]]
    entry["readouts"][name]["stored_command_integral_rad_at_0_30s"]=sum(stored[:30])*DT
    entry["readouts"][name]["stored_command_integral_rad_at_0_45s"]=sum(stored[:45])*DT
    entry["readouts"][name]["replayed_vs_stored_max_abs_command_error_rad_s"]=max(abs(a-b) for a,b in zip(cmd,stored))
    entry["readouts"][name]["replayed_vs_stored_integral_error_rad_at_0_30s"]=sum(cmd[:30])*DT-sum(stored[:30])*DT
    entry["readouts"][name]["replayed_vs_stored_integral_error_rad_at_0_45s"]=sum(cmd[:45])*DT-sum(stored[:45])*DT
  outputs.append(entry)
 # Specific direction and blank comparisons, using the full 30/45s metrics in each row.
 summary={}
 for seed in SEEDS:
  summary[str(seed)]={}
  for readout in ("public_alpn_kenyon","selected_dn"):
   vals={r["condition"]:r["readouts"][readout] for r in outputs if r["seed"]==seed}
   summary[str(seed)][readout]={"left_0_30_rad":vals["left"]["integrated_command_rad_at_0_30s"],"right_0_30_rad":vals["right"]["integrated_command_rad_at_0_30s"],"blank_0_30_rad":vals["blank"]["integrated_command_rad_at_0_30s"],"left_0_45_rad":vals["left"]["integrated_command_rad_at_0_45s"],"right_0_45_rad":vals["right"]["integrated_command_rad_at_0_45s"],"blank_0_45_rad":vals["blank"]["integrated_command_rad_at_0_45s"]}
 obj={"schema_version":1,"status":"completed" if all(r["historical_match"]["all_bins_exact"] for r in rows) else "baseline_mismatch","scope":"Offline readout-only replay of actual archived ORN bins. No new flight, Flybody, public calibration, or forced DN activity.","comparison":{"public_group":"ALPN + Kenyon_Cell, all bilateral members from local FlyWire v783 codex783-sides class annotations reindexed to exact Completeness_783 root order; per-side union mean spikes each bin = (n_ALPN*mean_ALPN+n_KC*mean_KC)/(n_ALPN+n_KC). Membership is v783, not MaleCNS.","selected_group":"selected DNb09 and DNge125 per-cell means summed by side from the same simulated Brain bins.","dp1m_verification":"Bilateral DP1m_adPN means and four selected DN cell means are required to exactly match the archived DP1m30 0.45s bins on every seed-condition run.","decoder":DECODER|{"formula":"For each 10ms bin: raw=(L-R)/(L+R), zero if denominator zero; contrast_t=contrast_(t-1)+dt/(tau+dt)*(raw-contrast_(t-1)); cmd=clip(gain*contrast_t,-limit,+limit); integral sums bins at 0.01..0.30s (30 bins) or 0.01..0.45s (45 bins), excluding the t=0 initialization."},"limitation":"Same decoder is used to isolate readout amplitude; this does not transfer public calibration, gain 200, closed-loop behavior, or claim equivalence to the public ALPN+KC controller."},"membership_counts":rows[0]["membership_counts"],"source_metadata":{"v783_completeness_root_order":"reports/Drosophila_brain_model-main/Completeness_783.csv","v783_sides_and_class":"reports/codex783-sides.csv.gz","MaleCNS_ALPN_count":686,"MaleCNS_Kenyon_Cell_count":4064,"annotation_sha256":msha,"upstream_MaleCNS_4750_cell_count_is_reference_only":True},"summary":summary,"runs":rows,"integrals":outputs}
 OUT.parent.mkdir(parents=True,exist_ok=True); OUT.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n",encoding="utf-8"); print(json.dumps({"status":obj["status"],"summary":summary,"membership_counts":obj["membership_counts"]},indent=2)); return 0 if obj["status"]=="completed" else 2
if __name__=="__main__":raise SystemExit(main())
