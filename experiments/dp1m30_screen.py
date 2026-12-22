"""Replay the six archived 30-degree trials and freeze DP1m-linked DN candidates."""
from __future__ import annotations

import argparse, hashlib, itertools, json, math, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments"
if str(EXP) not in sys.path: sys.path.insert(0, str(EXP))
OUT = ROOT / "reports" / "dp1m30" / "screen"
TRACES = ROOT / "reports" / "near-field-validation" / "dn" / "angle30"
SIDES = ("left", "right")
CONDITIONS = ("left", "right", "blank")
SEEDS = (311, 313)
ORN_TYPES = ("ORN_DM1", "ORN_DM4", "ORN_DP1m", "ORN_DM2", "ORN_VA2", "ORN_VM2")
DP_TYPE = "DP1m_adPN"

def sha_file(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def sha_json(v): return hashlib.sha256(json.dumps(v, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
def atomic(p, v):
    p.parent.mkdir(parents=True, exist_ok=True); tmp=p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(v, indent=2, allow_nan=False)+'\n', encoding='utf-8'); tmp.replace(p)

def replay(seed, condition):
    import flywire783
    src = TRACES / f"s{seed}-{condition}-r1.json"
    old = json.loads(src.read_text(encoding="utf-8")); frames=old["frames"]
    bins=[f for f in frames if 0 < float(f["t_s"]) <= .30000001]
    if len(bins)!=30: raise ValueError(f"{src}: expected 30 bins, got {len(bins)}")
    rates=[f["rates_applied_hz_lr"] for f in bins]
    np.random.seed(seed)
    brain=flywire783.Brain(str(ROOT), seed, orn_types=ORN_TYPES)
    # Flybody's constructor uses an explicit RandomState(7), so it does not consume
    # NumPy's global stream. The neural replay therefore needs no physics instance.
    types=brain.type_indices; sides=brain.sides
    # Build indices from connectome annotations: Brain intentionally tracks only a
    # small set of primary types, not the full descending population.
    ids, ty, sd, cls = _metadata()
    grouped={}
    for i,(t,s,c) in enumerate(zip(ty,sd,cls)):
        if t and s in SIDES and c.lower()=="descending": grouped.setdefault(t,{"left":[],"right":[]})[s].append(i)
    all_type_indices={t:np.asarray(v["left"]+v["right"],dtype=int) for t,v in grouped.items()}
    dn_types=sorted(t for t,ix in all_type_indices.items() if any(sd[i]=="left" for i in ix) and any(sd[i]=="right" for i in ix))
    cell_ids={t:{s:[ids[int(i)] for i in all_type_indices[t] if sd[i]==s] for s in SIDES} for t in dn_types}
    dp_ix=np.asarray([i for i,(t,s) in enumerate(zip(ty,sd)) if t==DP_TYPE and s in SIDES],dtype=int)
    if not all(any(sd[i]==s for i in dp_ix) for s in SIDES): raise ValueError("expected bilateral DP1m_adPN")
    dn_indices=np.concatenate([all_type_indices[t] for t in dn_types]) if dn_types else np.array([],int)
    per_cell={str(ids[int(i)]):[] for i in dn_indices}
    by_type={t:[] for t in dn_types}; dp_cells={s:[] for s in SIDES}
    for pair in rates:
        before=np.asarray(brain.monitor.count,dtype=np.int64).copy()
        brain.step(float(pair[0]),float(pair[1]),ms=10)
        delta=np.asarray(brain.monitor.count,dtype=np.int64)-before
        for i in dn_indices: per_cell[str(ids[int(i)])].append(int(delta[i]))
        for t in dn_types: by_type[t].append([float(np.mean(delta[[i for i in all_type_indices[t] if sd[i]==s]])) for s in SIDES])
        for j,s in enumerate(SIDES): dp_cells[s].append(float(np.mean(delta[[i for i in dp_ix if sd[i]==s]])))
    # Compare historical model output against the first 30 recorded bins.
    checks={}
    old_dp=old["frames"][1:31]
    for side in SIDES:
        prev=[float(f.get("pn_type_means",{}).get(DP_TYPE,[0,0])[SIDES.index(side)]) for f in old_dp]
        checks[f"DP1m_adPN_{side}"]={"equal":np.allclose(prev,dp_cells[side],rtol=0,atol=0),"mismatch_bins":sum(a!=b for a,b in zip(prev,dp_cells[side])),"old_sum":sum(prev),"replay_sum":sum(dp_cells[side])}
    prior_names=old.get("metadata",{}).get("frozen_candidate_order",[])
    for name in prior_names:
        if name in by_type:
            for side in SIDES:
                ix=[i for i in all_type_indices[name] if sd[i]==side]
                prior=[float(f.get("dn_type_means",{}).get(name,[0,0])[SIDES.index(side)]) for f in old_dp]
                current=[x[SIDES.index(side)] for x in by_type[name]]
                checks[f"prior_{name}_{side}"]={"equal":prior==current,"mismatch_bins":sum(a!=b for a,b in zip(prior,current)),"old_sum":sum(prior),"replay_sum":sum(current)}
    result={"seed":seed,"condition":condition,"source_trace":{"path":str(src.relative_to(ROOT)).replace('\\','/'),"sha256":sha_file(src)},
      "rates_applied_hz_lr":rates,"time_s":[float(f["t_s"]) for f in bins],"per_cell_spikes":per_cell,"cell_ids_by_type_side":cell_ids,
      "dn_type_means_spikes_per_bin_lr":by_type,"dp1m_adPN_per_cell_spikes":dp_cells,"historical_comparison":checks,
      "baseline_consistency":all(check["equal"] for check in checks.values()),"deviations":[k for k,v in checks.items() if not v["equal"]]}
    atomic(OUT/"replay"/f"s{seed}-{condition}.json",result)
    return result

def _metadata():
    import pandas as pd
    ids=pd.read_csv(ROOT/"reports"/"Drosophila_brain_model-main"/"Completeness_783.csv",index_col=0).index.astype(str).tolist()
    ty=pd.read_csv(ROOT/"reports"/"codex783-types.csv.gz",dtype=str).set_index("root_id")["primary_type"].reindex(ids).fillna("").tolist()
    frame=pd.read_csv(ROOT/"reports"/"codex783-sides.csv.gz",dtype=str).set_index("root_id").reindex(ids).fillna("")
    return ids,ty,frame["side"].tolist(),frame["super_class"].tolist()
def select(replays):
    anatomy_path=OUT/"anatomy.json"
    if not anatomy_path.exists(): raise FileNotFoundError(f"waiting for anatomy worker output: {anatomy_path}")
    anatomy=json.loads(anatomy_path.read_text(encoding="utf-8")); eligible=anatomy.get("eligible_types",[])
    if isinstance(eligible,dict): eligible=[dict(type=k,**v) for k,v in eligible.items()]
    sources={(r["seed"],r["condition"]):r for r in replays}
    from antenna_steering import AntennaSteering
    rows=[]
    for item in eligible:
        if isinstance(item,str): name=item; item={"type":name}
        name=item.get("type",item.get("primary_type")); cells=item.get("ids",item.get("root_ids",{}))
        if not cells and ("left_cells" in item or "right_cells" in item):
            cells={s:[c.get("root_id") if isinstance(c,dict) else c for c in item.get(f"{s}_cells",[])] for s in SIDES}
        if not name or not isinstance(cells,dict) or not all(cells.get(s) for s in SIDES): continue
        functional_ids={s:list(map(str,sources[(SEEDS[0],CONDITIONS[0])]["cell_ids_by_type_side"].get(name,{}).get(s,[]))) for s in SIDES}
        if not all(functional_ids[s] for s in SIDES): raise ValueError(f"type {name} lacks functional bilateral replay indices")
        for replay in replays:
            observed=replay["cell_ids_by_type_side"].get(name,{})
            if any(set(map(str,observed.get(s,[])))!=set(functional_ids[s]) for s in SIDES):
                raise ValueError(f"functional IDs drift for {name} in replay {replay['seed']}/{replay['condition']}")
        sums={}
        for seed in SEEDS:
            sums[seed]={}
            for cond in CONDITIONS:
                replay=sources[(seed,cond)]; vals=replay["dn_type_means_spikes_per_bin_lr"].get(name)
                if vals is None: raise ValueError(f"anatomy type {name} absent from replay")
                if len(vals)!=30 or any(len(row)!=2 for row in vals): raise ValueError(f"{name}/{seed}/{cond} missing 30x2 replay bins")
                sums[seed][cond]=[[float(row[0]),float(row[1])] for row in vals]
        rows.append({"type":name,"ids":functional_ids,"raw_type_spike_totals":sums,"path_evidence":item.get("paths",item.get("path_evidence"))})
    # Score all single types and unordered pairs with equal weighting of each
    # type's per-cell mean, then apply the exact decoder recurrence and integral.
    by_name={x["type"]:x for x in rows}; scored=[]
    for combo in itertools.chain(((n,) for n in by_name),itertools.combinations(by_name,2)):
        members=[by_name[n] for n in combo]; commands={}; blanks={}; raw_signs={}; margins=[]; passes=True
        for seed in SEEDS:
            commands[str(seed)]={}; blanks[str(seed)]={}; raw_signs[str(seed)]={}
            for cond in CONDITIONS:
                mat=np.mean([m["raw_type_spike_totals"][seed][cond] for m in members],axis=0)
                raw_signs[str(seed)][cond]=float(sum(x[0]-x[1] for x in mat))
                dec=AntennaSteering(); seq=[]
                for l,r in mat: seq.append(float(dec.step([l],[r],1.,.01)))
                integrated=float(sum(seq)*.01)
                if cond=="blank": blanks[str(seed)]=integrated
                else: commands[str(seed)][cond]=integrated
            left,right=commands[str(seed)]["left"],commands[str(seed)]["right"]
            margins.append(min(left,-right)); passes &= raw_signs[str(seed)]["left"]>0 and raw_signs[str(seed)]["right"]<0 and left>0 and right<0 and blanks[str(seed)]>right and blanks[str(seed)]<left
        scored.append({"types":list(combo),"ids":{n:by_name[n]["ids"] for n in combo},"raw_lr_total_differences":raw_signs,"commands_rad_s_s_integral":commands,"blank_integral_rad_s_s":blanks,"qualifies":bool(passes),"rank_margin_rad_s_s":min(margins)})
    ranked=sorted((x for x in scored if x["qualifies"]),key=lambda x:(-x["rank_margin_rad_s_s"],len(x["types"]),"+".join(x["types"])))
    selected=ranked[:1]
    score_path=OUT/"candidate-scores.jsonl"
    score_path.write_text("".join(json.dumps(x,separators=(",",":"),allow_nan=False)+"\n" for x in scored),encoding="utf-8")
    body={"status":"frozen" if selected else "no_candidate","experiment":"dp1m30","selection_rule":"pre-registered 30-degree strict raw L-R count and integrated AntennaSteering command signs in both seeds, blank integral strictly between left/right integrals, rank by largest worst-seed signed integrated-command margin then fewer types then names; per-cell mean counts per type; tau=.1,gain=3.5,limit=1.5",
      "selected_types":selected[0]["types"] if selected else [],"selected_ids":selected[0]["ids"] if selected else {},"selected_path_evidence":{n:by_name[n]["path_evidence"] for n in (selected[0]["types"] if selected else [])},"decoder":{"tau_s":.1,"gain":3.5,"limit_rad_s":1.5},"ranked_candidates":ranked[:20],
      "eligible_type_count":len(eligible),"scored_candidate_count":len(scored),"score_file":{"path":str(score_path.relative_to(ROOT)).replace('\\','/'),"sha256":sha_file(score_path)},"inputs":{"anatomy":{"path":str(anatomy_path.relative_to(ROOT)).replace('\\','/'),"sha256":sha_file(anatomy_path)},"replays":{f"s{r['seed']}-{r['condition']}":r["source_trace"]["sha256"] for r in replays}},"manifest_sha256":None}
    expected=len(eligible)*(len(eligible)+1)//2
    if len(scored)!=expected or len({tuple(x["types"]) for x in scored})!=expected: raise RuntimeError(f"candidate count mismatch: {len(scored)} != {expected}")
    body["expected_candidate_count"]=expected
    if not all(r["baseline_consistency"] for r in replays):
        body["status"]="baseline_mismatch"; body["selection_rule"]+="; selection withheld because replay baseline deviated"
        selected=[]; body["selected_types"]=[]; body["selected_ids"]={}
    body["manifest_sha256"]=sha_json({k:v for k,v in body.items() if k!="manifest_sha256"}); atomic(OUT/"frozen-selection.json",body)
    return body

def main():
    p=argparse.ArgumentParser(); p.add_argument("--replay-only",action="store_true"); p.add_argument("--select-only",action="store_true"); p.add_argument("--seed",type=int,choices=SEEDS); p.add_argument("--condition",choices=CONDITIONS); a=p.parse_args()
    if a.select_only:
        replays=[json.loads((OUT/"replay"/f"s{s}-{c}.json").read_text(encoding="utf-8")) for s in SEEDS for c in CONDITIONS]
        print(json.dumps(select(replays),indent=2)); return
    if bool(a.seed)!=bool(a.condition): p.error("--seed and --condition must be supplied together")
    if a.seed is not None:
        replays=[replay(a.seed,a.condition)]
    else:
        replays=[replay(s,c) for s in SEEDS for c in CONDITIONS]
    atomic(OUT/"replay-summary.json",{"status":"completed","replay_count":len(replays),"all_baseline_consistent":all(r["baseline_consistency"] for r in replays),"results":[{"seed":r["seed"],"condition":r["condition"],"baseline_consistency":r["baseline_consistency"],"deviations":r["deviations"]} for r in replays]})
    if not a.replay_only and a.seed is None:
        print(json.dumps(select(replays),indent=2))
if __name__=="__main__": main()
