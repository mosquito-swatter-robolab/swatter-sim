"""Offline analysis of the observational FlyBody mouth-geometry pair."""
from __future__ import annotations

import csv, json, math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "bedroom-fruit-mouth-02"
R = (30.0 * 62.0 * 25.0) ** (1.0 / 3.0)
CENTER = (90.0, 85.0, R)
DISTAL = ("walker/labrum_left_lower_collision", "walker/labrum_right_lower_collision")

def read_csv(path: Path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))

def analyze_condition(condition: str, mujoco, model, geom_ids: dict[str, int], thorax_id: int) -> dict:
    folder=OUT/condition
    diag=read_csv(folder/"mouth_diagnostics.csv")
    trajectory=read_csv(folder/"trajectory.csv")
    qpos_rows=read_csv(folder/"qpos_100hz.csv")
    inventory=json.loads((folder/"mouth_geom_inventory.json").read_text(encoding="utf-8"))
    masks={item["geom_name"]:item for item in inventory["mouth_geoms"]}
    per_geom={name:[] for name in masks}
    for row in diag:
        gaps=json.loads(row["mouth_geom_surface_gaps_cm_json"])
        for name,value in gaps.items(): per_geom.setdefault(name,[]).append((float(value),float(row["sim_time_s"])))
    per_geom_min={}
    for name,samples in per_geom.items():
        value,time=min(samples,default=(math.inf,None))
        per_geom_min[name]={"minimum_signed_gap_cm":None if not math.isfinite(value) else value,
                            "time_s":time,"contype":masks[name]["contype"],
                            "conaffinity":masks[name]["conaffinity"],
                            "eligible_for_apple_contact_by_masks":masks[name]["eligible_for_apple_contact_by_masks"]}

    # Replay sparse full qpos against the exported, compiled-equivalent scene
    # to measure actual distal labrum locations and their normal projection.
    data=mujoco.MjData(model)
    replay=[]
    for row in qpos_rows:
        data.qpos[:] = json.loads(row["full_qpos_json"])
        mujoco.mj_forward(model,data)
        t=float(row["sim_time_s"])
        thorax=data.xpos[thorax_id].copy()
        radial=thorax-list(CENTER); norm=float(sum(v*v for v in radial)**0.5)
        normal=[v/norm for v in radial] if norm>1e-12 else [0.0,0.0,1.0]
        root=data.qpos[:3].copy()
        root_gap=float(sum((root[i]-CENTER[i])**2 for i in range(3))**0.5-R)
        thorax_gap=norm-R
        row_out={"sim_time_s":t,"root_surface_gap_cm":root_gap,"thorax_surface_gap_cm":thorax_gap,
                 "thorax_xyz_cm":thorax.tolist()}
        for side,name in (("left",DISTAL[0]),("right",DISTAL[1])):
            gid=geom_ids[name]
            point=data.geom_xpos[gid].copy()
            row_out[f"{side}_labrum_collision_geom_center_cm"]=point.tolist()
            row_out[f"{side}_labrum_center_reach_toward_fruit_normal_cm"]=-sum((point[i]-thorax[i])*normal[i] for i in range(3))
        replay.append(row_out)
    replay_path=folder/"tip_projection_100hz.csv"
    with replay_path.open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(replay[0]))
        w.writeheader()
        for row in replay: w.writerow({k:(json.dumps(v,separators=(",",":")) if isinstance(v,list) else v) for k,v in row.items()})

    ext_rows=[]
    for row in diag:
        states=json.loads(row["mouth_joint_command_actual_qpos_qvel_json"])
        command=max((abs(v["command"]) for v in states.values()),default=0.0)
        if command>1e-6: ext_rows.append(row)
    first_ext=float(ext_rows[0]["sim_time_s"]) if ext_rows else None
    max_ext_row=max(ext_rows,key=lambda r:float(r["proboscis_extension_command"]),default=None)
    come_row=next((r for r in diag if r["mode"]=="COME"),None)
    first_contact=next((r for r in trajectory if r["apple_contact_geom_pairs"]!="giant_apple:"),None)
    projection_rows=read_csv(folder/"tip_projection_100hz.csv")
    def context(row):
        if row is None:return None
        result={k:float(row[k]) for k in ("sim_time_s","root_surface_gap_cm","thorax_surface_gap_cm",
            "head_min_surface_gap_cm","proboscis_tip_surface_gap_cm","proboscis_tip_reach_toward_fruit_normal_cm",
            "thorax_pitch_vs_local_tangent_rad","proboscis_motor_rate_hz","proboscis_extension_command")}
        result["mouth_geom_surface_gaps_cm"] = json.loads(row["mouth_geom_surface_gaps_cm_json"])
        result["mouth_joint_command_actual_qpos_qvel"] = json.loads(row["mouth_joint_command_actual_qpos_qvel_json"])
        result["mouth_contact_pairs"] = json.loads(row["mouth_geom_contact_pairs_json"])
        nearest=min(projection_rows,key=lambda item:abs(float(item["sim_time_s"])-result["sim_time_s"]))
        result["closest_full_qpos_100hz_distal_projection"]={
            "sample_time_s":float(nearest["sim_time_s"]),
            "sample_time_offset_s":float(nearest["sim_time_s"])-result["sim_time_s"],
            "root_surface_gap_cm":float(nearest["root_surface_gap_cm"]),
            "thorax_surface_gap_cm":float(nearest["thorax_surface_gap_cm"]),
            "left_labrum_center_reach_toward_fruit_normal_cm":float(nearest["left_labrum_center_reach_toward_fruit_normal_cm"]),
            "right_labrum_center_reach_toward_fruit_normal_cm":float(nearest["right_labrum_center_reach_toward_fruit_normal_cm"]),
        }
        return result
    come_time=None if come_row is None else float(come_row["sim_time_s"])
    closest_mouth_row=min(diag,key=lambda r:float(r["proboscis_tip_surface_gap_cm"]))
    closest_collision_row=min(diag,key=lambda r:float(r["whole_body_min_surface_gap_cm"]))
    mouth_contacts=[]
    for row in diag:
        pairs=json.loads(row["mouth_geom_contact_pairs_json"])
        if pairs: mouth_contacts.append({"time_s":float(row["sim_time_s"]),"pairs":pairs})
    distal_summary={}
    for name in DISTAL:
        vals=per_geom.get(name,[])
        gap,t=min(vals,default=(math.inf,None))
        distal_summary[name]={"min_signed_gap_cm":None if not math.isfinite(gap) else gap,"min_time_s":t,
                              "collision_mask":masks.get(name)}
    max_ext_context=None
    if max_ext_row is not None:
        max_ext_context=context(max_ext_row)
        max_ext_context["mouth_joint_command_actual_qpos_qvel"] = json.loads(max_ext_row["mouth_joint_command_actual_qpos_qvel_json"])
    joint_timecourse=[]
    for target in (2.827,4.6192,4.7,5.0,6.0,6.9,7.9):
        selected=min(diag,key=lambda r:abs(float(r["sim_time_s"])-target))
        context_row=context(selected)
        if context_row is not None:
            context_row["requested_target_time_s"]=target
            joint_timecourse.append(context_row)
    result={
        "condition":condition,"simulated_duration_s":float(trajectory[-1]["sim_time_s"]),
        "trajectory_rows":len(trajectory),"diagnostic_control_tick_rows":len(diag),"qpos_100hz_rows":len(qpos_rows),
        "first_apple_contact_s":None if first_contact is None else float(first_contact["sim_time_s"]),
        "first_apple_contact_geom_pairs":[] if first_contact is None else first_contact["apple_contact_geom_pairs"],
        "first_proboscis_actuator_command_s":first_ext,"first_COME_mode_s":come_time,
        "first_mouth_geom_apple_contact":mouth_contacts[0] if mouth_contacts else None,
        "mouth_contact_count":len(mouth_contacts),
        "minimum_root_surface_gap_cm":min(float(r["root_surface_gap_cm"]) for r in diag),
        "minimum_thorax_surface_gap_cm":min(float(r["thorax_surface_gap_cm"]) for r in diag),
        "minimum_any_mouth_geom_gap_cm":min(float(v) for samples in per_geom.values() for v,_ in samples),
        "minimum_collision_enabled_mouth_geom_gap_cm":min(float(v) for name,samples in per_geom.items() if masks[name]["eligible_for_apple_contact_by_masks"] for v,_ in samples),
        "visual_mouth_geoms_minima":{n:v for n,v in per_geom_min.items() if not masks[n]["eligible_for_apple_contact_by_masks"]},
        "collision_mouth_geoms_minima":{n:v for n,v in per_geom_min.items() if masks[n]["eligible_for_apple_contact_by_masks"]},
        "distal_labrum_collision_geoms":distal_summary,
        "before_first_extension":context(next((r for r in diag if first_ext is not None and float(r["sim_time_s"])<first_ext),None)),
        "first_extension_context":context(ext_rows[0] if ext_rows else None),
        "first_COME_context":context(come_row),
        "closest_any_mouth_geometry_context":context(closest_mouth_row),
        "closest_whole_body_geometry_context":context(closest_collision_row),
        "maximum_extension_context":max_ext_context,
        "mouth_joint_and_surface_timecourse":joint_timecourse,
        "qpos_replay_tip_projection_file":"tip_projection_100hz.csv",
        "explanation_scope":"All values are observational; mouth geometry distances and contacts use compiled geom IDs. Distal labrum projections use replayed full qpos at 100Hz.",
    }
    (folder/"mouth_cause_analysis.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    return result

def main():
    import mujoco
    model_path=OUT/"model"/"bedroom_giant_apple.xml"
    model=mujoco.MjModel.from_xml_path(str(model_path))
    geom_ids={}
    for name in DISTAL:
        gid=int(mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_GEOM,name))
        if gid<0: raise RuntimeError(f"exported scene missing expected mouth collider {name}")
        geom_ids[name]=gid
    thorax_id=int(mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,"walker/thorax"))
    if thorax_id<0: raise RuntimeError("exported scene missing walker/thorax")
    paired={condition:analyze_condition(condition,mujoco,model,geom_ids,thorax_id) for condition in ("on","off")}
    # Native source video frame i is rendered at post-step sample index i*500;
    # qpos row i*10 is the corresponding 100Hz full-state record.
    for condition in ("on","off"):
        folder=OUT/condition
        with (folder/"frame_qpos_map.csv").open("w",encoding="utf-8",newline="") as f:
            w=csv.writer(f);w.writerow(["video_frame_index","control_trajectory_sample_index","qpos_100hz_row_index","sim_time_s"])
            qrows=read_csv(folder/"qpos_100hz.csv")
            for frame in range(81):
                sample=frame*10
                if sample < len(qrows):w.writerow([frame,frame*500,sample,qrows[sample]["sim_time_s"]])
    pair={"experiment":"bedroom-fruit-mouth-02","seed":0,"duration_requested_s":8.0,
          "on":paired["on"],"off":paired["off"],
          "initialization_match":{
              "on_time_s":json.loads((OUT/"on"/"initial_state.json").read_text(encoding="utf-8"))["time_s"],
              "off_time_s":json.loads((OUT/"off"/"initial_state.json").read_text(encoding="utf-8"))["time_s"],
              "initial_qpos_length":len(json.loads((OUT/"on"/"initial_state.json").read_text(encoding="utf-8"))["qpos"]),
              "initial_qvel_length":len(json.loads((OUT/"on"/"initial_state.json").read_text(encoding="utf-8"))["qvel"]),
              "max_absolute_initial_qpos_difference":max(abs(a-b) for a,b in zip(
                  json.loads((OUT/"on"/"initial_state.json").read_text(encoding="utf-8"))["qpos"],
                  json.loads((OUT/"off"/"initial_state.json").read_text(encoding="utf-8"))["qpos"])),
          },
          "model":{"xml":"model/bedroom_giant_apple.xml","mouth_geom_count":len(json.loads((OUT/"on"/"mouth_geom_inventory.json").read_text(encoding="utf-8"))["mouth_geoms"]),
                   "mouth_actuators":json.loads((OUT/"on"/"mouth_geom_inventory.json").read_text(encoding="utf-8"))["mouth_actuator_joint_map"]},
          "physical_or_behavior_changes":False}
    (OUT/"paired_mouth_cause_analysis.json").write_text(json.dumps(pair,indent=2),encoding="utf-8")
    print(json.dumps({c:{"duration_s":v["simulated_duration_s"],"first_contact_s":v["first_apple_contact_s"],
                         "first_extension_s":v["first_proboscis_actuator_command_s"],"come_s":v["first_COME_mode_s"],
                         "mouth_contacts":v["mouth_contact_count"],"distal_labrum_minima":v["distal_labrum_collision_geoms"]}
                      for c,v in paired.items()},indent=2))

if __name__=="__main__": main()
