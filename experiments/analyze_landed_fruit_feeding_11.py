"""Validate the high-rate pose replay and attribute left labrum gap changes."""
import argparse, csv, hashlib, json
from pathlib import Path
import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC11 = ROOT / "reports" / "landed-fruit-feeding-11"
_ap = argparse.ArgumentParser(description="Inputs are read from reports/landed-fruit-feeding-11 (and 09, 10); outputs, including the rewritten qpos_50us_event.csv, go to --out (default: the same folder, as before).")
_ap.add_argument("--out", type=Path, default=SRC11)
OUT = _ap.parse_args().out
ARM = "pose08_seed102_brain000_env000"
P11 = SRC11 / ARM
POUT = OUT / ARM
P10 = ROOT / "reports" / "landed-fruit-feeding-10" / ARM
P09 = ROOT / "reports" / "landed-fruit-feeding-09" / ARM
PHYS = 0.00005

def read(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))

def h(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def quat_euler(q):
    w,x,y,z = q
    R = np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                  [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                  [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])
    pitch = np.arcsin(np.clip(-R[2,0], -1, 1))
    return np.array([np.arctan2(R[2,1],R[2,2]), pitch,
                     np.arctan2(R[1,0],R[0,0])]) # roll,pitch,yaw; ZYX

def euler_quat(e):
    r,p,y = e; cr,sr=np.cos(r/2),np.sin(r/2); cp,sp=np.cos(p/2),np.sin(p/2); cy,sy=np.cos(y/2),np.sin(y/2)
    return np.array([cy*cp*cr+sy*sp*sr, cy*cp*sr-sy*sp*cr,
                     cy*sp*cr+sy*cp*sr, sy*cp*cr-cy*sp*sr])

class Gap:
    def __init__(self, model_path):
        self.m=mujoco.MjModel.from_binary_path(str(model_path)); self.d=mujoco.MjData(self.m)
        self.left=mujoco.mj_name2id(self.m,mujoco.mjtObj.mjOBJ_GEOM,"walker/labrum_left_lower_collision")
        self.right=mujoco.mj_name2id(self.m,mujoco.mjtObj.mjOBJ_GEOM,"walker/labrum_right_lower_collision")
        self.apple=mujoco.mj_name2id(self.m,mujoco.mjtObj.mjOBJ_GEOM,"giant_apple")
        self.thorax=mujoco.mj_name2id(self.m,mujoco.mjtObj.mjOBJ_BODY,"walker/thorax")
    def at(self, q, qvel=None, ctrl=None, time=0):
        self.d.qpos[:]=q
        if qvel is not None: self.d.qvel[:]=qvel
        if ctrl is not None: self.d.ctrl[:]=ctrl
        self.d.time=time
        mujoco.mj_forward(self.m,self.d)
        gl=mujoco.mj_geomDistance(self.m,self.d,self.left,self.apple,1e6,None)
        gr=mujoco.mj_geomDistance(self.m,self.d,self.right,self.apple,1e6,None)
        return float(gl),float(gr)

def main():
    files=("trajectory.csv","mouth_diagnostics.csv","joint_commands.csv","brain_input.csv","qpos_100hz.csv","contact_force_log.csv")
    parity={}
    for fn in files:
        a,b,c=(h(p/fn) for p in (P09,P10,P11))
        if a!=b or b!=c: raise RuntimeError(f"09/10/11 mismatch {fn}")
        parity[fn]={"09_sha256":a,"10_sha256":b,"11_sha256":c,"byte_identical":True}
    if h(P10/"physics_tick_log.csv")!=h(P11/"physics_tick_log.csv"):
        raise RuntimeError("11 physics tick replay differs from 10")
    parity["physics_tick_log.csv"]={"10_sha256":h(P10/"physics_tick_log.csv"),"11_sha256":h(P11/"physics_tick_log.csv"),"byte_identical":True}
    qrows=read(P11/"qpos_50us_event.csv")
    if len(qrows)!=200: raise RuntimeError(f"unexpected event qpos row count {len(qrows)}")
    physics={int(r["physics_tick_index"]):r for r in read(P11/"physics_tick_log.csv")}
    # Join collision pair fields by the exact physics tick; this preserves the
    # distinction between a broad-phase near-pair and solver-active compression.
    for r in qrows:
        p=physics[int(r["physics_tick_index"])]
        for key in ("left_distal_actual_contact","right_distal_actual_contact",
                    "left_distal_compressive_contact","right_distal_compressive_contact",
                    "left_distal_normal_solver_force","right_distal_normal_solver_force",
                    "mouth_solver_pairs_json","any_foot_apple_support","foot_contact_T1_left",
                    "foot_contact_T1_right","foot_contact_T2_left","foot_contact_T2_right",
                    "foot_contact_T3_left","foot_contact_T3_right","foot_contact_geom_names_json"):
            r[key]=p[key]
    POUT.mkdir(parents=True, exist_ok=True)
    with (POUT/"qpos_50us_event.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(qrows[0]));w.writeheader();w.writerows(qrows)
    g=Gap(SRC11/"model"/"landed_fly_apple.mjb")
    model_sha=h(SRC11/"model"/"landed_fly_apple.mjb")
    if model_sha!=h(ROOT/"reports"/"landed-fruit-feeding-10"/"model"/"landed_fly_apple.mjb"):
        raise RuntimeError("compiled MJB differs from 10")
    nq=g.m.nq
    if nq!=109: raise RuntimeError(f"nq mismatch {nq}")
    jid={mujoco.mj_id2name(g.m,mujoco.mjtObj.mjOBJ_JOINT,j):int(g.m.jnt_qposadr[j]) for j in range(g.m.njnt)}
    qnames={"head_abduct":"walker/head_abduct","head_twist":"walker/head_twist","head":"walker/head",
            "rostrum":"walker/rostrum","haustellum_abduct":"walker/haustellum_abduct",
            "haustellum":"walker/haustellum","labrum_left":"walker/labrum_left","labrum_right":"walker/labrum_right"}
    qi={k:jid[v] for k,v in qnames.items()}
    states=[]; maxerr=0.0
    for r in qrows:
        q=np.asarray(json.loads(r["full_qpos_json"])); v=np.asarray(json.loads(r["full_qvel_json"])); c=np.asarray(json.loads(r["ctrl_json"]))
        gl,gr=g.at(q,v,c,float(r["sim_time_s"]))
        err=max(abs(gl-float(r["left_distal_gap_cm"])),abs(gr-float(r["right_distal_gap_cm"])))
        maxerr=max(maxerr,err)
        states.append({"row":r,"q":q,"v":v,"ctrl":c,"left":gl,"right":gr})
    if maxerr>1e-12: raise RuntimeError(f"forward recompute gap mismatch {maxerr} cm")

    def closest(t): return min(range(len(states)),key=lambda i:abs(float(states[i]["row"]["elapsed_s"])-t))
    ids={"approach_start":closest(.29155),"contact_last":closest(.29755),"loss_next":closest(.29760),"resume":closest(.29840)}
    lo,hi=closest(.29760),closest(.29840)
    peak=max(range(lo,hi+1),key=lambda i:states[i]["left"])
    ids["positive_gap_peak_between_loss_and_resume"]=peak
    keyrows=[]
    for label,i in ids.items():
        s=states[i]; r=s["row"]; q=s["q"]
        g.at(q,s["v"],s["ctrl"],float(r["sim_time_s"]))
        R=np.array(g.d.xmat[g.thorax]).reshape(3,3)
        center=np.asarray(g.d.geom_xpos[g.apple]); thor=np.asarray(g.d.xpos[g.thorax]); normal=(thor-center)/np.linalg.norm(thor-center)
        fwd,side,up=R[:,0],R[:,1],R[:,2]
        keyrows.append({"event":label,"physics_tick_index":int(r["physics_tick_index"]),"sim_time_s":float(r["sim_time_s"]),
          "elapsed_s":float(r["elapsed_s"]),"left_distal_gap_cm":s["left"],"left_distal_gap_um":s["left"]*10000,
          "right_distal_gap_cm":s["right"],"right_distal_gap_um":s["right"]*10000,
          "left_actual_contact":r["left_distal_actual_contact"]=="True","right_actual_contact":r["right_distal_actual_contact"]=="True",
          "left_compressive":r["left_distal_compressive_contact"]=="True","right_compressive":r["right_distal_compressive_contact"]=="True",
          "left_normal_solver_force":float(r["left_distal_normal_solver_force"]),"extension_command":float(r["extension_command"]),
          "mouth_solver_pairs_json":r["mouth_solver_pairs_json"],
          "any_foot_support":r["any_foot_apple_support"]=="True",
          **{f"foot_{x}_support":r[f"foot_contact_{x}"]=="True" for x in ("T1_left","T1_right","T2_left","T2_right","T3_left","T3_right")},
          "foot_contact_geom_names_json":r["foot_contact_geom_names_json"],"thorax_xyz_cm":thor.tolist(),
          "thorax_surface_gap_cm":float(np.linalg.norm(thor-center)-float(g.m.geom_size[g.apple,0])),
          "thorax_pitch_vs_local_tangent_rad":float(np.arcsin(np.clip(np.dot(fwd,normal),-1,1))),
          "thorax_roll_vs_local_tangent_rad":float(np.arctan2(np.dot(side,normal),np.dot(up,normal))),
          "root_yaw_zyx_rad":float(quat_euler(q[3:7])[2]),
          **{f"{k}_qpos_rad":float(q[a]) for k,a in qi.items()}})
    keyby={x["event"]:x for x in keyrows}

    # Disjoint coordinate groups for leave-one-group-frozen counterfactuals.
    groups={"root_translation_qpos_0_2":[0,1,2],"root_rotation_quaternion_3_6":[3,4,5,6],
      "head_joints":[qi[x] for x in ("head_abduct","head_twist","head")],
      "rostrum":[qi["rostrum"]],"haustellum_abduct":[qi["haustellum_abduct"]],
      "haustellum":[qi["haustellum"]],"labrum_left":[qi["labrum_left"]],"labrum_right":[qi["labrum_right"]]}
    used=set(sum(groups.values(),[])); groups["other_remainder_joints"]=[i for i in range(7,nq) if i not in used]
    phases=[("approach", "approach_start","contact_last"),("compression_to_loss","contact_last","loss_next"),
            ("post_loss_to_positive_gap_peak","loss_next","positive_gap_peak_between_loss_and_resume"),
            ("peak_to_contact_resumption","positive_gap_peak_between_loss_and_resume","resume"),
            ("loss_to_resumption","loss_next","resume")]
    effects=[]; phase_summary=[]
    for phase,a,b in phases:
        A=states[ids[a]]; B=states[ids[b]]; qa=A["q"]; qb=B["q"]
        actual=B["left"]-A["left"]; contributions={}
        for name,indices in groups.items():
            qcf=qb.copy(); qcf[indices]=qa[indices]
            cf=g.at(qcf,B["v"],B["ctrl"],float(B["row"]["sim_time_s"]))[0]
            contributions[name]=B["left"]-cf
        residual=actual-sum(contributions.values())
        head_individual={}
        if phase in ("compression_to_loss","peak_to_contact_resumption"):
            for name in ("head_abduct","head_twist","head"):
                qcf=qb.copy(); qcf[qi[name]]=qa[qi[name]]
                head_individual[name]={"qpos_delta_rad":float(qb[qi[name]]-qa[qi[name]]),
                    "leave_one_dof_frozen_effect_um":(B["left"]-g.at(qcf,B["v"],B["ctrl"],float(B["row"]["sim_time_s"]))[0])*10000}
        # Separate root yaw from root tilt with ZYX yaw/pitch/roll decomposition.
        ea,eb=quat_euler(qa[3:7]),quat_euler(qb[3:7])
        q_yaw=qb.copy(); q_yaw[3:7]=euler_quat(np.array([eb[0],eb[1],ea[2]]))
        q_tilt=qb.copy(); q_tilt[3:7]=euler_quat(np.array([ea[0],ea[1],eb[2]]))
        yaw_effect=B["left"]-g.at(q_yaw,B["v"],B["ctrl"],float(B["row"]["sim_time_s"]))[0]
        tilt_effect=B["left"]-g.at(q_tilt,B["v"],B["ctrl"],float(B["row"]["sim_time_s"]))[0]
        dt=float(B["row"]["elapsed_s"])-float(A["row"]["elapsed_s"])
        rec={"phase":phase,"start_elapsed_s":float(A["row"]["elapsed_s"]),"end_elapsed_s":float(B["row"]["elapsed_s"]),
             "duration_s":dt,"gap_start_cm":A["left"],"gap_end_cm":B["left"],"gap_delta_um":actual*10000,
             "mean_gap_rate_um_s":actual*10000/dt if dt else 0,"root_yaw_change_rad":float(eb[2]-ea[2]),
             "root_pitch_change_rad":float(eb[1]-ea[1]),"root_roll_change_rad":float(eb[0]-ea[0]),
             "root_translation_delta_cm":(qb[:3]-qa[:3]).tolist(),
             "thorax_world_translation_delta_cm":(np.asarray(keyby[b]["thorax_xyz_cm"])-np.asarray(keyby[a]["thorax_xyz_cm"])).tolist(),
             "thorax_tangent_pitch_delta_rad":float(keyby[b]["thorax_pitch_vs_local_tangent_rad"]-keyby[a]["thorax_pitch_vs_local_tangent_rad"]),
             "thorax_tangent_roll_delta_rad":float(keyby[b]["thorax_roll_vs_local_tangent_rad"]-keyby[a]["thorax_roll_vs_local_tangent_rad"]),
             "head_joint_delta_rad":{k:float(qb[v]-qa[v]) for k,v in qi.items() if k in ("head_abduct","head_twist","head")},
             "mouth_joint_delta_rad":{k:float(qb[v]-qa[v]) for k,v in qi.items() if k not in ("head_abduct","head_twist","head")},
             "individual_head_joint_counterfactuals_um":head_individual,
             "root_yaw_frozen_effect_um":yaw_effect*10000,"root_tilt_frozen_effect_um":tilt_effect*10000,
             "additive_group_contributions_um":{k:v*10000 for k,v in contributions.items()},
             "nonadditive_residual_um":residual*10000}
        phase_summary.append(rec)
        for name,val in contributions.items(): effects.append({"phase":phase,"group":name,"gap_effect_um":val*10000})

    # Write event pose rows and phase decomposition.
    fields=list(keyrows[0])
    with (OUT/"key_event_poses.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(keyrows)
    with (OUT/"coordinate_gap_attribution.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=["phase","group","gap_effect_um"]);w.writeheader();w.writerows(effects)
    result={"status":"validated","canonical_arm":ARM,"source_state_sha256":json.loads((P11/"summary.json").read_text())["source_state_sha256"],
      "integrator_hash":json.loads((P11/"summary.json").read_text())["integrator_hash"],"model_mjb_sha256":model_sha,
      "replay_parity":parity,"event_qpos_rows":len(qrows),"event_window_elapsed_s":[float(qrows[0]["elapsed_s"]),float(qrows[-1]["elapsed_s"])],
      "forward_recomputed_distance_max_abs_error_cm":maxerr,"forward_recomputation":"mj_forward on exact saved qpos/qvel/control; no stepping or changes to live trajectory",
      "contact_pair_alignment":"Actual-contact and solver-force fields are joined by exact physics_tick_index from the byte-identical 50µs replay log; signed gap is measured on the same saved post-step qpos.",
      "key_events":keyrows,"phase_decomposition":phase_summary,
      "decomposition_method":"For each phase A->B, actual gap change is decomposed by leave-one-group-frozen counterfactuals: reset one disjoint qpos group in B to A, recompute with mj_forward, and subtract counterfactual gap from actual B gap. The residual is actual change minus sum of group effects; interactions are not uniquely assigned. Separate root yaw/tilt effects use ZYX Euler counterfactuals and are diagnostic, not additive with full root-rotation group.",
      "coordinate_groups_qpos_indices":groups,"units":{"gap":"MuJoCo native cm; converted to micrometres by ×10000","angles":"rad","root translation":"cm"}}
    (OUT/"attribution_summary.json").write_text(json.dumps(result,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    phase_by={x["phase"]:x for x in phase_summary}
    lines=["# Fruit-feeding 11: 50 µs pose and gap attribution", "",
      "## Replay and geometry validation", "",
      "The exact `pose08_seed102_brain000_env000` controller replay was run from the same saved pose, with the same brain/environment seeds and unchanged controller. The six control-level CSVs are byte-identical to both 09 and 10; the full 50 µs physics log and compiled MJB are byte-identical to 10. The event qpos file contains 200 post-step samples from 0.29155 to 0.30150 s elapsed, each with qpos, qvel, ctrl, bilateral distal clearances, and tick-aligned actual-contact/compression/force/pair fields.", "",
      f"Offline `mj_forward` recomputation on all saved qpos states reproduced both distal distances with maximum absolute error {maxerr:.3g} cm. This is a geometry check only: the counterfactuals do not step dynamics or modify the recorded trajectory.", "",
      "## Contact geometry", "",
      "The left lower labrum is the only distal side in contact; right lower labrum clearance stays about 128 µm. At 0.29755 s elapsed, left gap is -0.076350 µm with compressive force 0.056795 solver units. At 0.29760 s, gap is +0.019924 µm: a near-pair contact record remains, but `efc_address=-1`, force is zero, and it is not compressive. The gap peaks at +0.308932 µm at 0.29795 s; by 0.29840 s it is -0.098672 µm with compression resumed (force 0.033923 solver units). Extension command remains 1; T1-left and T2-left tarsal/claw support groups stay engaged through the sampled events.", "",
      "## Coordinate attribution", "",
      "For each phase, each disjoint coordinate group is frozen to its phase-start qpos while all other coordinates use the phase-end qpos. The resulting change in signed gap is the group's leave-one-group-frozen effect. Effects can interact; the explicit residual is actual gap change minus their sum. Root yaw and root tilt are separate ZYX Euler counterfactuals and are diagnostic only; they are not additive with the full root quaternion effect. Individual head DOF effects are nested one-at-a-time diagnostics, not additional additive terms.", "",
      "The final 6 ms approach (0.29155–0.29755 s) moved the left surface gap from -12.990 to -0.076 µm (+12.913 µm, mean +2.152 mm/s). The grouped counterfactual attributed +9.122 µm to root translation, +22.777 µm to root rotation, and -19.592 µm to head joints; residual was +0.301 µm. This is a selected local window, not the full earlier approach.", "",
      "At contact loss over 50 µs (0.29755–0.29760 s), the gap increased +0.096275 µm (mean +1.925 mm/s). Group effects were root translation +0.0671 µm, root rotation +0.1998 µm, head joints -0.1729 µm, with +0.000023 µm residual. Holding yaw at its start value changed the gap by +0.0211 µm; holding pitch/roll at their start values changed it by +0.1787 µm. In this local counterfactual, tilt dominates yaw, while head movement partly offsets the opening.", "",
      "From the positive-gap peak to compression resumption (0.29795–0.29840 s), the gap fell -0.407604 µm (mean -0.906 mm/s). Root translation and rotation effects were +0.512 and +1.574 µm; grouped head joints contributed -2.421 µm, with +0.00247 µm residual. The individual head counterfactuals were:", "",
      "| Model DOF | qpos change (rad) | Gap effect (µm) |", "|---|---:|---:|"]
    for name,v in phase_by["peak_to_contact_resumption"]["individual_head_joint_counterfactuals_um"].items():
        lines.append(f"| `{name}` | {v['qpos_delta_rad']:+.7f} | {v['leave_one_dof_frozen_effect_um']:+.3f} |")
    lines += ["", "The `head_twist` and `head` DOFs account for most of the closing effect in this nested analysis. Their labels and radians are reported as model coordinates; the attribution is a geometric counterfactual, not proof of biological intent or a causal intervention in the live controller.", "",
      "## Artifacts", "",
      "- `pose08_seed102_brain000_env000/qpos_50us_event.csv`: same-tick full qpos/qvel/control and bilateral geometry/contact rows.",
      "- `key_event_poses.csv`: exact event poses, thorax world coordinates and local tangent pitch/roll, joint angles and contact fields.",
      "- `coordinate_gap_attribution.csv` and `attribution_summary.json`: phase-level group effects, head DOF counterfactuals, residuals and parity evidence.",
      "- `model/landed_fly_apple.mjb`: compiled model used for recomputation.", ""]
    (OUT/"REPORT.md").write_text("\n".join(lines),encoding="utf-8")
    (OUT/"analysis_manifest.json").write_text(json.dumps({"canonical_arm":ARM,"source":"09 exact pose08 seed102, fresh brain0/env0 replay","qpos_sampling":"50 µs post-Physics.step at elapsed .29155–.30150s","qpos_schema":"full qpos/qvel/ctrl JSON plus tick-aligned bilateral distal clearance, actual contact, solver compression/force/pairs, extension and foot support","model":"model/landed_fly_apple.mjb","outputs":["REPORT.md","attribution_summary.json","coordinate_gap_attribution.csv","key_event_poses.csv","pose08_seed102_brain000_env000/qpos_50us_event.csv"],"control_physics_mutation":False},indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    print(json.dumps({"status":"validated","max_forward_gap_error_cm":maxerr,"event_rows":len(qrows),"phases":phase_summary},indent=2))

if __name__=="__main__": main()
