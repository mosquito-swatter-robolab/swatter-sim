"""Raw-log diagnostics for mosquito wingbeat-08 open/closed/calibration trials."""
from __future__ import annotations
import csv, json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"reports/mosquito-wingbeat-08"
RUNS=[(str(p.parent.relative_to(OUT)).replace("\\", "/"),p.parent) for p in sorted(OUT.rglob("active/trajectory.csv"))] if OUT.exists() else []
TAPE=ROOT/"reports/dn30-tuning/heldout/base/angle30/s347-blank-r1.json"
HOLD=.01

def canonical_gate(label, run_dir):
    summary_path=run_dir/"summary.json"
    if not summary_path.is_file(): return False, "missing summary.json"
    summary=json.loads(summary_path.read_text(encoding="utf-8"))
    prob=summary.get("proboscis_mass_change",{})
    mass_cfg=summary.get("pitch_feedback",{})
    wings=summary.get("morphology",{}).get("compiled_wing_masses_fixed_kg",{})
    # Producer versions have placed the compiled mass in one of two summary groups.
    if not wings:
        for value in summary.values():
            if isinstance(value,dict) and "compiled_wing_masses_fixed_kg" in value:
                wings=value["compiled_wing_masses_fixed_kg"]; break
    raw=prob.get("raw_geom_mass_kg_used")
    wing_l=wings.get("L") if isinstance(wings,dict) else None
    checks={"proboscis_mass_flag":prob.get("flag_enabled") is True,
            "raw_geom_mass":raw is not None and abs(float(raw)-5e-9)<=1e-18,
            "compiled_wing_mass_L":wing_l is not None and abs(float(wing_l)-1.8996138996e-8)<=1e-17,
            "legacy_pitch_sensor":mass_cfg.get("elevation_sensor_mode")=="legacy"}
    failed=[key for key,ok in checks.items() if not ok]
    return not failed, ("passed final configuration gate" if not failed else "failed: " + ", ".join(failed))

def read(path):
    # Stream numeric columns to avoid retaining hundreds of thousands of row dicts.
    with path.open(newline="",encoding="utf-8-sig") as f:
        reader=csv.DictReader(f)
        columns={key:[] for key in (reader.fieldnames or [])}
        if not columns: raise ValueError(f"{path} has no CSV header")
        for row in reader:
            for key,values in columns.items(): values.append(float(row[key]))
    return {key:np.asarray(values,dtype=float) for key,values in columns.items()}

def quat_axes(d):
    w,x,y,z=(d[f"q_{k}"] for k in "wxyz")
    bx=np.column_stack((1-2*(y*y+z*z),2*(x*y+w*z),2*(x*z-w*y)))
    by=np.column_stack((2*(x*y-w*z),1-2*(x*x+z*z),2*(y*z+w*x)))
    yaw=np.unwrap(np.arctan2(bx[:,1],bx[:,0]))
    elevation=np.arctan2(bx[:,2],np.hypot(bx[:,0],bx[:,1]))
    # ZYX roll; report timestamped progression to distinguish bank from heading.
    roll=np.unwrap(np.arctan2(2*(w*x+y*z),1-2*(x*x+y*y)))
    euler_pitch=np.arcsin(np.clip(2*(w*y-z*x),-1,1))
    return yaw,elevation,roll,euler_pitch

def analyze(label,d,tr,tq,commands):
    t=tr["time_s"]; yaw,elev,roll,ep=quat_axes(tr); dt=tq["dt_s"]
    # Integrate the 200 command bins, then interpolate the cumulative angle at
    # the actual trajectory timestamps (not at integer command indices).
    target_times=np.arange(len(commands)+1)*HOLD
    target_curve=np.r_[0.,np.cumsum(commands)*HOLD]
    target=np.interp(t-t[0],target_times,target_curve,left=0.,right=float(target_curve[-1]))
    target-=target[0]
    heading=np.rad2deg(yaw-yaw[0]); target_deg=np.rad2deg(target); error=heading-target_deg
    c=np.flatnonzero(tr["contact"]>.5); contact=float(t[c[0]]) if len(c) else None
    air=t<(contact if contact is not None else t[-1]+1e-12); z=tr["z_m"]
    tqpitch=np.interp(t,tq["time_s"],tq["pitch_nose_up_rad"])
    # Geometric elevation is intentionally separate from Euler/controller pitch.
    wing={}
    for s in "LR":
        wing[s]={
            "mean_total_aero_Fz_N":float(np.average(tq[f"wing_{s}_Fz_N"],weights=dt)),
            "mean_translational_Fz_N":float(np.average(tr[f"wing_{s}_translational_Fz_N"][:len(dt)],weights=dt)) if f"wing_{s}_translational_Fz_N" in tr else None,
            "mean_rotational_Fz_N":float(np.average(tr[f"wing_{s}_rotational_Fz_N"][:len(dt)],weights=dt)) if f"wing_{s}_rotational_Fz_N" in tr else None,
            "mean_world_pitch_My_Nm":float(np.average(tq[f"wing_{s}_pitch_moment_y_total_Nm"],weights=dt)),
            "integrated_world_pitch_My_Nms":float(np.sum(tq[f"wing_{s}_pitch_moment_y_total_Nm"]*dt)),
        }
    samples={}
    for s in (.1,.2,.23644,.30,.33578,.4,.56930):
        if s<=t[-1]:
            samples[str(s)]={"height_mm":float(np.interp(s,t,z)*1000),"heading_deg":float(np.interp(s,t,heading)),"target_heading_deg":float(np.interp(s,t,target_deg)),"heading_error_deg":float(np.interp(s,t,error)),"elevation_deg":float(np.rad2deg(np.interp(s,t,elev))),"bank_deg":float(np.rad2deg(np.interp(s,t,roll)))}
    def rms(a): return float(np.sqrt(np.mean(np.square(a))))
    reversals=int(np.count_nonzero(np.diff(np.sign(np.gradient(yaw,t)[np.abs(np.gradient(yaw,t))>.02]))))
    return {"label":label,"duration_s":float(t[-1]-t[0]),"sample_count":len(t),"contact_time_s":contact,
      "full_replay_height_mm":{"min":float(z.min()*1000),"max":float(z.max()*1000),"final":float(z[-1]*1000),"all_samples_8_to_12":bool(np.all((z>=.008)&(z<=.012)))},
      "airborne_height_mm":{"min":float(z[air].min()*1000),"max":float(z[air].max()*1000),"end_time_s":float(t[air][-1])},
      "geometric_body_axis_elevation_deg":{"start":float(np.rad2deg(elev[0])),"final":float(np.rad2deg(elev[-1])),"min":float(np.rad2deg(elev.min())),"max":float(np.rad2deg(elev.max()))},
      "quaternion_euler_pitch_convention_deg":{"start":float(np.rad2deg(ep[0])),"final":float(np.rad2deg(ep[-1])),"note":"ZYX decomposition pitch; reported as a distinct quaternion-derived coordinate, not the controller feedback signal or geometric body-axis elevation."},
      "torque_log_pitch_deg":{"start":float(np.rad2deg(tqpitch[0])),"final":float(np.rad2deg(tqpitch[-1]))},
      "pitch_log_vs_quaternion_euler_pitch_delta_rms_rad":rms((ep-ep[0])-(tqpitch-tqpitch[0])),
      "roll_bank_deg":{"start":float(np.rad2deg(roll[0])),"final":float(np.rad2deg(roll[-1])),"min":float(np.rad2deg(roll.min())),"max":float(np.rad2deg(roll.max()))},
      "yaw_heading":{"actual_change_deg":float(heading[-1]),"integrated_original_tape_target_deg":float(target_deg[-1]),"tracking_error_final_deg":float(error[-1]),"tracking_error_rms_deg":rms(error),"airborne_actual_change_deg":float(heading[air][-1]),"airborne_target_change_deg":float(target_deg[air][-1]),"airborne_error_final_deg":float(error[air][-1]),"airborne_error_rms_deg":rms(error[air]),"direction_reversal_count":reversals},
      "steering_gate":{"all_heights_8_to_12_mm":bool(np.all((z>=.008)&(z<=.012))),"no_contact":contact is None,"absolute_final_heading_error_le_5deg":bool(abs(error[-1])<=5),"full_2s_duration":abs(float(t[-1]-t[0])-2)<1e-6,"absolute_rms_heading_error_le_5deg":bool(rms(error)<=5),"passed":bool(abs(error[-1])<=5 and rms(error)<=5 and contact is None and np.all((z>=.008)&(z<=.012)) and abs(float(t[-1]-t[0])-2)<1e-6)},
      "wing_loads_and_actual_world_axis_torque":wing,"selected_timestamps":samples,
      "interpretation":"Torque CSV is the legacy actually applied aerodynamic force/moment diagnostic, world-axis pitch moment about whole-body COM; it does not contain yaw torque. Translational and rotational Fz are reported from trajectory only when present."}

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    frames=json.loads(TAPE.read_text(encoding="utf-8"))["frames"]
    commands=np.asarray([float(f["cmd_yaw_rate_rad_s"]) for f in frames[1:]])
    if len(commands) != 200: raise ValueError(f"original command tape must contain 200 knots, got {len(commands)}")
    results=[]; traces=[]
    for label,d in RUNS:
        tp,qp=d/"trajectory.csv",d/"torque.csv"
        if not tp.exists(): continue
        tr=read(tp)
        if qp.exists(): tq=read(qp)
        else:
            tq={"dt_s":np.diff(tr["time_s"]),"time_s":tr["time_s"][:-1],"pitch_nose_up_rad":np.zeros(len(tr["time_s"])-1)}
            for side in "LR":
                for key in ("Fz_N","pitch_moment_y_total_Nm"): tq[f"wing_{side}_{key}"]=np.zeros_like(tq["dt_s"])
        if len(tq["dt_s"]) != len(tr["time_s"])-1:
            raise RuntimeError(f"{d}: unstable or misaligned trajectory/torque logs ({len(tr['time_s'])} trajectory rows, {len(tq['dt_s'])} torque steps)")
        calibration="calibration" in label.lower()
        r=analyze(label,d,tr,tq,np.zeros_like(commands) if calibration else commands)
        if calibration:
            cmd=tr.get("steering_cmd_yaw_rate_rad_s")
            r["calibration_applied_yaw_pulse"]={"field":"steering_cmd_yaw_rate_rad_s","recorded":cmd is not None,"min_rad_s":float(np.min(cmd)) if cmd is not None else None,"max_rad_s":float(np.max(cmd)) if cmd is not None else None,"nonzero_sample_count":int(np.count_nonzero(np.abs(cmd)>1e-9)) if cmd is not None else None,"note":"Calibration sign test; seed 347 tape tracking and 2 s steering gate do not apply."}
            r["steering_gate"]={"applicable":False,"passed":None,"reason":"Short calibration sign test; target-tape and 2 s gates are inapplicable."}
        r["included_in_canonical_comparison"],r["canonical_gate_reason"]=canonical_gate(label,d)
        r["trajectory_file"]=str(tp.relative_to(ROOT));r["torque_file"]=str(qp.relative_to(ROOT)) if qp.exists() else None;results.append(r)
        if r["included_in_canonical_comparison"]: traces.append((label,tr))
    payload={"experiment":"mosquito wingbeat 08 raw-log diagnosis","canonical_command_tape":str(TAPE.relative_to(ROOT)),"command_hold_s":HOLD,"gate_definition":{"height": "every recorded z in 8-12 mm","contact":"none during entire 2 s","heading":"body +X projected into XY; error vs integrated original 200-command tape","angle_error":"absolute final <=5deg and full-replay RMS <=5deg"},"runs":[r for r in results if r["included_in_canonical_comparison"] and "calibration" not in r["label"].lower()],"calibration_runs":[r for r in results if r["included_in_canonical_comparison"] and "calibration" in r["label"].lower()],"excluded_runs":[r for r in results if not r["included_in_canonical_comparison"]]}
    (OUT/"comparison.json").write_text(json.dumps(payload,indent=2)+"\n",encoding="utf-8")
    if traces:
        fig,axs=plt.subplots(3,1,figsize=(12,9),sharex=True,facecolor="#fffdf7"); colors=["#2463a6","#e07a24","#1c9a82","#b44c76","#7651a1","#cf6b37"]
        for ax in axs: ax.set_facecolor("#fffdf7");ax.grid(True,color="#ddddcf",lw=.7);ax.spines[["top","right"]].set_visible(False)
        target_curve=np.r_[0.,np.cumsum(commands)*HOLD];target_times=np.arange(len(target_curve))*HOLD
        steering_traces=[(label,tr) for label,tr in traces if "calibration" not in label.lower()]
        for i,(label,tr) in enumerate(steering_traces):
            t=tr["time_s"];yaw,elev,roll,_=quat_axes(tr);contact=np.flatnonzero(tr["contact"]>.5);end=int(contact[0]) if len(contact) else len(t);sl=slice(0,end+1);tt=t[sl]
            axs[0].plot(tt,np.rad2deg(elev[sl]),label=label,color=colors[i],lw=1.5)
            axs[1].plot(tt,np.rad2deg(yaw[sl]-yaw[0]),label=label,color=colors[i],lw=1.5)
            axs[2].plot(tt,tr["z_m"][sl]*1000,label=label,color=colors[i],lw=1.5)
        airborne_end=max((min(float(tr["time_s"][np.flatnonzero(tr["contact"]>.5)[0]]) if np.any(tr["contact"]>.5) else float(tr["time_s"][-1]),2.) for _,tr in steering_traces),default=0)
        grid=np.linspace(0,airborne_end,400);axs[1].plot(grid,np.rad2deg(np.interp(grid-float(tr["time_s"][0]),target_times,target_curve)),color="#222222",ls="--",lw=2,label="Integrated command target")
        axs[0].set_ylabel("Body-axis elevation (deg)");axs[1].set_ylabel("Heading change (deg)");axs[2].set_ylabel("Root height (mm)");axs[2].set_xlabel("Time (s)");axs[2].axhspan(8,12,color="#76b7a4",alpha=.14)
        for ax in axs: ax.legend(frameon=False,ncol=2,fontsize=8)
        fig.suptitle("Mosquito wingbeat steering · attitude and altitude",x=.08,ha="left",weight="bold");fig.tight_layout();fig.savefig(OUT/"diagnostic.png",dpi=180,facecolor=fig.get_facecolor());plt.close(fig)
    lines=["# Wingbeat steering raw-log diagnostics","", "Yaw target is the original command tape integrated at 10 ms zero-order hold and linearly interpolated at each trajectory timestamp. Elevation is the geometric inclination of body +X; the separate ZYX Euler pitch coordinate and legacy torque-log pitch are reported separately.",""]
    for r in results:
        if not r["included_in_canonical_comparison"]: continue
        y=r["yaw_heading"];g=r["steering_gate"]
        if "calibration" in r["label"].lower():
            pulse=r["calibration_applied_yaw_pulse"]
            lines += [f"## {r['label']} · calibration sign test","",f"Duration {r['duration_s']:.5f} s; first contact {r['contact_time_s']}; actual heading change {y['actual_change_deg']:.2f}°. Applied recorded pulse range {pulse['min_rad_s']} to {pulse['max_rad_s']} rad/s across {pulse['nonzero_sample_count']} nonzero samples. Seed tape comparison and 2 s steering gate are not applicable.",""]
        else:
            lines += [f"## {r['label']}","",f"Duration {r['duration_s']:.5f} s; first contact {r['contact_time_s']}; height {r['full_replay_height_mm']['min']:.2f}–{r['full_replay_height_mm']['max']:.2f} mm. Heading change {y['actual_change_deg']:.1f}° vs tape target {y['integrated_original_tape_target_deg']:.1f}°; final error {y['tracking_error_final_deg']:.1f}°, RMS {y['tracking_error_rms_deg']:.1f}°. Airborne-only heading change {y['airborne_actual_change_deg']:.1f}° with {y['airborne_error_final_deg']:.1f}° endpoint error.",f"Elevation {r['geometric_body_axis_elevation_deg']['start']:.1f}° → {r['geometric_body_axis_elevation_deg']['final']:.1f}°; roll range {r['roll_bank_deg']['min']:.1f}° to {r['roll_bank_deg']['max']:.1f}°; heading reversals {y['direction_reversal_count']}. Gate passed: {g['passed']}.",""]
    excluded=[r for r in results if not r["included_in_canonical_comparison"]]
    if excluded:
        lines += ["## Excluded exploratory runs", ""]
        for r in excluded: lines.append(f"- {r['label']}: {r['canonical_gate_reason']}; retained separately and omitted from canonical comparison.")
    (OUT/"diagnostics.md").write_text("\n".join(lines),encoding="utf-8")
    print(json.dumps({"runs":len(results),"report":str(OUT/"comparison.json"),"figure":str(OUT/"diagnostic.png")},indent=2))
if __name__=="__main__":main()

