"""Analyze six wingbeat-09 branch trials and render aligned 3-up replays.

Only recorded CSV states are used. Backward logs are cropped at the exact fork
time and all outcomes are measured against elapsed time from that fork.
"""
from __future__ import annotations
import csv, json, math, shutil, subprocess, hashlib
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"reports/mosquito-wingbeat-09"
FORK={"forward":0.0,"backward":1.500170}
LABELS=("plus","zero","minus")
REQUIRED_PREFIX_SHA256="1ec18f176555bae96fe0effc57505a454d9dbec1a6f7a29e4396496c78936ab5"
COLORS={"plus":"#c84d42","zero":"#2468a2","minus":"#25845b"}
FPS=30

def read_csv(path):
    with path.open(newline="",encoding="utf-8-sig") as f:
        r=csv.DictReader(f); d={k:[] for k in (r.fieldnames or [])}
        for row in r:
            if not row.get("time_s"):
                continue
            for k in d: d[k].append(float(row[k]))
    return {k:np.asarray(v,float) for k,v in d.items()}

def angles(d):
    w,x,y,z=(d[f"q_{c}"] for c in "wxyz")
    hx=1-2*(y*y+z*z); hy=2*(x*y+w*z)
    yaw=np.unwrap(np.arctan2(hy,hx))
    roll=np.unwrap(np.arctan2(2*(w*x+y*z),1-2*(x*x+y*y)))
    return yaw,roll

def load_trial(phase,label):
    folder=OUT/phase/label/"active"; tr=read_csv(folder/"trajectory.csv")
    summary=json.loads((folder/"summary.json").read_text(encoding="utf-8"))
    start=FORK[phase]; elapsed=tr["time_s"]-start
    mask=(elapsed>=-1e-10)&(elapsed<=.0200001)
    if not mask.any(): raise ValueError(f"{phase}/{label}: fork time absent from trace")
    d={k:v[mask] for k,v in tr.items()}; tau=d["time_s"]-start
    yaw,roll=angles(d)
    # Local heading/roll changes are zeroed at fork; absolute orientation is
    # retained separately so reviewers can inspect actual vs zero orientation.
    d["yaw_abs"]=yaw; d["roll_abs"]=roll
    d["yaw_delta"]=yaw-yaw[0]; d["roll_delta"]=roll-roll[0]
    d["elapsed"]=tau
    # Infer signed forward velocity from the first recorded displacement and
    # project onto the initial body +X in world XY. A summary speed alone loses sign.
    dt=d["time_s"][1]-d["time_s"][0]
    vx=(d["x_m"][1]-d["x_m"][0])/dt; vy=(d["y_m"][1]-d["y_m"][0])/dt
    fx=math.cos(yaw[0]); fy=math.sin(yaw[0])
    d["signed_forward_velocity_start_m_s"]=(vx*fx+vy*fy)
    d["summary"]=summary
    return d

def interp(d,key,t): return float(np.interp(t,d["elapsed"],d[key]))

def stats_for(phase,data):
    times=(.005,.010,.020); zero=data["zero"]; out={}
    for t in times:
        vals={k:{"yaw_change_deg":math.degrees(interp(d,"yaw_delta",t)),"roll_change_deg":math.degrees(interp(d,"roll_delta",t)),"yaw_absolute_deg":math.degrees(interp(d,"yaw_abs",t)),"roll_absolute_deg":math.degrees(interp(d,"roll_abs",t))} for k,d in data.items()}
        causal={axis:(vals["plus"][axis]-vals["minus"][axis])/2 for axis in ("yaw_change_deg","roll_change_deg")}
        changes={lab:{axis:vals[lab][axis]-vals["zero"][axis] for axis in ("yaw_change_deg","roll_change_deg")} for lab in LABELS}
        out[f"{int(t*1000)}ms"]={"elapsed_time_s":t,"values":vals,"causal_half_difference_plus_minus_deg":causal,"condition_minus_zero_deg":changes}
    return out

def draw_frame(phase,data,t,frame,total):
    fig=plt.figure(figsize=(16,9),facecolor="#fffdf7")
    gs=fig.add_gridspec(2,3,height_ratios=(1.15,1),hspace=.33,wspace=.22)
    axes=[fig.add_subplot(gs[0,i]) for i in range(3)]
    allxy=np.vstack([np.c_[d["x_m"]-d["x_m"][0],d["y_m"]-d["y_m"][0]] for d in data.values()])
    span=max(np.max(np.abs(allxy)),.00015)*1.18
    for ax,label in zip(axes,LABELS):
        d=data[label]; n=max(2,int(np.searchsorted(d["elapsed"],t,side="right")))
        xx=(d["x_m"][:n]-d["x_m"][0])*1000; yy=(d["y_m"][:n]-d["y_m"][0])*1000
        ax.plot(xx,yy,color=COLORS[label],lw=2); ax.scatter([xx[-1]],[yy[-1]],color=COLORS[label],s=40,zorder=3)
        ang=d["yaw_abs"][n-1]; ax.arrow(xx[-1],yy[-1],.22*math.cos(ang),.22*math.sin(ang),width=.012,head_width=.08,color=COLORS[label],length_includes_head=True)
        ax.set_xlim(-span*1000,span*1000); ax.set_ylim(-span*1000,span*1000); ax.set_aspect("equal")
        ax.grid(True,color="#d7d7d0"); ax.set_xlabel("World X displacement (mm)"); ax.set_ylabel("World Y displacement (mm)")
        ax.set_title(f"{label.upper()} · v₀={d['signed_forward_velocity_start_m_s']:+.4f} m/s",fontweight="bold")
        ax.text(.03,.95,f"heading {math.degrees(ang):+.3f}°\nroll {math.degrees(d['roll_abs'][n-1]):+.3f}°",transform=ax.transAxes,va="top",fontsize=10,bbox=dict(facecolor="white",alpha=.8,edgecolor="none"))
    # bottom left actual body orientation by condition, relative to branch start
    ax=fig.add_subplot(gs[1,0:2])
    for lab,d in data.items():
        n=max(2,int(np.searchsorted(d["elapsed"],t,side="right")))
        ax.plot(d["elapsed"][:n]*1000,np.rad2deg(d["yaw_delta"][:n]),color=COLORS[lab],label=f"{lab} heading Δ",lw=1.8)
    ax.axvline(t*1000,color="#444",ls="--",lw=1); ax.set_xlim(0,20); ax.set_xlabel("Elapsed after fork (ms)"); ax.set_ylabel("Heading change (deg)"); ax.grid(True); ax.legend(ncol=3,fontsize=9)
    ax=fig.add_subplot(gs[1,2])
    for lab,d in data.items():
        n=max(2,int(np.searchsorted(d["elapsed"],t,side="right")))
        ax.plot(d["elapsed"][:n]*1000,np.rad2deg(d["roll_delta"][:n]),color=COLORS[lab],label=f"{lab}",lw=1.8)
    ax.axvline(t*1000,color="#444",ls="--",lw=1); ax.set_xlim(0,20); ax.set_xlabel("Elapsed after fork (ms)"); ax.set_ylabel("Roll change (deg)"); ax.grid(True); ax.legend(fontsize=9)
    fork=FORK[phase]
    fig.suptitle(f"Wingbeat 09 · {phase.upper()} branch · common world XY +X orientation arrow\nFork absolute t={fork:.6f}s · elapsed={t*1000:.2f}ms · {frame+1}/{total}",fontsize=16,fontweight="bold",y=.98)
    fig.text(.5,.015,"Bright replay of recorded states · heading = projected body +X · roll = quaternion-derived ZYX roll · all axes labeled",ha="center",fontsize=10,color="#555")
    fig.canvas.draw(); rgba=np.asarray(fig.canvas.buffer_rgba())[...,:3].copy(); plt.close(fig); return rgba

def render(phase,data):
    ffmpeg=shutil.which("ffmpeg"); ffprobe=shutil.which("ffprobe")
    if not ffmpeg or not ffprobe: raise RuntimeError("ffmpeg and ffprobe are required")
    enc=subprocess.run([ffmpeg,"-hide_banner","-encoders"],capture_output=True,text=True,check=True).stdout
    encoder="h264_nvenc" if "h264_nvenc" in enc else "libx264"
    dest=OUT/f"{phase}-comparison.mp4"; frames=121; w,h=1600,900
    if dest.is_file() and dest.stat().st_size>10000:
        probe=json.loads(subprocess.run([ffprobe,"-v","error","-count_frames","-show_streams","-show_format","-of","json",str(dest)],capture_output=True,text=True,check=True).stdout)
        subprocess.run([ffmpeg,"-v","error","-i",str(dest),"-f","null","-"],capture_output=True,check=True)
        stream=probe["streams"][0]
        return {"video":str(dest.relative_to(ROOT)),"encoder":stream.get("tags",{}).get("encoder",stream.get("codec_name")),"codec":stream.get("codec_name"),"fps":FPS,"frames":int(stream.get("nb_read_frames",0)),"duration_s":float(probe["format"]["duration"]),"decoded_all_frames":True,"stream":stream,"reused_existing_video":True}
    cmd=[ffmpeg,"-y","-hide_banner","-loglevel","error","-f","rawvideo","-pix_fmt","rgb24","-s",f"{w}x{h}","-r",str(FPS),"-i","-","-an","-c:v",encoder,"-pix_fmt","yuv420p","-movflags","+faststart"]
    cmd += ["-preset","p4","-cq","20"] if encoder=="h264_nvenc" else ["-preset","medium","-crf","20"]
    cmd.append(str(dest)); p=subprocess.Popen(cmd,stdin=subprocess.PIPE,stderr=subprocess.PIPE)
    try:
        for i in range(frames): p.stdin.write(draw_frame(phase,data,.020*i/(frames-1),i,frames).tobytes())
    finally: p.stdin.close()
    err=p.stderr.read().decode(errors="replace")
    if p.wait(): raise RuntimeError(err)
    probe=json.loads(subprocess.run([ffprobe,"-v","error","-count_frames","-show_streams","-show_format","-of","json",str(dest)],capture_output=True,text=True,check=True).stdout)
    subprocess.run([ffmpeg,"-v","error","-i",str(dest),"-f","null","-"],capture_output=True,check=True)
    return {"video":str(dest.relative_to(ROOT)),"encoder":encoder,"fps":FPS,"frames":frames,"duration_s":float(probe["format"]["duration"]),"decoded_all_frames":True,"stream":probe["streams"][0]}

def chart(data_by_phase):
    fig,axs=plt.subplots(2,2,figsize=(12,8),sharex=True,facecolor="#fffdf7")
    for row,phase in enumerate(("forward","backward")):
        for col,(key,title) in enumerate((("yaw_delta","Heading change"),("roll_delta","Roll change"))):
            ax=axs[row,col]; ax.set_facecolor("#fffdf7")
            for lab,d in data_by_phase[phase].items():
                ax.plot(d["elapsed"]*1000,np.rad2deg(d[key]),color=COLORS[lab],label=lab,lw=2)
            ax.set_xlim(0,20); ax.set_xlabel("Elapsed after fork (ms)"); ax.set_ylabel(f"{title} (deg)")
            ax.set_title(f"{phase.capitalize()} branch · {title}"); ax.grid(True,color="#ddd")
            ax.axvline(10,color="#555",ls="--",lw=1)
            if row==0 and col==0: ax.legend()
    fig.suptitle("Wingbeat 09 · measured orientation response (10 ms primary)",fontweight="bold",fontsize=15)
    fig.tight_layout(); path=OUT/"comparison.png"; fig.savefig(path,dpi=160,bbox_inches="tight"); plt.close(fig)
    return str(path.relative_to(ROOT))

def main():
    all_data={}; payload={"experiment":"mosquito-wingbeat-09","forks":{"forward":{"absolute_time_s":0.0},"backward":{"absolute_time_s":FORK["backward"],"source_step":150017}},"sampling":{"primary_endpoint_ms":10,"secondary_endpoint_ms":[5,20],"window_ms":20,"definition":"orientation change relative to each branch start; causal estimate=(plus-minus)/2; signed response changes plus/minus relative to zero"},"phases":{},"matching_to_08":{},"rendering":{}}
    for phase in ("forward","backward"):
        data={lab:load_trial(phase,lab) for lab in LABELS}; all_data[phase]=data
        start={lab:{"time_s":float(d["time_s"][0]),"position_m":[float(d["x_m"][0]),float(d["y_m"][0]),float(d["z_m"][0])],"quaternion_wxyz":[float(d[f"q_{c}"][0]) for c in "wxyz"],"initial_signed_forward_velocity_m_s":d["signed_forward_velocity_start_m_s"],"differential_amplitude_fraction":float(d["steering_differential_amplitude"][0]),"contact_any":bool(np.any(d["contact"]>.5))} for lab,d in data.items()}
        phase_summary={lab:{"samples_in_20ms":len(d["elapsed"]),"raw_trace_rows":int(d["summary"].get("samples",len(d["time_s"]))),"first_contact_in_window":bool(np.any(d["contact"]>.5)),"start":start[lab],"initial_wing_angles_rad":{key:float(d[key][0]) for key in ("wing_L_stroke_rad","wing_L_deviation_rad","wing_L_feather_rad","wing_R_stroke_rad","wing_R_deviation_rad","wing_R_feather_rad")},"measured_differential_amplitude_fraction":{"min":float(d["steering_differential_amplitude"].min()),"max":float(d["steering_differential_amplitude"].max()),"at_5ms":interp(d,"steering_differential_amplitude",.005),"at_10ms":interp(d,"steering_differential_amplitude",.010),"at_20ms":interp(d,"steering_differential_amplitude",.020)},"producer_probe_metadata":d["summary"].get("matched_differential_probe"),"producer_signed_forward_velocity_measurements":d["summary"].get("matched_differential_probe",{}).get("horizontal_velocity_along_projected_heading_m_s")} for lab,d in data.items()}
        # Verify branch starts are identical to a tight numerical tolerance and
        # perturbation symmetry is centered on recorded zero condition.
        pos=np.array([start[l]["position_m"] for l in LABELS]); quat=np.array([start[l]["quaternion_wxyz"] for l in LABELS])
        amps=np.array([start[l]["differential_amplitude_fraction"] for l in LABELS])
        wing_start=np.array([[phase_summary[l]["initial_wing_angles_rad"][k] for k in phase_summary[l]["initial_wing_angles_rad"]] for l in LABELS])
        phase_summary["initial_state_match"]={"max_position_spread_m":float(np.max(np.ptp(pos,axis=0))),"max_quaternion_component_spread":float(np.max(np.ptp(quat,axis=0))),"passed":bool(np.max(np.ptp(pos,axis=0))<1e-10 and np.max(np.ptp(quat,axis=0))<1e-9)}
        phase_summary["wing_phase_match"]={"max_abs_joint_angle_spread_rad":float(np.max(np.ptp(wing_start,axis=0))),"passed":bool(np.max(np.ptp(wing_start,axis=0))<1e-9),"note":"All six recorded hinge positions at branch start; verifies equal absolute wing phase across paired conditions."}
        # Compare all applied waveform samples (the run starts with a slew ramp).
        inputs={lab:data[lab]["steering_differential_amplitude"] for lab in LABELS}
        common=min(len(x) for x in inputs.values())
        ua,uz,um=(inputs[k][:int(common)] for k in LABELS)
        symmetry_error=float(np.max(np.abs((ua-uz)+(um-uz))))
        phase_summary["input_amplitude_symmetry"]={"initial_plus":float(amps[0]),"initial_zero":float(amps[1]),"initial_minus":float(amps[2]),"max_abs_samplewise_odd_symmetry_error_fraction":symmetry_error,"sample_count":int(common),"passed":bool(symmetry_error<1e-8)}
        phase_summary["endpoints"]=stats_for(phase,data); payload["phases"][phase]=phase_summary
        payload["rendering"][phase]=render(phase,data)
    source=ROOT/"reports/mosquito-wingbeat-08/final/closed/active/trajectory.csv"
    digest=hashlib.sha256()
    with source.open("rb") as f:
        for _ in range(150019):
            line=f.readline()
            if not line: raise ValueError("08 source ended before backward fork prefix")
            digest.update(line)
    prefix_hash=digest.hexdigest()
    source_states={}
    with source.open(newline="",encoding="utf-8-sig") as f:
        r=csv.DictReader(f)
        for i,row in enumerate(r):
            if i in (0,150017): source_states[i]=row
            if i>=150017: break
    def source_match(phase,index):
        d=all_data[phase]["zero"]; s=source_states[index]
        q=np.array([float(s[f"q_{c}"]) for c in "wxyz"]); dq=np.array([d[f"q_{c}"][0] for c in "wxyz"])
        xyz=np.array([float(s[f"{c}_m"]) for c in "xyz"]); dxyz=np.array([d[f"{c}_m"][0] for c in "xyz"])
        joints=["wing_L_stroke_rad","wing_L_deviation_rad","wing_L_feather_rad","wing_R_stroke_rad","wing_R_deviation_rad","wing_R_feather_rad"]
        da=np.array([d[k][0] for k in joints]); sa=np.array([float(s[k]) for k in joints])
        return {"source_time_s":float(s["time_s"]),"max_position_delta_m":float(np.max(np.abs(xyz-dxyz))),"max_quaternion_component_delta":float(np.max(np.abs(q-dq))),"max_wing_joint_angle_delta_rad":float(np.max(np.abs(sa-da))),"passed":bool(np.max(np.abs(xyz-dxyz))<1e-10 and np.max(np.abs(q-dq))<1e-9 and np.max(np.abs(sa-da))<1e-9)}
    payload["matching_to_08"]={"source":"reports/mosquito-wingbeat-08/final/closed/active/trajectory.csv","prefix_inclusive_step":150017,"prefix_line_count_including_header":150019,"prefix_sha256":prefix_hash,"expected_sha256":REQUIRED_PREFIX_SHA256,"hash_match":prefix_hash==REQUIRED_PREFIX_SHA256,"forward_initial_state_and_wing_phase":source_match("forward",0),"backward_fork_state_and_wing_phase":source_match("backward",150017),"note":"Backward branch states through fork are an exact deterministic prefix; source and truncated prefix are recorded here. Forward starts at the v08 initial state and absolute wing phase."}
    payload["chart"]={"file":chart(all_data),"axes":"Heading and roll changes (degrees) versus elapsed time after fork (ms), separate panels for forward/backward; 10 ms marked as primary endpoint."}
    payload["interpretation"]="Changes are within-branch orientation changes; zero control is shown alongside each perturbation. 10 ms was predefined as primary endpoint; 5 and 20 ms are secondary. No-contact statement applies only to the analyzed 20 ms window. Signed initial forward speed is estimated by first-sample displacement projected onto the initial body +X axis; summary speed magnitude is retained in each run summary."
    (OUT/"comparison.json").write_text(json.dumps(payload,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"comparison":str((OUT/"comparison.json").relative_to(ROOT)),"videos":payload["rendering"],"checks":{p:{"initial_state_match":v["initial_state_match"],"input_amplitude_symmetry":v["input_amplitude_symmetry"]} for p,v in payload["phases"].items()}},indent=2))

if __name__=="__main__": main()
