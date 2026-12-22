"""Quantify heading/roll steering cancellation in wingbeat-10 paired trials."""
from __future__ import annotations
import csv, json, math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"reports/mosquito-wingbeat-10"
PHASES=("baseline","half")

def read_csv(path):
    with path.open(newline="",encoding="utf-8-sig") as f:
        rows=list(csv.DictReader(f))
    if not rows: raise ValueError(f"empty CSV: {path}")
    return {k:np.asarray([float(r[k]) for r in rows],float) for k in rows[0]}

def integrate(x,t): return float(np.sum(x)*np.median(np.diff(t)))

def cancellation(phase):
    folder=OUT/phase/"active"; d=read_csv(folder/"steering_cancellation.csv")
    t=d["time_s"]; H=d["H_heading_term"]; R=d["R_roll_term"]; total=d["abs_H_plus_abs_R"]
    lost=np.maximum(0,total-np.abs(d["H_plus_R_raw"]))
    opp=H*R<0; strong=d["strong_cancellation"]>.5
    dt=float(np.median(np.diff(t))); duration=float(len(t)*dt)
    gross=integrate(lost,t); denom=integrate(total,t)
    metrics={"sample_count":len(t),"duration_s":duration,"gross_cancellation_fraction":gross/denom if denom else 0,
      "opposing_sign_time_s":float(np.count_nonzero(opp)*dt),"opposing_sign_time_fraction":float(np.mean(opp)),
      "strong_opposition_time_s":float(np.count_nonzero(strong)*dt),"strong_opposition_time_fraction":float(np.mean(strong)),
      "integrated_lost_magnitude_fraction_seconds":gross,"integrated_lost_magnitude_percentage_points_seconds":100*gross,
      "heading_term_integral_fraction_seconds":integrate(H,t),"roll_term_integral_fraction_seconds":integrate(R,t),
      "reinforcing_sign_time_fraction":float(np.mean(H*R>0)),"zero_term_time_fraction":float(np.mean(H*R==0)),
      "heading_attenuation_percentage_points_seconds":100*integrate(np.where(opp,np.maximum(0,np.abs(H)-np.abs(H+R)),0),t),
      "roll_attenuation_percentage_points_seconds":100*integrate(np.where(opp,np.maximum(0,np.abs(R)-np.abs(H+R)),0),t),
      "strong_lost_magnitude_percentage_points_seconds":100*integrate(np.where(strong,lost,0),t),
      "raw_heading_plus_raw_roll_lost_magnitude_percentage_points_seconds":100*integrate(lost,t),
      "actual_scaled_terms_lost_magnitude_percentage_points_seconds":100*integrate(np.maximum(0,total-np.abs(d["differential_sum_raw"])),t),
      "max_abs_raw_sum_fraction":float(np.max(np.abs(d["H_plus_R_raw"]))),"max_abs_clamped_target_fraction":float(np.max(np.abs(d["clamped_target"]))),
      "max_abs_applied_difference_fraction":float(np.max(np.abs(d["applied_diff_after"]))),
      "raw_to_clamped_target_changed_time_fraction":float(np.mean(np.abs(d["differential_sum_raw"]-d["clamped_target"])>1e-12)),
      "slew_limited_time_fraction":float(np.mean(np.abs(d["applied_diff_delta"])<np.abs(d["clamped_target"]-d["applied_diff_before"])-1e-12)),
      "conditional_half_scaling_check":{"mode":phase,"strong_rows":int(np.count_nonzero(strong)),"strong_rows_scaled_half":int(np.count_nonzero(strong & (np.abs(d["roll_scale"]-.5)<1e-12))),"non_strong_rows_scaled_one":int(np.count_nonzero((~strong)&(np.abs(d["roll_scale"]-1)<1e-12))),"passed":bool(np.all(np.where(strong,np.abs(d["roll_scale"]-.5)<1e-12,np.abs(d["roll_scale"]-1)<1e-12))) if phase=="half" else bool(np.all(np.abs(d["roll_scale"]-1)<1e-12))}}
    # 100 ms buckets ranked by integrated magnitude cancelled within the bucket.
    bin_s=.1; ids=np.floor((t-t[0])/bin_s).astype(int); bins=[]
    for b in np.unique(ids):
        ix=np.flatnonzero(ids==b); lost_bin=float(np.sum(lost[ix])*dt)
        bins.append({"start_s":float(t[ix[0]]),"end_s":float(t[ix[-1]]+np.median(np.diff(t))),"lost_percentage_points_seconds":100*lost_bin,
          "mean_heading_term_percentage_points":100*float(np.mean(H[ix])),"mean_roll_term_percentage_points":100*float(np.mean(R[ix])),"opposing_fraction":float(np.mean(opp[ix])),"strong_fraction":float(np.mean(strong[ix]))})
    bins.sort(key=lambda x:x["lost_percentage_points_seconds"],reverse=True)
    metrics["highest_burden_100ms_bins"]=bins[:10]
    return d,metrics

def trial_outcome(phase):
    folder=OUT/phase/"active"; tr=read_csv(folder/"trajectory.csv"); s=json.loads((folder/"summary.json").read_text(encoding="utf-8")); steer=s.get("steering",{})
    t=tr["time_s"]; w,x,y,z=(tr[f"q_{c}"] for c in "wxyz")
    yaw=np.unwrap(np.arctan2(2*(x*y+w*z),1-2*(y*y+z*z))); roll=np.unwrap(np.arctan2(2*(w*x+y*z),1-2*(x*x+y*y)))
    idx=tr.get("steering_command_index",np.zeros(len(t))).astype(int); cmds=tr.get("steering_cmd_yaw_rate_rad_s",np.zeros(len(t)))
    # Desired heading tape integral at each recorded state: 10 ms holds, matching producer controller.
    target=np.zeros(len(t))
    contact=tr.get("contact",np.zeros(len(t)))>.5; airborne=~contact
    zvals=tr["z_m"]
    # Verify input tape against trajectory command trace and hash/count against producer metadata.
    tape_path=steer.get("input_file"); input_check={"summary_input_file":tape_path,"trajectory_command_present":"steering_cmd_yaw_rate_rad_s" in tr}
    if tape_path:
        p=Path(tape_path); p=p if p.is_absolute() else ROOT/p
        try:
            raw=json.loads(p.read_text(encoding="utf-8")); tape=np.asarray(raw["commands"] if isinstance(raw,dict) and "commands" in raw else [f["cmd_yaw_rate_rad_s"] for f in raw["frames"][1:] if f.get("cmd_yaw_rate_rad_s") is not None] if isinstance(raw,dict) and "frames" in raw else raw,float)
            expected=tape[np.minimum(idx,len(tape)-1)]
            target=np.asarray([sum(tape[:min(int(tt/.01),len(tape))])*.01+(tape[min(int(tt/.01),len(tape)-1)]*(tt%0.01) if tt<len(tape)*.01 else 0.0) for tt in t])
            input_check.update({"tape_read":True,"tape_command_count":len(tape),"trajectory_command_max_abs_error_rad_s":float(np.max(np.abs(expected-cmds))),"trajectory_command_matches_tape":bool(np.max(np.abs(expected-cmds))<1e-10)})
        except Exception as e: input_check.update({"tape_read":False,"error":str(e)})
    # Heading error is geometric yaw change minus desired integrated command heading.
    # Compute only after the desired heading has been loaded from the input tape.
    error=(yaw-yaw[0])-target
    first_contact_idx=int(np.flatnonzero(contact)[0]) if np.any(contact) else len(t)
    airborne_prefix=np.arange(len(t))<first_contact_idx
    gated=(zvals>=.008)&(zvals<=.012)&airborne_prefix
    return {"duration_s":float(t[-1]),"sample_count":len(t),"target_integrated_heading_deg":math.degrees(target[-1]),"actual_continuous_yaw_change_deg":math.degrees(yaw[-1]-yaw[0]),
      "final_heading_error_deg":math.degrees(error[-1]),"heading_error_rms_deg":math.degrees(float(np.sqrt(np.mean(error**2)))),"air_only_duration_s":float(first_contact_idx*np.median(np.diff(t))),
      "air_only_final_heading_error_deg":math.degrees(error[first_contact_idx-1]) if first_contact_idx else None,"air_only_heading_error_rms_deg":math.degrees(float(np.sqrt(np.mean(error[airborne_prefix]**2)))) if np.any(airborne_prefix) else None,
      "height_min_mm":float(zvals.min()*1000),"height_max_mm":float(zvals.max()*1000),"contact_any":bool(np.any(contact)),"first_contact_time_s":s.get("first_ground_contact_s"),
      "roll_start_deg":math.degrees(roll[0]),"roll_final_deg":math.degrees(roll[-1]),"roll_min_deg":math.degrees(roll.min()),"roll_max_deg":math.degrees(roll.max()),
      "wing_tracking_error_max_abs_rad":s.get("maximum_absolute_wing_tracking_error_rad"),"gated_time_fraction_height_8_to_12mm_and_airborne":float(np.mean(gated)),"row_count_check":{"expected_state_rows":200001,"observed_state_rows":len(t),"passed":len(t)==200001},"gate":{"full_2s":bool(abs(t[-1]-2)<1e-6),"no_contact":bool(not np.any(contact)),"all_heights_8_to_12_mm":bool(np.all((zvals>=.008)&(zvals<=.012))),"final_abs_heading_error_le_5deg":bool(abs(math.degrees(error[-1]))<=5),"rms_heading_error_le_5deg":bool(math.degrees(np.sqrt(np.mean(error**2)))<=5)},"input_application_check":input_check,"producer_steering_summary":steer}

def chart(ds):
    fig,axs=plt.subplots(2,1,figsize=(15,9),sharex=True,facecolor="white")
    colors={"H_heading_term":"#2563a6","R_roll_term":"#d05a37","H_plus_R_raw":"#444444","scaled_R":"#7d5bb5","applied_diff_after":"#18815a"}
    labels={"H_heading_term":"Heading H","R_roll_term":"Roll R (raw)","H_plus_R_raw":"Raw H + R","scaled_R":"Scaled R","applied_diff_after":"Applied differential"}
    for ax,(phase,d) in zip(axs,ds.items()):
        t=d["time_s"]
        for width,style in ((.01,"-"),(.1,"--")):
            n=max(1,round(width/np.median(np.diff(t)))); centers=[]
            for key in colors:
                vals=d[key]; starts=np.arange(0,len(vals),n); yy=np.array([np.mean(vals[i:i+n]) for i in starts]); xx=np.array([np.mean(t[i:i+n]) for i in starts]);
                if key=="H_heading_term": centers=xx
                ax.plot(xx,100*yy,color=colors[key],ls=style,lw=1.35 if width==.1 else .75,alpha=.95 if width==.1 else .55,label=f"{labels[key]} {int(width*1000)} ms")
        ax.axhline(0,color="#777",lw=.6); ax.grid(True,alpha=.25); ax.set_ylabel("Differential command (% points)"); ax.set_title(f"{phase.capitalize()} · 10 ms (solid), 100 ms (dashed) averages",loc="left",fontweight="bold"); ax.legend(ncol=5,fontsize=8,loc="upper right")
    axs[-1].set_xlabel("Simulation time (s)"); fig.suptitle("Wingbeat 10 steering terms and physical applied command",fontsize=16,fontweight="bold"); fig.tight_layout(); path=OUT/"steering-diagnostics.png"; fig.savefig(path,dpi=160); plt.close(fig); return path

def main():
    ds={}; payload={"experiment":"mosquito-wingbeat-10","metrics_definition":{"gross_cancellation":"sum(|H|+|R|-|H+R|)*physics_dt / sum(|H|+|R|)*physics_dt","opposing":"H*R<0","strong":"producer flag: opposite signs, C>=0.5, min(abs(H),abs(R))>=0.001","lost_magnitude":"|H|+|R|-|H+R|, also reported as percentage points (fraction x 100) and its time integral","bins":"contiguous 100 ms intervals ranked by integrated lost magnitude"},"phases":{},"outcomes":{}}
    allbins=[]
    for p in PHASES:
        ds[p],m=cancellation(p); payload["phases"][p]=m; payload["outcomes"][p]=trial_outcome(p)
        for b in m["highest_burden_100ms_bins"]: allbins.append({"phase":p,**b})
    chartpath=chart(ds); payload["chart_file"]=str(chartpath.relative_to(ROOT))
    with (OUT/"time-binned-cancellation.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=["phase","start_s","end_s","lost_percentage_points_seconds","mean_heading_term_percentage_points","mean_roll_term_percentage_points","opposing_fraction","strong_fraction"]); w.writeheader()
        for p in PHASES:
            d=ds[p]; t=d["time_s"]; loss=np.maximum(0,d["abs_H_plus_abs_R"]-np.abs(d["H_plus_R_raw"])); step=float(np.median(np.diff(t)))
            for b in range(int(math.ceil((t[-1]-t[0])/0.1))):
                ix=np.flatnonzero((t>=t[0]+b*.1)&(t<t[0]+(b+1)*.1))
                if not len(ix): continue
                w.writerow({"phase":p,"start_s":f"{t[ix[0]]:.6f}","end_s":f"{min(t[-1]+step,t[ix[-1]]+step):.6f}","lost_percentage_points_seconds":f"{100*np.sum(loss[ix])*step:.9f}","mean_heading_term_percentage_points":f"{100*np.mean(d['H_heading_term'][ix]):.6f}","mean_roll_term_percentage_points":f"{100*np.mean(d['R_roll_term'][ix]):.6f}","opposing_fraction":f"{np.mean(d['H_heading_term'][ix]*d['R_roll_term'][ix]<0):.6f}","strong_fraction":f"{np.mean(d['strong_cancellation'][ix]>.5):.6f}"})
    (OUT/"comparison.json").write_text(json.dumps(payload,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"comparison":"reports/mosquito-wingbeat-10/comparison.json","chart":payload["chart_file"],"phase_metrics":{p:{k:v for k,v in payload["phases"][p].items() if k!="highest_burden_100ms_bins"} for p in PHASES},"gates":{p:payload["outcomes"][p]["gate"] for p in PHASES}},indent=2))

if __name__=="__main__": main()
