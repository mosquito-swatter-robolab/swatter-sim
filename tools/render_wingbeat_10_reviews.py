"""Render bright, recorded-state reviews for the wingbeat-10 trials.

The video timeline runs a two-second simulation over eight seconds. The 3D
mesh inset is rendered at 10 Hz and held between updates to keep OpenGL work
small. Every displayed state comes from the recorded CSV; mj_forward only
updates derived geometry and no simulation step is taken.
"""
from __future__ import annotations

import importlib.util
import csv
import json
import math
import shutil
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports/mosquito-wingbeat-10"
SHARED = ROOT / "tools/render_wingbeat_trial.py"
MESH = ROOT / "reports/mosquito-wingbeat-04/source/reference-wing.obj"
WIDTH, HEIGHT, FPS = 1600, 900, 30
BG = (248, 249, 248)
INK = (31, 43, 52)
MUTED = (87, 101, 110)
GRID = (223, 228, 229)
BLUE, RED, ORANGE, GREEN = (44, 119, 167), (187, 76, 57), (216, 111, 47), (54, 140, 96)


def canonical_gate(label: str, run_dir: Path) -> tuple[bool, str]:
    summary_path=run_dir/"summary.json"
    if not summary_path.is_file(): return False, "missing summary.json"
    summary=json.loads(summary_path.read_text(encoding="utf-8"))
    prob=summary.get("proboscis_mass_change",{})
    feedback=summary.get("pitch_feedback",{})
    wings={}
    for value in summary.values():
        if isinstance(value,dict) and "compiled_wing_masses_fixed_kg" in value:
            wings=value["compiled_wing_masses_fixed_kg"]; break
    raw=prob.get("raw_geom_mass_kg_used"); wing_l=wings.get("L") if isinstance(wings,dict) else None
    checks={"proboscis_mass_flag":prob.get("flag_enabled") is True,
            "raw_geom_mass":raw is not None and abs(float(raw)-5e-9)<=1e-18,
            "compiled_wing_mass_L":wing_l is not None and abs(float(wing_l)-1.8996138996e-8)<=1e-17,
            "legacy_pitch_sensor":feedback.get("elevation_sensor_mode")=="legacy"}
    failed=[key for key,ok in checks.items() if not ok]
    return not failed, ("passed final configuration gate" if not failed else "failed: " + ", ".join(failed))

TRIALS = ("baseline", "half")

def load_shared():
    spec = importlib.util.spec_from_file_location("wingbeat_review_renderer", SHARED)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load shared renderer {SHARED}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def font(size: int, bold: bool = False):
    candidates = ("C:/Windows/Fonts/arialbd.ttf",) if bold else ("C:/Windows/Fonts/arial.ttf",)
    for name in candidates + ("C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


def forward(row):
    w, x, y, z = (row[k] for k in ("q_w", "q_x", "q_y", "q_z"))
    return np.array((1 - 2 * (y*y + z*z), 2 * (x*y + w*z), 2 * (x*z - w*y)))


def load_downsampled(path: Path):
    """Stream the 100 kHz tape and retain 200 Hz states, command transitions, and every contact edge."""
    fields_needed=("time_s","x_m","y_m","z_m","q_w","q_x","q_y","q_z","contact",
                   "steering_cmd_yaw_rate_rad_s",
                   *(f"wing_{s}_{k}_rad" for s in "LR" for k in ("stroke","deviation","feather")))
    kept=[]; contact_row=None; stride=500; row_number=0; previous_command=None
    with path.open("r",newline="",encoding="utf-8-sig") as handle:
        reader=csv.DictReader(handle)
        missing=[name for name in fields_needed if name not in (reader.fieldnames or [])]
        if missing: raise ValueError(f"{path} missing columns: {missing}")
        for raw in reader:
            is_contact=float(raw["contact"]) > 0
            command=float(raw["steering_cmd_yaw_rate_rad_s"])
            command_edge=previous_command is not None and command != previous_command
            keep_state=(row_number % stride == 0 or command_edge)
            if keep_state or (is_contact and contact_row is None):
                row={name:float(raw[name]) for name in fields_needed}
                if keep_state: kept.append(row)
                elif is_contact: contact_row=row
            previous_command=command
            row_number+=1
    combined={r["time_s"]:r for r in kept}
    if contact_row is not None: combined[contact_row["time_s"]]=contact_row
    rows=[combined[t] for t in sorted(combined)]
    if len(rows)<2: raise ValueError(f"{path} has fewer than two retained samples")
    return rows


def render_mesh(mujoco, renderer, camera, model, data, qadr, joint_ids, row):
    data.qpos[qadr:qadr + 3] = (row["x_m"], row["y_m"], row["z_m"])
    data.qpos[qadr + 3:qadr + 7] = (row["q_w"], row["q_x"], row["q_y"], row["q_z"])
    for (side, kind), jid in joint_ids.items():
        data.qpos[int(model.jnt_qposadr[jid])] = row[f"wing_{side}_{kind}_rad"]
    # Forward kinematics only. Never step or synthesize a floor state.
    mujoco.mj_forward(model, data)
    root = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "mosquito_root"))
    camera.lookat[:] = data.xpos[root] + np.array((0., 0., .0003))
    camera.distance = .0065
    # Keep a world-fixed camera so body turns remain visually observable.
    camera.azimuth = 135.
    camera.elevation = -15.
    renderer.update_scene(data, camera=camera)
    renderer.scene.flags[mujoco.mjtRndFlag.mjRND_CULL_FACE] = 0
    renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
    rgb=renderer.render().copy()
    renderer.enable_segmentation_rendering()
    seg=renderer.render().copy()
    renderer.disable_segmentation_rendering()
    # Segmentation ID -1 is background; brighten it to a neutral panel color.
    rgb[seg[:,:,0] < 0] = (247,248,249)
    floor_id=int(mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_GEOM,"ground"))
    mask=(seg[:,:,0]==floor_id)&(seg[:,:,1]==int(mujoco.mjtObj.mjOBJ_GEOM))
    rgb[mask]=(237,239,240)
    return Image.fromarray(rgb).convert("RGB")


def draw_frame(rows, t, j, mesh_img, label, xlim, ylim, zlim, contact_t, frame_no, total_frames):
    im = Image.new("RGB", (WIDTH, HEIGHT), BG)
    d = ImageDraw.Draw(im)
    d.text((40, 24), "ANOPHELES COLUZZII  |  WINGBEAT 10", fill=INK, font=font(29, True))
    d.text((42, 67), f"{label.upper()}  ·  recorded-state review  ·  {rows[-1]["time_s"]-rows[0]["time_s"]:.2f} s simulation / 8.00 s playback", fill=MUTED, font=font(18))
    d.text((1558, 29), f"sim t = {rows[j]['time_s']:.3f} s", fill=INK, font=font(19, True), anchor="ra")

    # Horizontal trajectory and recorded body-heading arrow.
    xy_rect = (55, 130, 845, 785)
    d.rounded_rectangle(xy_rect, radius=8, fill=(255, 255, 255), outline=(184, 193, 196), width=2)
    d.text((77, 145), "XY TRACK (m)  ·  arrow = recorded body +X", fill=INK, font=font(17, True))
    plot = (125, 205, 810, 724)
    xy_scale=min((plot[2]-plot[0])/(xlim[1]-xlim[0]),(plot[3]-plot[1])/(ylim[1]-ylim[0]))
    xmid=(xlim[0]+xlim[1])/2; ymid=(ylim[0]+ylim[1])/2
    xcenter=(plot[0]+plot[2])/2; ycenter=(plot[1]+plot[3])/2
    xview=(xmid-(plot[2]-plot[0])/(2*xy_scale),xmid+(plot[2]-plot[0])/(2*xy_scale))
    yview=(ymid-(plot[3]-plot[1])/(2*xy_scale),ymid+(plot[3]-plot[1])/(2*xy_scale))
    for v in np.linspace(*xview, 6):
        x = xcenter + (v-xmid)*xy_scale
        d.line((x, plot[1], x, plot[3]), fill=GRID)
        d.text((x, plot[3]+8), f"{v:.3f}", fill=MUTED, font=font(12), anchor="ma")
    for v in np.linspace(*yview, 6):
        y = ycenter - (v-ymid)*xy_scale
        d.line((plot[0], y, plot[2], y), fill=GRID)
        d.text((plot[0]-8, y), f"{v:.3f}", fill=MUTED, font=font(12), anchor="rm")
    def xy_point(r):
        return (xcenter+(r["x_m"]-xmid)*xy_scale, ycenter-(r["y_m"]-ymid)*xy_scale)
    flight_end = j
    if contact_t is not None:
        flight_end = min(j, max(0, next(i for i, r in enumerate(rows) if r["time_s"] >= contact_t)-1))
    airborne = [xy_point(r) for r in rows[:flight_end+1]]
    if len(airborne) > 1:
        d.line(airborne, fill=BLUE, width=4)
    if contact_t is not None and rows[j]["time_s"] >= contact_t:
        ci = next(i for i, r in enumerate(rows) if r["time_s"] >= contact_t)
        grounded = [xy_point(r) for r in rows[ci:j+1]]
        if len(grounded) > 1:
            d.line(grounded, fill=RED, width=4)
        cp = xy_point(rows[ci])
        d.ellipse((cp[0]-8, cp[1]-8, cp[0]+8, cp[1]+8), fill=RED, outline="white", width=2)
        d.text((plot[0]+8, plot[1]+8), f"FIRST FLOOR CONTACT  {contact_t:.3f} s  ·  red = recorded post-contact motion", fill=RED, font=font(14, True))
    start = xy_point(rows[0]); cur = xy_point(rows[j])
    d.ellipse((start[0]-6, start[1]-6, start[0]+6, start[1]+6), fill=GREEN)
    d.ellipse((cur[0]-8, cur[1]-8, cur[0]+8, cur[1]+8), fill=ORANGE, outline="white", width=2)
    fw = forward(rows[j]); angle = math.atan2(-fw[1], fw[0]); length = 45
    tip = (cur[0]+length*math.cos(angle), cur[1]+length*math.sin(angle))
    d.line((*cur, *tip), fill=ORANGE, width=6)
    d.polygon([tip, (tip[0]-12*math.cos(angle-.55), tip[1]-12*math.sin(angle-.55)),
               (tip[0]-12*math.cos(angle+.55), tip[1]-12*math.sin(angle+.55))], fill=ORANGE)
    actual_yaw=math.atan2(fw[1],fw[0])
    target_yaw=math.atan2(forward(rows[0])[1],forward(rows[0])[0])
    target_yaw=rows[j].get("target_yaw_rad",0.)
    if "calibration" not in label.lower():
        targ_ang=-target_yaw; targ_tip=(cur[0]+length*math.cos(targ_ang),cur[1]+length*math.sin(targ_ang))
        d.line((*cur,*targ_tip),fill=GREEN,width=4)
        heading_note=f"heading: actual {math.degrees(actual_yaw):+.1f}°  ·  integrated recorded target {math.degrees(target_yaw):+.1f}°  ·  green=target, orange=actual"
    else:
        pulse=rows[j].get("steering_cmd_yaw_rate_rad_s")
        pulse_text="not recorded" if pulse is None else f"{pulse:+.3f} rad/s"
        heading_note=f"CALIBRATION · actual heading {math.degrees(actual_yaw):+.1f}°  ·  recorded applied yaw pulse {pulse_text}"
    d.text((77, 750), heading_note, fill=MUTED, font=font(14))
    cancel = rows[j]
    roll_deg = math.degrees(cancel.get("R_roll_term", 0.0))
    heading_deg = math.degrees(cancel.get("H_heading_term", 0.0))
    state = "STRONG CANCELLATION" if cancel.get("strong_cancellation", 0.0) > 0.5 else "no strong cancellation"
    d.rounded_rectangle((76, 778, 830, 824), radius=6, fill=(239, 244, 246), outline=(184,193,196), width=1)
    d.text((88, 784), f"steering terms: H {heading_deg:+.2f}°  +  R {roll_deg:+.2f}°  =  raw {math.degrees(cancel.get('H_plus_R_raw',0.0)):+.2f}°", fill=INK, font=font(14, True))
    d.text((88, 805), f"cancellation C={cancel.get('cancellation_C',0.0):.3f}  ·  {state}  ·  per recorded pre-step interval", fill=MUTED, font=font(12))

    # Altitude history with contact cursor.
    alt_rect = (875, 130, 1550, 420)
    d.rounded_rectangle(alt_rect, radius=8, fill=(255, 255, 255), outline=(184, 193, 196), width=2)
    d.text((897, 145), "ALTITUDE (m)  ·  world +Z up", fill=INK, font=font(17, True))
    ap = (950, 194, 1515, 372)
    times = [r["time_s"] for r in rows]
    def az(r):
        return (ap[0]+(r["time_s"]-times[0])/(times[-1]-times[0])*(ap[2]-ap[0]),
                ap[3]-(r["z_m"]-zlim[0])/(zlim[1]-zlim[0])*(ap[3]-ap[1]))
    for z in np.linspace(*zlim, 5):
        y=ap[3]-(z-zlim[0])/(zlim[1]-zlim[0])*(ap[3]-ap[1]); d.line((ap[0],y,ap[2],y),fill=GRID); d.text((ap[0]-8,y),f"{z:.3f}",fill=MUTED,font=font(11),anchor="rm")
    if contact_t is not None:
        cx=ap[0]+(contact_t-times[0])/(times[-1]-times[0])*(ap[2]-ap[0]); d.line((cx,ap[1],cx,ap[3]),fill=RED,width=2)
        d.text((min(cx+4,ap[2]-120),ap[1]+3),"floor contact",fill=RED,font=font(11))
    if contact_t is None:
        track=[az(r) for r in rows[:j+1]]
        if len(track)>1: d.line(track,fill=BLUE,width=3)
    else:
        contact_i=next(i for i,r in enumerate(rows) if r["time_s"]>=contact_t)
        airborne_z=[az(r) for r in rows[:min(j+1,contact_i)]]
        grounded_z=[az(r) for r in rows[contact_i:j+1]] if j>=contact_i else []
        if len(airborne_z)>1: d.line(airborne_z,fill=BLUE,width=3)
        if len(grounded_z)>1: d.line(grounded_z,fill=RED,width=3)
    cx,cy=az(rows[j]); d.line((cx,ap[1],cx,ap[3]),fill=ORANGE,width=2); d.ellipse((cx-5,cy-5,cx+5,cy+5),fill=ORANGE)

    mesh_rect=(875, 440, 1550, 785)
    d.rounded_rectangle(mesh_rect, radius=8, fill=(255,255,255), outline=(184,193,196), width=2)
    d.text((897, 455), "RECORDED BODY + WINGS  ·  3.02 mm REFERENCE OUTLINE", fill=INK, font=font(16, True))
    im.paste(mesh_img.resize((630, 280), Image.Resampling.LANCZOS), (895, 490))
    d.text((900, 755), "OpenGL mesh inset updates at 10 Hz; recorded CSV states only; no physics stepping.", fill=MUTED, font=font(13))
    d.text((45, 842), "Blue = airborne recorded path; red = path after first floor contact. Grounded motion is never labeled flight.", fill=RED if contact_t is not None else MUTED, font=font(15))
    d.text((1555, 842), f"{frame_no+1}/{total_frames} · {FPS} fps", fill=MUTED, font=font(14), anchor="ra")
    return im


def encode_trial(shared, label, ffmpeg, encoder):
    folder = REPORT / label / "active"
    trajectory = folder / "trajectory.csv"
    if not trajectory.is_file():
        raise FileNotFoundError(f"p10 final trajectory not ready: {trajectory}")
    rows = load_downsampled(trajectory)
    cancel_path=folder/"steering_cancellation.csv"
    if not cancel_path.is_file(): raise FileNotFoundError(f"p10 steering log missing: {cancel_path}")
    cancel_rows=[]
    with cancel_path.open("r",newline="",encoding="utf-8-sig") as handle:
        reader=csv.DictReader(handle)
        needed=("time_s","H_heading_term","R_roll_term","H_plus_R_raw","cancellation_C","strong_cancellation")
        missing=[f for f in needed if f not in (reader.fieldnames or [])]
        if missing: raise ValueError(f"{cancel_path} missing fields: {missing}")
        for raw in reader: cancel_rows.append({k:float(raw[k]) for k in needed})
    if not cancel_rows: raise ValueError(f"{cancel_path} has no samples")
    cancel_times=np.asarray([r["time_s"] for r in cancel_rows])
    for row in rows:
        i=min(max(int(np.searchsorted(cancel_times,row["time_s"],side="right")-1),0),len(cancel_rows)-1)
        row.update(cancel_rows[i])
        # Target heading is integrated from the recorded yaw command in the actual trajectory.
    yaw=math.atan2(forward(rows[0])[1],forward(rows[0])[0]); rows[0]["target_yaw_rad"]=yaw
    for i,row in enumerate(rows[1:],1):
        prev=rows[i-1]; yaw += prev["steering_cmd_yaw_rate_rad_s"]*(row["time_s"]-prev["time_s"]); row["target_yaw_rad"]=yaw
    if len(rows) < 2:
        raise ValueError(f"{trajectory} has fewer than two samples")
    if rows[-1]["time_s"] <= rows[0]["time_s"]:
        raise ValueError(f"{trajectory} has no positive simulation interval")
    contact_t = shared.first_contact(rows)
    allxy = np.array([[r["x_m"], r["y_m"]] for r in rows])
    span = np.ptp(allxy, axis=0)
    pad = np.maximum(span*.13, .001)
    xlim = (float(allxy[:,0].min()-pad[0]), float(allxy[:,0].max()+pad[0]))
    ylim = (float(allxy[:,1].min()-pad[1]), float(allxy[:,1].max()+pad[1]))
    zs = [r["z_m"] for r in rows]; zp=max((max(zs)-min(zs))*.12, .0005)
    zlim=(min(zs)-zp,max(zs)+zp)

    model,qadr,root_id,joint_ids,wing_ids,floor_id = shared.configure_model(mesh_path=MESH)
    model.vis.global_.offwidth=640; model.vis.global_.offheight=360
    model.vis.rgba.haze[:]=(0.94,0.95,0.96,1.0)
    renderer=shared.mujoco.Renderer(model,height=280,width=630)
    camera=shared.mujoco.MjvCamera(); shared.mujoco.mjv_defaultCamera(camera)
    data=shared.mujoco.MjData(model)
    frame_count=8*FPS
    dest=folder/"review.mp4"; dest.parent.mkdir(parents=True,exist_ok=True)
    command=[ffmpeg,"-y","-hide_banner","-loglevel","error","-f","rawvideo","-pix_fmt","rgb24","-s",f"{WIDTH}x{HEIGHT}","-r",str(FPS),"-i","-","-an","-c:v",encoder,"-pix_fmt","yuv420p","-movflags","+faststart"]
    command += ["-preset","p4","-cq","20"] if encoder=="h264_nvenc" else ["-preset","medium","-crf","20"]
    command.append(str(dest)); proc=subprocess.Popen(command,stdin=subprocess.PIPE,stderr=subprocess.PIPE)
    mesh_img=None
    try:
        for frame in range(frame_count):
            t=rows[0]["time_s"]+(rows[-1]["time_s"]-rows[0]["time_s"])*frame/(frame_count-1)
            j=min(max(np.searchsorted([r["time_s"] for r in rows],t,side="right")-1,0),len(rows)-1)
            if frame%3==0 or mesh_img is None:
                mesh_img=render_mesh(shared.mujoco,renderer,camera,model,data,qadr,joint_ids,rows[j])
            im=draw_frame(rows,t,j,mesh_img,label,xlim,ylim,zlim,contact_t,frame,frame_count)
            proc.stdin.write(np.asarray(im).tobytes())
    finally:
        proc.stdin.close(); renderer.close()
    error=proc.stderr.read().decode(errors="replace")
    if proc.wait()!=0: raise RuntimeError(f"ffmpeg {encoder} failed for {dest}: {error}")
    probe=shared.verify_video(dest,frame_count)
    subprocess.run([ffmpeg,"-v","error","-i",str(dest),"-f","null","-"],capture_output=True,check=True)
    # Decode an actual representative frame and ensure the rendered image is not blank.
    from io import BytesIO
    samples=[]
    for timestamp in (1,6):
        png=subprocess.run([ffmpeg,"-v","error","-ss",str(timestamp),"-i",str(dest),"-frames:v","1","-f","image2pipe","-vcodec","png","-"],capture_output=True,check=True).stdout
        samples.append(Image.open(BytesIO(png)).convert("RGB"))
    if any(sample.size!=(WIDTH,HEIGHT) or len(set(sample.resize((80,45)).getdata()))<30 for sample in samples):
        raise RuntimeError(f"{dest}: representative decoded frame appears blank")
    from PIL import ImageChops
    if ImageChops.difference(samples[0],samples[1]).getbbox() is None:
        raise RuntimeError(f"{dest}: decoded representative frames are identical")
    canonical,gate_reason=canonical_gate(label,folder)
    return {"video":str(dest.relative_to(ROOT)),"included_in_canonical_comparison":canonical,"canonical_gate_reason":gate_reason,"encoder":encoder,"renderer":"MuJoCo OpenGL; recorded-state mesh inset","mesh":str(MESH.relative_to(ROOT)),"mesh_span_mm":3.02,"duration_s":8.0,"simulation_duration_s":float(rows[-1]["time_s"]-rows[0]["time_s"]),"simulation_interval_s":[rows[0]["time_s"],rows[-1]["time_s"]],"fps":FPS,"frames":frame_count,"probe":probe,"full_decode_passed":True,"representative_frames_nonblank":True,"representative_frames_distinct":True,"downsampled_state_count":len(rows),"full_recorded_state_count":sum(1 for _ in trajectory.open(encoding="utf-8-sig"))-1,"first_floor_contact_s":contact_t}


def main():
    if not MESH.is_file(): raise FileNotFoundError(MESH)
    ffmpeg=shutil.which("ffmpeg")
    if not ffmpeg or not shutil.which("ffprobe"): raise RuntimeError("ffmpeg and ffprobe are required")
    shared=load_shared(); encoder=shared.choose_encoder(ffmpeg)
    if encoder!="h264_nvenc": raise RuntimeError("NVIDIA h264_nvenc is required for these review videos")
    print(f"MuJoCo {shared.mujoco.__version__}; renderer OpenGL; encoder {encoder}")
    if not TRIALS: raise FileNotFoundError(f"no ready p10 trials under {REPORT}")
    results={name:encode_trial(shared,name,ffmpeg,encoder) for name in TRIALS}
    out=REPORT/"review_video_metadata.json"
    out.write_text(json.dumps({"experiment":"mosquito-wingbeat-10","trials":results},indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"metadata":str(out),"videos":{k:v["video"] for k,v in results.items()}},indent=2))


if __name__=="__main__": main()
