"""Render recorded mosquito and Flybody trajectories for wingbeat-06."""
from __future__ import annotations

import csv
import json
import math
import shutil
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports/mosquito-wingbeat-06"
FPS, WIDTH, HEIGHT = 30, 1600, 900
BG, INK, GRID = (250, 251, 249), (30, 42, 52), (222, 226, 224)


def rows_for(path: Path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        fields = list(reader.fieldnames or [])
        time_col = "time_s" if "time_s" in fields else "sim_time_s"
        required = ["time_s", "x_m", "y_m", "z_m", "q_w", "q_x", "q_y", "q_z"]
        aliases = {"time_s": time_col}
        for key in ("q_w", "q_x", "q_y", "q_z"):
            aliases[key] = key if key in fields else key.replace("q_", "quat_")
        required_source = [aliases.get(k, k) for k in required]
        missing = [k for k in required_source if k not in fields]
        if missing:
            raise ValueError(f"{path}: missing {missing}")
        result = []
        for row in reader:
            state = {k: float(row[aliases.get(k, k)]) for k in required}
            if "contact" in fields:
                state["contact"] = float(row["contact"])
            result.append(state)
    if len(result) < 2:
        raise ValueError(f"{path}: requires at least two recorded states")
    if any(not all(math.isfinite(v) for v in r.values()) for r in result):
        raise ValueError(f"{path}: non-finite state")
    if any(b["time_s"] <= a["time_s"] for a, b in zip(result, result[1:])):
        raise ValueError(f"{path}: time must strictly increase")
    return result


def quaternion_forward(row):
    w, x, y, z = (row[k] for k in ("q_w", "q_x", "q_y", "q_z"))
    # Local +X body-forward vector transformed by the recorded WXYZ quaternion.
    return (1 - 2 * (y*y + z*z), 2 * (x*y + w*z), 2 * (x*z - w*y))


def metrics(rows):
    p = np.array([[r["x_m"], r["y_m"], r["z_m"]] for r in rows])
    t = np.array([r["time_s"] for r in rows])
    fw = np.array([quaternion_forward(r) for r in rows])
    yaw = np.unwrap(np.arctan2(fw[:, 1], fw[:, 0]))
    delta = p[-1, :2] - p[0, :2]
    endpoint = float(np.linalg.norm(delta))
    course = None if endpoint < 1e-6 else float(math.atan2(delta[1], delta[0]))
    contact_ids = [i for i, r in enumerate(rows) if r.get("contact", 0.0) > 0]
    contact_i = contact_ids[0] if contact_ids else None
    # A contact-marked sample is the first grounded state; keep the flight
    # prefix strictly before it, and report the contact time separately.
    flight_i = max(0, contact_i-1) if contact_i is not None else len(rows)-1
    flight_p = p[:flight_i+1]
    flight_yaw_delta = float(yaw[flight_i] - yaw[0])
    flight_delta = flight_p[-1, :2] - flight_p[0, :2]
    flight_dist = float(np.linalg.norm(flight_delta))
    postground_path = 0.0 if contact_i is None else float(np.linalg.norm(np.diff(p[contact_i:, :2], axis=0), axis=1).sum())
    return {
        "start_time_s": float(t[0]), "end_time_s": float(t[-1]),
        "duration_s": float(t[-1] - t[0]), "sample_count": len(rows),
        "start_xyz_m": p[0].tolist(), "end_xyz_m": p[-1].tolist(),
        "endpoint_displacement_enu_m": {"east": float(delta[0]), "north": float(delta[1]), "horizontal": endpoint},
        "horizontal_path_length_m": float(np.linalg.norm(np.diff(p[:, :2], axis=0), axis=1).sum()),
        "min_altitude_m": float(p[:, 2].min()), "max_altitude_m": float(p[:, 2].max()),
        "body_yaw_start_rad": float(yaw[0]), "body_yaw_end_rad": float(yaw[-1]),
        "signed_unwrapped_body_yaw_change_rad": float(yaw[-1] - yaw[0]),
        "signed_unwrapped_body_yaw_change_deg": float(np.rad2deg(yaw[-1] - yaw[0])),
        "yaw_interval_note": "Full recorded interval. If first contact exists, this includes the post-contact continuation; see flight_prefix for the airborne-only yaw result.",
        "body_yaw_unwrapped_range_rad": [float(yaw.min()), float(yaw.max())],
        "actual_course_rad": course,
        "actual_course_note": "Bearing from actual horizontal start-to-end displacement; null when displacement < 1e-6 m.",
        "first_contact_time_s": None if contact_i is None else float(t[contact_i]),
        "flight_prefix": {"end_time_s": float(t[flight_i]), "end_xyz_m": flight_p[-1].tolist(),
                          "horizontal_path_length_m": float(np.linalg.norm(np.diff(flight_p[:, :2], axis=0), axis=1).sum()),
                          "endpoint_horizontal_displacement_m": flight_dist,
                          "actual_course_rad": None if flight_dist < 1e-6 else float(math.atan2(flight_delta[1],flight_delta[0])),
                          "signed_unwrapped_body_yaw_change_rad": flight_yaw_delta,
                          "signed_unwrapped_body_yaw_change_deg": float(np.rad2deg(flight_yaw_delta)),
                          "min_altitude_m": float(flight_p[:,2].min()), "max_altitude_m": float(flight_p[:,2].max())},
        "post_ground_interval_present": bool(contact_i is not None and contact_i < len(rows)-1),
        "post_ground_horizontal_path_length_m": postground_path,
    }


def font(size, bold=False):
    candidates = ["C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/segoeui.ttf"]
    for p in candidates:
        try: return ImageFont.truetype(p, size)
        except OSError: pass
    return ImageFont.load_default()


def make_frames(rows, label, bounds, path):
    xy = np.array([[r["x_m"], r["y_m"]] for r in rows])
    z = np.array([r["z_m"] for r in rows]); ts = np.array([r["time_s"] for r in rows])
    contact_ids=[k for k,r in enumerate(rows) if r.get("contact",0.0)>0]
    contact_i=contact_ids[0] if contact_ids else None
    flight_last=contact_i-1 if contact_i is not None else len(rows)-1
    frame_count = math.ceil(max(8.0, (ts[-1] - ts[0]) * 4.0) * FPS)
    duration = frame_count / FPS
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg: raise RuntimeError("ffmpeg missing")
    encs = subprocess.run([ffmpeg, "-hide_banner", "-encoders"], capture_output=True, text=True, check=True).stdout
    encoder = "h264_nvenc" if "h264_nvenc" in encs else "libx264"
    command = [ffmpeg, "-y", "-hide_banner", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", f"{WIDTH}x{HEIGHT}", "-r", str(FPS), "-i", "-", "-an", "-c:v", encoder, "-pix_fmt", "yuv420p", "-movflags", "+faststart"]
    command += ["-preset", "p4", "-cq", "20"] if encoder == "h264_nvenc" else ["-preset", "medium", "-crf", "20"]
    command.append(str(path)); path.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    x0, x1, y0, y1 = bounds
    # Shared spatial bounds across both trials; equal meter scale on X and Y.
    rect = (90, 145, 950, 790); scale = min((rect[2]-rect[0])/(x1-x0), (rect[3]-rect[1])/(y1-y0))
    ox = (rect[0]+rect[2] - scale*(x0+x1))/2; oy = (rect[1]+rect[3] + scale*(y0+y1))/2
    zlo, zhi = float(z.min()), float(z.max()); zpad=max(0.0004, (zhi-zlo)*.12)
    for i in range(frame_count):
        simt = ts[0] + (i/(frame_count-1))*(ts[-1]-ts[0])
        j = min(max(int(np.searchsorted(ts, simt, side="right"))-1, 0), len(rows)-1)
        im = Image.new("RGB", (WIDTH, HEIGHT), BG); d = ImageDraw.Draw(im)
        d.text((50, 35), "WINGBEAT 06  |  RECORDED FLIGHT STATE REVIEW", fill=INK, font=font(30, True))
        d.text((52, 83), f"{label}  ·  {duration:.1f}s replay  ·  sim t = {simt:.3f}s / {ts[-1]-ts[0]:.3f}s", fill=(80,92,100), font=font(19))
        d.rectangle(rect, fill=(255,255,255), outline=(175,185,187), width=2)
        for gx in np.linspace(x0, x1, 7):
            px=ox+gx*scale; d.line((px,rect[1],px,rect[3]), fill=GRID); d.text((px+3,rect[3]+8),f"{gx:.3f}",fill=(95,105,110),font=font(13))
        for gy in np.linspace(y0,y1,7):
            py=oy-gy*scale; d.line((rect[0],py,rect[2],py),fill=GRID); d.text((rect[0]-55,py-8),f"{gy:.3f}",fill=(95,105,110),font=font(13))
        visible_end=min(j,flight_last)
        flight_pts=[(ox+a*scale,oy-b*scale) for a,b in xy[:visible_end+1]]
        if len(flight_pts)>1:
            stride=max(1,len(flight_pts)//1000); flight_pts=flight_pts[::stride]+([flight_pts[-1]] if flight_pts[-1]!=flight_pts[::stride][-1] else [])
            d.line(flight_pts, fill=(55,126,172), width=4)
        if contact_i is not None and j>=contact_i:
            grounded=[(ox+a*scale,oy-b*scale) for a,b in xy[contact_i:j+1]]
            if len(grounded)>1:
                stride=max(1,len(grounded)//1000); grounded=grounded[::stride]+([grounded[-1]] if grounded[-1]!=grounded[::stride][-1] else [])
                d.line(grounded,fill=(190,94,67),width=4)
        cx,cy=ox+xy[j,0]*scale,oy-xy[j,1]*scale
        fwd=quaternion_forward(rows[j]); yaw=math.atan2(fwd[1],fwd[0]); L=46
        # Direction follows the authentic body orientation; its display length is schematic.
        ex,ey=cx+L*math.cos(yaw),cy-L*math.sin(yaw)
        d.line((cx,cy,ex,ey),fill=(202,92,48),width=8)
        bx,by=ex-16*math.cos(yaw),ey+16*math.sin(yaw); px,py=-math.sin(yaw),-math.cos(yaw)
        d.polygon([(ex,ey),(bx+9*px,by+9*py),(bx-9*px,by-9*py)],fill=(202,92,48))
        d.ellipse((cx-9,cy-9,cx+9,cy+9),fill=(202,92,48),outline=(255,255,255),width=2)
        d.text((100, 112), "XY ground track (m) · blue = airborne, red = after contact · orange arrow = recorded body +X, enlarged", fill=INK, font=font(15))
        # Height history with cursor
        panel=(1010,145,1545,790); d.rectangle(panel,fill=(255,255,255),outline=(175,185,187),width=2)
        d.text((1030,165),"ALTITUDE · WORLD +Z UP (m)",fill=INK,font=font(19,True))
        plot=(1060,215,1515,735); zmin=zlo-zpad; zmax=zhi+zpad
        def zp(k): return (plot[0]+(ts[k]-ts[0])/max(ts[-1]-ts[0],1e-12)*(plot[2]-plot[0]), plot[3]-(z[k]-zmin)/(zmax-zmin)*(plot[3]-plot[1]))
        for v in np.linspace(zmin,zmax,6):
            py=plot[3]-(v-zmin)/(zmax-zmin)*(plot[3]-plot[1]); d.line((plot[0],py,plot[2],py),fill=GRID); d.text((1018,py-8),f"{v:.4f}",fill=(95,105,110),font=font(13))
        if contact_i is not None:
            cpx=plot[0]+(ts[contact_i]-ts[0])/max(ts[-1]-ts[0],1e-12)*(plot[2]-plot[0])
            d.line((cpx,plot[1],cpx,plot[3]),fill=(190,94,67),width=2)
            d.text((min(cpx+5,plot[2]-115),plot[1]+7),f"first contact {ts[contact_i]:.3f}s",fill=(160,75,56),font=font(13))
        zpts=[zp(k) for k in range(j+1)]
        if len(zpts)>1:
            stride=max(1,len(zpts)//1000); zpts=zpts[::stride]+([zpts[-1]] if zpts[-1]!=zpts[::stride][-1] else [])
        if len(zpts)>1: d.line(zpts,fill=(55,126,172),width=3)
        zx,zy=zp(j); d.line((zx,plot[1],zx,plot[3]),fill=(202,92,48),width=2); d.ellipse((zx-5,zy-5,zx+5,zy+5),fill=(202,92,48))
        d.text((52,842),"World convention: +X east, +Y north, +Z up; body heading is projected local +X; state samples are recorded values.",fill=(80,92,100),font=font(16))
        d.text((1545,842),f"frame {i+1}/{frame_count}",fill=INK,font=font(15),anchor="ra")
        proc.stdin.write(np.asarray(im).tobytes())
    proc.stdin.close(); err=proc.stderr.read().decode(errors="replace"); code=proc.wait()
    if code: raise RuntimeError(f"ffmpeg failed ({encoder}): {err}")
    return frame_count,duration,encoder


def main():
    cases={"mosquito": REPORT/"mosquito/active/trajectory.csv", "fly": REPORT/"fly/active/trajectory.csv"}
    loaded={k:rows_for(p) for k,p in cases.items()}
    allxy=np.concatenate([np.array([[r["x_m"],r["y_m"]] for r in rr]) for rr in loaded.values()])
    span=np.ptp(allxy,axis=0); pad=np.maximum(span*.12, 0.001)
    bounds=(float(allxy[:,0].min()-pad[0]),float(allxy[:,0].max()+pad[0]),float(allxy[:,1].min()-pad[1]),float(allxy[:,1].max()+pad[1]))
    metadata={"experiment":"mosquito-wingbeat-06","coordinate_convention":"ENU-type: trajectory world +X=east, +Y=north, +Z=up; horizontal heading/course angles measured CCW from +X toward +Y.","body_yaw_method":"Transform local body +X by recorded WXYZ free-root quaternion, project to XY, atan2(y,x), then unwrap in sample order. Signed change is final minus initial; no heading offset is subtracted.","starting_frame_alignment":"Each trial keeps its own recorded initial pose as yaw zero reference for signed change; displayed yaw orientation remains world-referenced. No frames are shifted or synthetic samples added.","actual_course_method":"Bearing of actual horizontal endpoint displacement; omitted (null) below 1e-6 m.","shared_xy_bounds_m":{"x_min":bounds[0],"x_max":bounds[1],"y_min":bounds[2],"y_max":bounds[3]},"xy_plot_scale":"same meters-per-pixel in both videos and same bounds", "trials":{}}
    for name,rr in loaded.items():
        dest=cases[name].parent/"review.mp4"; count,duration,encoder=make_frames(rr,name.upper(),bounds,dest)
        info=subprocess.run([shutil.which("ffprobe"),"-v","error","-count_frames","-select_streams","v:0","-show_entries","stream=nb_read_frames,width,height,r_frame_rate","-of","json",str(dest)],capture_output=True,text=True,check=True)
        probe=json.loads(info.stdout)["streams"][0]
        subprocess.run([shutil.which("ffmpeg"),"-v","error","-i",str(dest),"-f","null","-"],capture_output=True,check=True)
        body_video=REPORT/"fly/active/body.mp4" if name=="fly" else REPORT/"mosquito/active/body.mp4"
        body_info=subprocess.run([shutil.which("ffprobe"),"-v","error","-count_frames","-select_streams","v:0","-show_entries","stream=nb_read_frames,width,height,r_frame_rate","-of","json",str(body_video)],capture_output=True,text=True,check=True)
        body_probe=json.loads(body_info.stdout)["streams"][0]
        subprocess.run([shutil.which("ffmpeg"),"-v","error","-i",str(body_video),"-f","null","-"],capture_output=True,check=True)
        body_encoder="h264_nvenc" if "h264_nvenc" in subprocess.run([shutil.which("ffprobe"),"-v","error","-show_entries","stream_tags=encoder","-of","default=nw=1:nk=1",str(body_video)],capture_output=True,text=True).stdout else "unknown"
        metadata["trials"][name]={**metrics(rr),"trajectory_csv":str(cases[name].relative_to(ROOT)),"review_video":str(dest.relative_to(ROOT)),"body_review_video":str(body_video.relative_to(ROOT)),"video":{"width":probe["width"],"height":probe["height"],"fps":probe["r_frame_rate"],"frames":int(probe["nb_read_frames"]),"duration_s":duration,"encoder":encoder,"full_decode_passed":True},"body_video":{"width":body_probe["width"],"height":body_probe["height"],"fps":body_probe["r_frame_rate"],"frames":int(body_probe["nb_read_frames"]),"duration_s":int(body_probe["nb_read_frames"])/float(body_probe["r_frame_rate"].split("/")[0]),"encoder":body_encoder,"full_decode_passed":True},"representation":"Planar path and altitude with a quaternion-derived body-heading arrow; this overview uses orientation-only body glyphs. See body_review_video for the physical mesh close-up."}
    out=REPORT/"comparison.json"; out.write_text(json.dumps(metadata,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"comparison":str(out),"trials":{k:v["video"] for k,v in metadata["trials"].items()}},indent=2))

if __name__=="__main__": main()
