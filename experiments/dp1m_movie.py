"""Render one recorded DP1m trial as a synchronized trajectory/neural movie.

Usage: python experiments/dp1m_movie.py reports/dp1m-intact-s1-left.json
The video is written beside the input JSON with an .mp4 extension.
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = pathlib.Path(__file__).resolve().parents[1]
XML = ROOT / "reports" / "flybody-main" / "flybody" / "fruitfly" / "assets" / "fruitfly.xml"
W, H, FPS = 1440, 900, 25
BG, PANEL, GRID, INK, MUTED = (250, 249, 245), (255, 255, 252), (222, 222, 214), (38, 43, 43), (105, 108, 103)
BLUE, ORANGE, GREEN, PURPLE = (40, 135, 190), (222, 119, 42), (54, 153, 110), (139, 92, 170)

def font(size):
    for path in ("C:/Windows/Fonts/malgun.ttf", "C:/Windows/Fonts/segoeui.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        if pathlib.Path(path).exists():
            try: return ImageFont.truetype(path, size)
            except OSError: pass
    return ImageFont.load_default()
F = {s: font(s) for s in (11, 13, 15, 18, 23)}

def load(path):
    raw = json.loads(path.read_text(encoding="utf-8"))
    frames = raw.get("frames", raw) if isinstance(raw, dict) else raw
    if not frames: raise ValueError("기록에 frames가 없습니다")
    # Old logs can omit DP1m bins, or store shorter arrays. Pad with zeros.
    def pair(f, key):
        a = np.asarray(f.get(key, [0, 0]), float).ravel()
        return np.pad(a[:2], (0, max(0, 2-len(a))))
    arr = {k: np.asarray([f.get(k, 0) for f in frames], float) for k in ("t", "yaw", "cmd")}
    arr["xyz"] = np.asarray([np.pad(np.asarray(f.get("xyz", [0, 0, 0]), float).ravel()[:3], (0, max(0,3-len(np.asarray(f.get("xyz", [0,0,0])).ravel())))) for f in frames])
    arr["counts"] = np.asarray([np.pad(np.asarray(f.get("counts", []), float).ravel()[:4], (0, max(0,4-len(np.asarray(f.get("counts", [])).ravel())))) for f in frames])
    arr["dp"] = np.asarray([pair(f, "dp") for f in frames])
    arr["qpos"] = [f.get("qpos") for f in frames]
    arr["frames"] = frames
    arr["yaw_rel"] = np.degrees(np.unwrap(arr["yaw"])-arr["yaw"][0])
    return raw, arr

class FlyRenderer:
    """Render actual recorded MuJoCo pose and composite its segmented pixels."""
    def __init__(self, qpos0, yaw0):
        import mujoco
        self.mj = mujoco
        self.model = mujoco.MjModel.from_xml_path(str(XML)); self.data = mujoco.MjData(self.model)
        self.w, self.h = 390, 300
        self.model.vis.global_.offwidth = max(512, self.w)
        self.model.vis.global_.offheight = max(512, self.h)
        self.renderer = mujoco.Renderer(self.model, height=self.h, width=self.w)
        self.renderer.enable_segmentation_rendering()
        self.cam = mujoco.MjvCamera(); mujoco.mjv_defaultCamera(self.cam)
        self.cam.distance, self.cam.azimuth, self.cam.elevation = .58, 135., -28.
        self.thorax = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "thorax")
        if self.thorax < 0: raise RuntimeError("thorax body missing from fruitfly.xml")
        self.offset = 0.
        if qpos0 is not None and len(qpos0) == self.model.nq and self.model.nq >= 7:
            q = np.asarray(qpos0, float)
            self.offset = float(yaw0) - yaw_from_quat(q[3:7])

    def render(self, qpos, recorded_yaw, topdown=False):
        if qpos is None or len(qpos) != self.model.nq:
            return None
        self.data.qpos[:] = np.asarray(qpos, float)
        # Apply one fixed world-yaw calibration, retaining every recorded pose change.
        if self.model.nq >= 7:
            q = self.data.qpos[3:7].copy(); theta = self.offset
            zrot = np.array([math.cos(theta/2), 0., 0., math.sin(theta/2)])
            self.data.qpos[3:7] = quat_mul(zrot, q)
        self.mj.mj_forward(self.model, self.data)
        self.cam.lookat[:] = self.data.xpos[self.thorax]
        if topdown:
            self.cam.distance, self.cam.azimuth, self.cam.elevation = .34, 90., -88.
        else:
            self.cam.distance, self.cam.azimuth, self.cam.elevation = .58, 135., -28.
        self.renderer.update_scene(self.data, camera=self.cam)
        seg = np.asarray(self.renderer.render())
        # MuJoCo segmentation: channel 0 is object id; background is -1.
        self.renderer.disable_segmentation_rendering()
        rgb = np.asarray(self.renderer.render()).copy()
        self.renderer.enable_segmentation_rendering()
        mask = (seg[..., 0] >= 0) if seg.ndim == 3 else np.zeros((self.h,self.w), bool)
        out = np.empty_like(rgb); out[:] = (249, 247, 239); out[mask] = rgb[mask]
        return Image.fromarray(out, "RGB")

    def close(self): self.renderer.close()

def yaw_from_quat(q):
    w,x,y,z = q
    return math.atan2(2*(w*z+x*y), 1-2*(y*y+z*z))

def quat_mul(a,b):
    w,x,y,z=a; W,X,Y,Z=b
    return np.array([w*W-x*X-y*Y-z*Z, w*X+x*W+y*Z-z*Y, w*Y-x*Z+y*W+z*X, w*Z+x*Y-y*X+z*W])

def world_mapper(xy):
    sys.path.insert(0, str(ROOT / "experiments")); import banana_guard
    base=np.asarray(banana_guard._banana_pts(),float)[:,:2]
    world=np.vstack([xy,base+np.array([0.,-.10]),base+np.array([0.,.10])])
    lo,hi=world.min(0),world.max(0); span=np.maximum(hi-lo,.02); pad=span*.10
    box=(65,115,990,615)
    scale=min((box[2]-box[0])/(span[0]+2*pad[0]),(box[3]-box[1])/(span[1]+2*pad[1]))
    center=(lo+hi)/2
    px=lambda x: box[0]+(x-(center[0]-(box[2]-box[0])/(2*scale)))*scale
    py=lambda y: box[3]-(y-(center[1]-(box[3]-box[1])/(2*scale)))*scale
    return px,py,scale,box

def make_frame(raw, a, j, fly, custom_title=None):
    im=Image.new("RGB",(W,H),BG); d=ImageDraw.Draw(im)
    title=custom_title or f"DP1m 실험 기록 | {raw.get('side', raw.get('condition','조건 미기록'))} | seed {raw.get('seed','?')}"
    d.text((24,15),title,font=F[18 if custom_title else 23],fill=INK)
    d.text((W-24,22),"기록된 위치·방향·신경활동  |  재시뮬레이션 아님",font=F[13],fill=MUTED,anchor="ra")
    d.rounded_rectangle((22,58,1020,650),radius=10,fill=PANEL,outline=GRID,width=2)
    d.rounded_rectangle((1035,58,1418,385),radius=10,fill=PANEL,outline=GRID,width=2)
    d.text((40,70),"XY 궤적과 실제 yaw (고정된 위쪽 시점)",font=F[15],fill=INK)
    xy=a['xyz'][:,:2]; px,py,sx,box=world_mapper(xy)
    for xx in np.linspace(box[0],box[2],7): d.line((xx,box[1],xx,box[3]),fill=GRID)
    for yy in np.linspace(box[1],box[3],7): d.line((box[0],yy,box[2],yy),fill=GRID)
    # World-fixed compass: +X is right, +Y is up in this top-down XY projection.
    ox,oy=950,145
    d.line((ox,oy,ox+25,oy),fill=INK,width=2); d.polygon([(ox+25,oy),(ox+18,oy-4),(ox+18,oy+4)],fill=INK)
    d.line((ox,oy,ox,oy-25),fill=INK,width=2); d.polygon([(ox,oy-25),(ox-4,oy-18),(ox+4,oy-18)],fill=INK)
    d.text((ox+29,oy-7),"+X",font=F[11],fill=INK); d.text((ox+4,oy-39),"+Y",font=F[11],fill=INK)
    # Banana target geometry follows the same physical profile used by the simulation.
    # odor-left/right labels which profile was scented; both profiles remain visible.
    try:
        sys.path.insert(0, str(ROOT / "experiments")); import banana_guard
        base=np.asarray(banana_guard._banana_pts(),float)[:,:2]
        odor=raw.get("side",raw.get("condition",""))
        for side,off in (("L",-.10),("R",.10)):
            pts_f=base+np.array([0.,off]); color=ORANGE if odor.endswith("left") and side=="L" or odor.endswith("right") and side=="R" else (125,145,155)
            coords=[(px(x),py(y)) for x,y in pts_f]
            halo=max(5,int(.02*sx))
            d.line(coords,fill=(242,220,188) if color==ORANGE else (220,228,228),width=halo,joint="curve")
            d.line(coords,fill=color,width=4,joint="curve")
            if coords: d.text((coords[len(coords)//2][0]+4,coords[len(coords)//2][1]-13),f"과일 {side}"+(" · 향" if color==ORANGE else ""),font=F[11],fill=color)
    except (ImportError,AttributeError):
        pass
    pts=[(px(x),py(y)) for x,y in xy[:j+1]]
    if len(pts)>1: d.line(pts,fill=BLUE,width=4)
    # Recorded yaw is authoritative for the synchronized XY view.
    p=xy[j]; th=a['yaw'][j]
    d.line((px(p[0]),py(p[1]),px(p[0]+.018*math.cos(th)),py(p[1]+.018*math.sin(th))),fill=ORANGE,width=5)
    d.ellipse((px(p[0])-7,py(p[1])-7,px(p[0])+7,py(p[1])+7),fill=ORANGE)
    p0=xy[0]; th0=a['yaw'][0]
    d.line((px(p0[0]),py(p0[1]),px(p0[0]+.023*math.cos(th0)),py(p0[1]+.023*math.sin(th0))),fill=GREEN,width=3)
    d.text((px(p0[0])+8,py(p0[1])+6),"시작 방향",font=F[11],fill=GREEN)
    d.text((42,620),f"t {a['t'][j]:.2f} s   위치 ({p[0]:+.3f}, {p[1]:+.3f}) m   yaw {math.degrees(th):+.1f}°   변화 {a['yaw_rel'][j]:+.1f}°",font=F[15],fill=INK)
    if fly is not None: im.paste(fly,(1049,76))
    d=ImageDraw.Draw(im)
    d.text((1050,61),"Flybody 실제 3D 포즈 (qpos)",font=F[15],fill=INK)
    d.text((1050,382),"색상 배경은 분할 마스크 합성",font=F[11],fill=MUTED)
    d.rounded_rectangle((22,668,1418,879),radius=10,fill=PANEL,outline=GRID,width=2)
    d.text((40,679),"좌우 누적 activity / spike counts",font=F[15],fill=INK)
    # counts=[DN L,R, ...], dp=[DP1m adPN L,R]; missing DP bins stay zero.
    left0,right0=a['counts'][:,0],a['counts'][:,1]
    left1,right1=a['dp'][:,0],a['dp'][:,1]
    if j:
        c0=np.cumsum(a['counts'][:j+1,:2],axis=0); c1=np.cumsum(a['dp'][:j+1],axis=0)
    else: c0=np.zeros((1,2)); c1=np.zeros((1,2))
    gx0,gx1=78,1365; gy0,gy1=716,828
    maxv=max(1.,float(c0.max()),float(c1.max()))
    d.rectangle((gx0,gy0,gx1,gy1),outline=GRID)
    for tmark in np.linspace(0,a['t'][-1] or 1,6):
        xx=gx0+tmark/(a['t'][-1] or 1)*(gx1-gx0); d.line((xx,gy0,xx,gy1),fill=GRID); d.text((xx,gy1+5),f"{tmark:.1f}",font=F[11],fill=MUTED,anchor="ma")
    # Plot cumulative channels, solid left / dashed right; channel families use color.
    for vals,col,side in ((c0[:,0],BLUE,0),(c0[:,1],BLUE,1),(c1[:,0],PURPLE,0),(c1[:,1],PURPLE,1)):
        n=len(vals); coords=[]
        for k0,v in enumerate(vals):
            idx=min(k0,j); xx=gx0+a['t'][idx]/(a['t'][-1] or 1)*(gx1-gx0); yy=gy1-v/maxv*(gy1-gy0-8); coords.append((xx,yy))
        if len(coords)>1:
            if side: 
                for q in range(len(coords)-1):
                    if q%3: continue
                    d.line((coords[q],coords[q+1]),fill=col,width=2)
            else: d.line(coords,fill=col,width=3)
    d.text((80,845),f"DN L {c0[-1,0]:.0f} / R {c0[-1,1]:.0f}",font=F[13],fill=BLUE)
    d.text((310,845),f"DP1m adPN L {c1[-1,0]:.0f} / R {c1[-1,1]:.0f}",font=F[13],fill=PURPLE)
    d.text((760,845),f"시각 {a['t'][j]:.2f} s  |  기록 yaw {math.degrees(th):+.1f}°",font=F[13],fill=ORANGE)
    entry=raw.get("fruit_gap")
    if isinstance(entry,dict):
        times=entry.get("first_entry_s")
        result=entry.get("result","미기록"); threshold=float(entry.get("entry_threshold_m",.02))
        gaps=entry.get("minimum_surface_gap_m",{})
        found=[(float(t),s) for s,t in times.items() if t is not None] if isinstance(times,dict) else ([(float(times),str(entry.get("first_entry_side") or "?"))] if times is not None else [])
        found.sort()
        if found and a['t'][j]>=found[0][0]: status=f"목표 구역 진입 {found[0][0]:.2f}s · {found[0][1]} · {result}"
        elif found: status=f"목표 구역 진입 예정 {found[0][0]:.2f}s · 경계 {threshold*100:.0f} cm"
        else: status=f"목표 구역 미진입 · 최소 간격 L {float(gaps.get('left',float('nan')))*100:.1f} / R {float(gaps.get('right',float('nan')))*100:.1f} cm · {result}"
    else: status="목표 구역 진입: 이 기록에는 fruit_gap 정보 없음"
    d.text((760,865),status,font=F[11],fill=MUTED)
    return im

def main():
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument("json_path",type=pathlib.Path); parser.add_argument("--title",help="영상 상단 제목 (역사적 강제 재생 등의 구분용)"); parser.add_argument("--output",type=pathlib.Path)
    args=parser.parse_args(); src=args.json_path if args.json_path.is_absolute() else ROOT/args.json_path
    raw,a=load(src); n=len(a['t']); out=args.output or src.with_suffix('.mp4'); out=out if out.is_absolute() else ROOT/out
    q0=next((q for q in a['qpos'] if q is not None),None)
    fly=FlyRenderer(q0,a['yaw'][0]) if q0 is not None else None
    cmd=["ffmpeg","-y","-loglevel","error","-f","rawvideo","-pix_fmt","rgb24","-s",f"{W}x{H}","-r",str(FPS),"-i","-","-c:v","libx264","-threads","2","-pix_fmt","yuv420p","-crf","19",str(out)]
    out.parent.mkdir(parents=True,exist_ok=True)
    proc=subprocess.Popen(cmd,stdin=subprocess.PIPE)
    try:
        for j in range(n):
            q=a['qpos'][j]
            inset=fly.render(q,a['yaw'][j]) if fly and q is not None else None
            frame=make_frame(raw,a,j,inset,args.title)
            if fly and q is not None:
                top=fly.render(q,a['yaw'][j],topdown=True)
                xy=a['xyz'][:,:2]; px,py,scale,box=world_mapper(xy); pos=xy[j]
                xx,yy=px(pos[0]),py(pos[1])
                top=top.resize((170,132),Image.Resampling.LANCZOS)
                frame.paste(top,(int(xx-85),int(yy-66)))
                ImageDraw.Draw(frame).text((40,92),"실제 qpos 파리의 위쪽 시점 (이동·자세 동기화)",font=F[11],fill=MUTED)
            proc.stdin.write(frame.tobytes())
        proc.stdin.close(); rc=proc.wait()
    finally:
        if fly: fly.close()
    if rc: raise SystemExit(f"ffmpeg failed ({rc})")
    print(f"Saved {out} ({n} frames, {FPS} fps, {n/FPS:.2f} s)")

if __name__=="__main__": main()
