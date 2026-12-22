import argparse
import json
import shutil
import subprocess
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from banana_physics import load_physical_model

ROOT = Path(__file__).resolve().parent
if not (ROOT / "reports").is_dir() and (ROOT.parent / "reports").is_dir():
    ROOT = ROOT.parent
REPORTS = ROOT / "reports"
JSON_PATH = REPORTS / "banana-connectome.json"
FLY_XML = REPORTS / "flybody-main" / "flybody" / "fruitfly" / "assets" / "fruitfly.xml"
MP4_PATH = REPORTS / "banana-connectome.mp4"
PNG_PATH = REPORTS / "banana-connectome-preview.png"
W, H, TITLE_H, CW, CH = 600, 360, 40, 1200, 700
FPS = 25
LOOKAT = np.array([0.18, -0.07, 0.37])
BG, FG, PANEL = (12, 14, 18), (232, 236, 242), (58, 64, 76)
LC, RC = (250, 176, 60), (80, 208, 235)
MARK_RGBA = np.array([0.0, 0.95, 0.90, 1.0])
TRAIL_RGBA = np.array([0.0, 0.95, 0.90, 0.55])


def _font(size, bold=False):
    candidates = [
        r"C:\Windows\Fonts\malgunbd.ttf" if bold else r"C:\Windows\Fonts\malgun.ttf",
        "arialbd.ttf" if bold else "arial.ttf",
    ]
    for candidate in candidates:
        try:
            return ImageFont.truetype(candidate, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _fruit_xy():
    try:
        import banana_geometry as g
    except ModuleNotFoundError:
        from banana_physics import g
    arr = np.asarray(g.FRUIT, dtype=float)
    return arr.reshape(1, -1)[:, :2] if arr.ndim == 1 else arr[:, :2]


def yaw_rate(frames, i):
    if i <= 0:
        return 0.0
    dt = max(1e-6, float(frames[i]["t"]) - float(frames[i - 1]["t"]))
    d = float(frames[i]["yaw"]) - float(frames[i - 1]["yaw"])
    return float(np.arctan2(np.sin(d), np.cos(d)) / dt)


def load_frames(report_path, end):
    raw = json.loads(report_path.read_text(encoding="utf-8"))
    frames = []
    for fr in raw["frames"]:
        if end is not None and float(fr["t"]) > end:
            break
        if fr.get("robot_q_on") is not None or fr.get("robot_q_off") is not None:
            frames.append(fr)
    if len(frames) < 3:
        raise SystemExit(f"no renderable frames in {report_path}")
    return frames


def main():
    ap = argparse.ArgumentParser(description="Render the banana connectome and flybody movie.")
    ap.add_argument("--label", default="banana connectome", help="controller label on the title bar")
    ap.add_argument("--end", type=float, default=None, help="stop at this time in seconds")
    ap.add_argument("--report", type=Path, default=JSON_PATH, help="approach report JSON")
    ap.add_argument("--out", type=Path, default=MP4_PATH, help="output movie path")
    ap.add_argument("--preview", type=Path, default=PNG_PATH, help="output preview PNG path")
    args = ap.parse_args()
    raw = json.loads(args.report.read_text(encoding="utf-8"))
    frames = load_frames(args.report, args.end)
    results = raw.get("results", {})
    on_result, off_result = results.get("on"), results.get("off")
    assessment = results.get("assessment", {})
    if isinstance(assessment, dict):
        outcome = assessment.get("blocking_outcome", assessment.get("experiment_status", "미평가"))
        eligible = assessment.get("denominator_eligible", results.get("denominator_eligible"))
        first_entry = assessment.get("first_entry_t")
    else:
        outcome = assessment or "미평가"
        eligible = results.get("denominator_eligible")
        first_entry = None
    off_entry = (off_result or {}).get("fly_banana_first_entry_t")
    on_entry = (on_result or {}).get("fly_banana_first_entry_t")
    if off_entry is None:
        off_entry = first_entry
    threshold = (raw.get("metadata", {}).get("qualification", {})
                 .get("fly_banana_surface_gap_threshold_m", 0.02))
    if eligible is None:
        eligible = bool(on_result is not None)
    if (isinstance(assessment, dict) and not eligible
            and assessment.get("experiment_status") == "invalid_no_baseline_approach"):
        outcome = "invalid_no_baseline_approach"
    off_only = on_result is None
    include_in_rate = (assessment.get("include_in_blocking_success_rate")
                       if isinstance(assessment, dict) else results.get("include_in_blocking_success_rate"))
    if include_in_rate is None:
        include_in_rate = results.get("denominator_eligible")
    outcome_labels = {
        "not_evaluated": "미평가",
        "blocked": "차단",
        "failure": "블로킹 실패",
        "inconclusive": "판정 불가",
        "success": "블로킹 성공",
        "invalid_no_baseline_approach": "실험 미성립",
    }
    outcome = outcome_labels.get(str(outcome), str(outcome))
    state_key = "robot_q_off" if off_only else "robot_q_on"
    selected_frames = []
    for frame in frames:
        if frame.get(state_key) is None:
            break
        selected_frames.append(frame)
    frames = selected_frames
    if len(frames) < 3:
        raise SystemExit(f"fewer than 3 frames recorded for selected condition {state_key}")
    times = np.array([float(f["t"]) for f in frames])
    fruit = _fruit_xy()
    model, _meta = load_physical_model()
    fmodel = mujoco.MjModel.from_xml_path(str(FLY_XML))
    data, fdata = mujoco.MjData(model), mujoco.MjData(fmodel)
    for m in (model, fmodel):
        m.vis.global_.offwidth = max(int(m.vis.global_.offwidth), W)
        m.vis.global_.offheight = max(int(m.vis.global_.offheight), H)
        m.vis.map.zfar = max(float(m.vis.map.zfar), 1000.0)
        m.vis.headlight.ambient[:] = (0.34, 0.34, 0.34)
        m.vis.headlight.diffuse[:] = (0.72, 0.72, 0.72)
        m.vis.headlight.specular[:] = (0.18, 0.18, 0.18)
    model.stat.center[:] = LOOKAT
    fmodel.stat.extent = max(float(fmodel.stat.extent), 0.5)

    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(cam)
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = LOOKAT
    cam.distance, cam.azimuth, cam.elevation = 0.85, 65.0, -28.0
    thorax_id = mujoco.mj_name2id(fmodel, mujoco.mjtObj.mjOBJ_BODY, "thorax")
    hcam = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(hcam)
    hcam.type = mujoco.mjtCamera.mjCAMERA_FREE
    hcam.distance, hcam.azimuth, hcam.elevation = 0.85, 120.0, -25.0

    mosquito_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "mosquito")
    robot_geoms = [
        geom_id for geom_id in range(model.ngeom)
        if int(model.geom_bodyid[geom_id]) not in (0, mosquito_id)
    ]
    banana_geoms = [
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"banana_{i}")
        for i in range(5)
    ]
    banana_geoms = [geom_id for geom_id in banana_geoms if geom_id >= 0]

    rmain = mujoco.Renderer(model, height=H, width=W)
    rhero = mujoco.Renderer(fmodel, height=H, width=W)
    f10, f12, f14, f16 = _font(10), _font(12), _font(14), _font(16, True)

    def decorate(pos, points):
        scn = rmain.scene
        for a, b in zip(points[:-1], points[1:]):
            if scn.ngeom >= scn.maxgeom:
                return
            geom = scn.geoms[scn.ngeom]
            mujoco.mjv_initGeom(geom,mujoco.mjtGeom.mjGEOM_CAPSULE,np.array([.0022,.0022,.0022]),np.zeros(3),np.eye(3).ravel(),TRAIL_RGBA.astype(np.float32))
            mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_CAPSULE, 0.0022, np.asarray(a, float), np.asarray(b, float))
            geom.rgba[:] = TRAIL_RGBA
            scn.ngeom += 1
        if scn.ngeom < scn.maxgeom:
            geom = scn.geoms[scn.ngeom]
            mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_SPHERE, np.full(3, 0.006), np.asarray(pos, float), np.eye(3).ravel(), MARK_RGBA)
            scn.ngeom += 1

    def draw_neurons(d, frames, idx, font):
        x0, y0, w, h = 0, 400, 600, 178
        win = frames[max(0, idx - 99):idx + 1]
        rows = [("DM1_lPN (odor readout)", "pn_L", "pn_R"), ("선회 관련 하행뉴런 DNp03", "dn_L", "dn_R")]
        for row, (label, lk, rk) in enumerate(rows):
            top = y0 + row * 88
            if not any(lk in f and rk in f for f in win):
                missing_label = "DNp03 미기록" if lk == "dn_L" else f"{label}: 미기록"
                d.text((8, top + 2), missing_label, font=font, fill=FG)
                continue
            d.text((8, top + 2), label, font=font, fill=FG)
            valsL = [int(f.get(lk, 0)) for f in win]; valsR = [int(f.get(rk, 0)) for f in win]
            peak = max(5, max(valsL, default=0), max(valsR, default=0)); base=top+66; span=38; slot=(w-16)/100
            for j,(lv,rv) in enumerate(zip(valsL,valsR)):
                bx=8+j*slot
                if lv: d.rectangle([bx,base-max(1,lv)/peak*span,bx+slot*.44,base],fill=LC)
                if rv: d.rectangle([bx+slot*.5,base-max(1,rv)/peak*span,bx+slot*.94,base],fill=RC)
            d.line([8,base,w-8,base],fill=PANEL)
            d.text((8,top+69),f"L {valsL[-1]}   R {valsR[-1]} counts this 10 ms bin",font=font,fill=FG)

    def draw_charts(d, idx):
        draw_neurons(d, frames, idx, f10)
        y0 = TITLE_H + H + 6
        h = 558 - y0 - 22
        x0, w = W + 6, W - 12
        full = np.array([[f["fly_xyz_m"][0], f["fly_xyz_m"][1]] for f in frames])
        pts = np.vstack([full, fruit])
        lo, hi = pts.min(0) - 0.05, pts.max(0) + 0.05
        scale = min(w / max(1e-6, hi[0] - lo[0]), h / max(1e-6, hi[1] - lo[1]))
        mx, my = (lo + hi) * 0.5

        def to_px(p):
            return (x0 + w * 0.5 + scale * (p[0] - mx), y0 + h * 0.52 - scale * (p[1] - my))

        d.text((x0, y0), "top view: fly path xy and banana", font=f12, fill=FG)
        fp = [to_px(p) for p in fruit]
        if len(fp) > 2:
            d.polygon(fp, fill=(236, 200, 96))
        else:
            d.ellipse([fp[0][0] - 8, fp[0][1] - 5, fp[0][0] + 8, fp[0][1] + 5], fill=(236, 200, 96))
        if len(full) > 1:
            d.line([to_px(p) for p in full], fill=(64, 70, 82), width=2)
        if idx > 0: d.line([to_px(p) for p in full[:idx+1]],fill=(120,200,255),width=3)
        px, py = to_px(full[idx])
        yaw = float(frames[idx]["yaw"])
        d.line([px, py, px + 26 * np.cos(yaw), py - 26 * np.sin(yaw)], fill=(255, 96, 170), width=3)
        d.ellipse([px - 4, py - 4, px + 4, py + 4], fill=(255, 96, 170))
        d.text((x0, y0 + h - 16), f"yaw {np.degrees(yaw):6.1f} deg  omega {np.degrees(yaw_rate(frames, idx)):7.1f} deg/s  t {float(frames[idx]['t']):5.2f} s", font=f12, fill=FG)

    def compose(idx):
        fr = frames[idx]
        pos = np.asarray(fr["fly_xyz_m"], float)
        qkey = state_key
        qvalue = fr[qkey]
        q, fq = np.asarray(qvalue, float), np.asarray(fr["fly_qpos"], float)
        n, fn = min(q.size, model.nq), min(fq.size, fmodel.nq)
        data.qpos[:n], fdata.qpos[:fn] = q[:n], fq[:fn]
        if model.nmocap:
            half = 0.5 * float(fr["yaw"])
            data.mocap_pos[0] = pos
            data.mocap_quat[0] = (np.cos(half), 0.0, 0.0, np.sin(half))
        mujoco.mj_forward(model, data)
        mujoco.mj_forward(fmodel, fdata)
        hcam.lookat[:] = fdata.xpos[thorax_id]
        clearance_m = min(
            mujoco.mj_geomDistance(model, data, robot_id, banana_id, 1e6, np.zeros(6))
            for robot_id in robot_geoms
            for banana_id in banana_geoms
        )
        rmain.update_scene(data, camera=cam)
        decorate(pos, [np.asarray(f["fly_xyz_m"], float) for f in frames[max(0, idx - 13):idx + 1]])
        rhero.update_scene(fdata, camera=hcam)
        img = Image.new("RGB", (CW, CH), BG)
        img.paste(Image.fromarray(rmain.render()), (0, TITLE_H))
        img.paste(Image.fromarray(rhero.render()), (W, TITLE_H))
        d = ImageDraw.Draw(img)
        d.line([0, TITLE_H + H, CW, TITLE_H + H], fill=PANEL)
        d.line([W, TITLE_H, W, CH], fill=PANEL)
        d.text((10, 10), "banana connectome + flybody", font=f16, fill=FG)
        mode_text = "가드 OFF만 실행 (대조군)" if off_only else "가드 ON 조건"
        d.text((262, 12), f"{args.label}   {mode_text}", font=f14, fill=(140, 240, 190))
        d.text((CW - 240, 12), f"t {float(fr['t']):6.2f} s   playback 0.5x", font=f14, fill=FG)
        d.text((8, TITLE_H + 3), "main camera: arm, banana, locator", font=f10, fill=(210, 232, 250))
        d.text((W + 8, TITLE_H + 3), "flybody hero camera", font=f10, fill=(210, 232, 250))
        if clearance_m is not None:
            clearance_text = f"현재 팔–바나나 표면 간격 {clearance_m * 1000:+.1f} mm"
            d.rounded_rectangle([8, TITLE_H + H - 28, 258, TITLE_H + H - 5], radius=4,
                                fill=(8, 10, 14), outline=(245, 218, 110), width=1)
            d.text((14, TITLE_H + H - 25), clearance_text, font=f12, fill=(255, 238, 150))
        draw_charts(d, idx)
        summary_y = 558
        d.text((W + 8, summary_y), f"접근 자격: {'적격' if eligible else '부적격'}   결과: {outcome}", font=f12, fill=FG)
        d.text((W + 8, summary_y + 22),
               f"파리-바나나 표면 간격 기준: {float(threshold) * 100:.1f} cm",
               font=f12, fill=FG)
        def time_text(value):
            return "기록 없음" if value is None else f"{float(value):.3f} s"
        d.text((W + 8, summary_y + 44),
               f"첫 표면 진입  OFF: {time_text(off_entry)}   ON: {time_text(on_entry)}",
               font=f12, fill=FG)
        d.text((W + 8, summary_y + 66),
               f"실제 접촉  OFF: {time_text((off_result or {}).get('fly_banana_contact_t'))}   ON: {time_text((on_result or {}).get('fly_banana_contact_t'))}",
               font=f12, fill=FG)
        d.text((W + 8, summary_y + 88),
               f"성공률 분모 포함: {'예' if include_in_rate else '아니오' if include_in_rate is False else '미기록'}",
               font=f12, fill=FG)
        d.text((W + 8, summary_y + 110),
               f"OFF: {'있음' if off_result is not None else '없음'}   ON: {'미실행 (OFF 전용)' if off_only else '기록됨'}",
               font=f12, fill=(255, 214, 135))
        return np.asarray(img)

    if shutil.which("ffmpeg") is None:
        raise SystemExit("ffmpeg not found on PATH")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.preview.parent.mkdir(parents=True, exist_ok=True)
    n_out = int(np.ceil(times[-1] * FPS / 0.5)) + 1
    rates = [abs(yaw_rate(frames, i)) if float(frames[i]["t"]) > 0.1 else -1.0 for i in range(len(frames))]
    target, saved = int(np.argmax(rates)), False
    proc = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", f"{CW}x{CH}", "-r", str(FPS), "-i", "-", "-an", "-c:v", "libx264",
         "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p", str(args.out)],
        stdin=subprocess.PIPE,
    )
    try:
        for k in range(n_out):
            idx = int(np.clip(np.searchsorted(times, min(times[-1], k * 0.5 / FPS), side="right") - 1, 0, len(frames) - 1))
            canvas = compose(idx)
            proc.stdin.write(canvas.tobytes())
            if not saved and idx >= target:
                Image.fromarray(canvas).save(args.preview)
                saved = True
    finally:
        proc.stdin.close()
        proc.wait()
    if proc.returncode != 0:
        raise SystemExit(f"ffmpeg exited with {proc.returncode}")
    rmain.close()
    rhero.close()
    print(f"wrote {args.out}  {n_out} frames at {FPS:g} fps  label={args.label}")
    print(f"wrote {args.preview}")


if __name__ == "__main__":
    main()
