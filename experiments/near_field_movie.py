"""Render readable 2D replay movies from near-field trial JSON traces.

This is a plan-view data replay, not a physics/OpenGL render.  It accepts the
direct antenna-control schema and the DN validation schema without changing
their source records.
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DIRS = (ROOT / "reports/near-field-validation/controls",
                ROOT / "reports/near-field-validation/dn")
W, H = 1280, 720


def _field(frame: dict[str, Any], *keys: str, default=None):
    for key in keys:
        if key in frame:
            return frame[key]
    return default


def _targets(doc: dict[str, Any], frames: list[dict[str, Any]]):
    meta = doc.get("metadata", {})
    points = meta.get("scoring_points_xyz_m") or doc.get("targets_m")
    if not points:
        # Frozen plan geometry: +/-60 degrees at 5 cm from the initial pose.
        start = meta.get("start_xyz_m", meta.get("start_m", [0, 0, 1.4]))
        a = math.radians(60)
        points = {"left": [start[0]+.05*math.cos(a), start[1]+.05*math.sin(a), start[2]],
                  "right": [start[0]+.05*math.cos(a), start[1]-.05*math.sin(a), start[2]]}
    return points


def _label(doc: dict[str, Any], path: Path) -> str:
    trial = doc.get("trial", {})
    bits = [str(doc.get("experiment_id", "near-field")),
            str(doc.get("trial_id", path.stem))]
    if trial:
        bits.extend(f"{k}={v}" for k, v in trial.items() if k in ("controller", "odor_side", "gain"))
    elif doc.get("condition"):
        bits.extend((f"seed={doc.get('seed')}", f"condition={doc['condition']}", f"rep={doc.get('replicate', 1)}"))
    return "  |  ".join(bits)


def _draw(doc: dict[str, Any], path: Path, ffmpeg: str, encoder: str) -> tuple[int, str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle
    import numpy as np

    frames = doc.get("frames") or []
    if len(frames) < 2:
        raise ValueError("trace has fewer than two frames")
    ts = np.asarray([float(f.get("t_s", i*.01)) for i, f in enumerate(frames)])
    xyz = np.asarray([f["xyz_m"] for f in frames], dtype=float)
    yaw = np.asarray([float(f.get("yaw_rad", 0.0)) for f in frames])
    commands = np.asarray([float(_field(f, "command_rad_s", "cmd_yaw_rate_rad_s", default=0.0)) for f in frames])
    targets = _targets(doc, frames)
    target_xy = {k: np.asarray(v[:2], dtype=float) for k, v in targets.items()}
    t0 = np.asarray(doc.get("metadata", {}).get("start_xyz_m", doc.get("metadata", {}).get("start_m", xyz[0])), dtype=float)
    dlimit = float(doc.get("metadata", {}).get("duration_limit_s", ts[-1]))
    status = doc.get("status", "unknown")
    outcome = doc.get("result", {}).get("outcome", doc.get("result", {}).get("success", ""))
    title = _label(doc, path)
    # Uniform samples preserve physical playback duration when the recording dt
    # differs from 1/30 s. Each displayed sample has true source time.
    nout = max(2, int(round(max(ts[-1], .01)*30))+1)
    tout = np.linspace(ts[0], ts[-1], nout)
    xi = np.column_stack([np.interp(tout, ts, xyz[:, i]) for i in range(3)])
    yi = np.interp(tout, ts, yaw)
    ci = np.interp(tout, ts, commands)
    left_pool, right_pool = [], []
    has_neural = False
    for f in frames:
        pool = None
        dn = f.get("dn_type_means", {})
        # Raw per-cell means are directly interpretable; avoid plotting the
        # manifest-normalized decoder pool when the raw channels are recorded.
        if dn:
            pool = [sum(float(v[i]) for v in dn.values()) for i in (0, 1)]
        else:
            pool = f.get("pool_LR")
        if pool is None:
            left_pool.append(np.nan); right_pool.append(np.nan)
        else:
            left_pool.append(float(pool[0])); right_pool.append(float(pool[1])); has_neural = True
    li, ri = np.asarray(left_pool), np.asarray(right_pool)

    fig = plt.figure(figsize=(W/100, H/100), dpi=100, facecolor="#f7f8fa")
    ax = fig.add_axes([.055, .13, .57, .78], facecolor="#fbfcfd")
    signal = fig.add_axes([.69, .54, .275, .32], facecolor="#fbfcfd")
    cmdax = fig.add_axes([.69, .15, .275, .27], facecolor="#fbfcfd")
    fig.text(.055, .955, title, fontsize=15, weight="bold", color="#18212b", va="top")
    fig.text(.055, .915, "2D plan-view replay (no OpenGL)  •  projected XY; target circles are 2 cm scoring regions",
             fontsize=10, color="#56616e", va="top")
    allx = np.r_[xyz[:,0], [p[0] for p in target_xy.values()], t0[0]]
    ally = np.r_[xyz[:,1], [p[1] for p in target_xy.values()], t0[1]]
    pad = .035
    ax.set_xlim(allx.min()-pad, allx.max()+pad); ax.set_ylim(ally.min()-pad, ally.max()+pad)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("world X (m)"); ax.set_ylabel("world Y (m)")
    ax.grid(True, color="#e5e9ed", linewidth=.8); ax.tick_params(colors="#5c6670")
    for side, p in target_xy.items():
        ax.add_patch(Circle(p, .020, facecolor="#dcefe6", edgecolor="#2c8d61", lw=1.8, alpha=.9))
        ax.text(p[0], p[1], side[0].upper(), ha="center", va="center", fontsize=9,
                weight="bold", color="#256c4c")
    ax.plot(t0[0], t0[1], marker="o", ms=6, color="#526170")
    trail, = ax.plot([], [], color="#1976b9", lw=2.4, alpha=.8)
    flypoint, = ax.plot([], [], marker="o", ms=11, color="#f18a32", mec="#744216", mew=1.1)
    heading = ax.annotate("", xy=(0,0), xytext=(0,0), arrowprops={"arrowstyle":"-|>","lw":2.2,"color":"#a44518"})
    statustxt = ax.text(.02, .97, "", transform=ax.transAxes, va="top", fontsize=10,
                        bbox={"boxstyle":"round,pad=.35","fc":"white","ec":"#d4dbe1","alpha":.95})
    signal.set_title("Summed DN per-cell mean spike counts/bin" if has_neural else "Neural activity unavailable in this trace", loc="left", fontsize=10)
    signal.set_xlabel("time (s)"); signal.set_ylabel("spikes/cell/bin")
    signal.grid(True, color="#e5e9ed", lw=.7)
    if has_neural:
        signal.plot(ts, li, color="#2878b5", lw=1.4, label="left")
        signal.plot(ts, ri, color="#cb5b50", lw=1.4, label="right")
        signal.legend(frameon=False, ncol=2, loc="upper right", fontsize=8)
    cursor1 = signal.axvline(ts[0], color="#25313c", lw=1, alpha=.65)
    cmdax.set_title("Yaw command", loc="left", fontsize=10)
    cmdax.set_xlabel("time (s)"); cmdax.set_ylabel("rad/s")
    cmdax.grid(True, color="#e5e9ed", lw=.7); cmdax.plot(ts, commands, color="#7857a5", lw=1.5)
    cursor2 = cmdax.axvline(ts[0], color="#25313c", lw=1, alpha=.65)
    result_label = f"status: {status}" + (f"    outcome: {outcome}" if outcome != "" else "")
    fig.text(.69, .925, result_label, fontsize=9, color="#384450", va="top")
    fig.text(.69, .07, "Arrow shows measured body yaw. Trajectory and targets are horizontal projections; distances in source trace are 3D.", fontsize=8.5, color="#56616e")
    fig.text(.69, .035, f"time shown: recorded t_s  •  duration {ts[-1]-ts[0]:.2f} s / limit {dlimit:.2f} s", fontsize=8.5, color="#56616e")

    output = path.with_suffix(".mp4")
    cmd = [ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-video_size", f"{W}x{H}", "-framerate", "30", "-i", "-", "-an", "-c:v", encoder,
           "-preset", "p4" if encoder == "h264_nvenc" else "medium"]
    cmd += ["-cq", "20"] if encoder == "h264_nvenc" else ["-crf", "20"]
    cmd += ["-pix_fmt", "yuv420p", "-movflags", "+faststart", str(output)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    try:
        for i, (t, pos, angle, command) in enumerate(zip(tout, xi, yi, ci)):
            trail.set_data(xi[:i+1,0], xi[:i+1,1]); flypoint.set_data([pos[0]], [pos[1]])
            length = max((ax.get_xlim()[1]-ax.get_xlim()[0])*.045, .008)
            heading.xy = (pos[0]+length*math.cos(angle), pos[1]+length*math.sin(angle))
            heading.set_position((pos[0], pos[1]))
            statustxt.set_text(f"t = {t:5.2f} s\nyaw = {angle:+.2f} rad\ncommand = {command:+.2f} rad/s\nxyz = ({pos[0]:+.3f}, {pos[1]:+.3f}, {pos[2]:.3f}) m")
            cursor1.set_xdata([t,t]); cursor2.set_xdata([t,t])
            fig.canvas.draw()
            proc.stdin.write(np.asarray(fig.canvas.buffer_rgba())[:,:,:3].copy().tobytes())
        proc.stdin.close()
        err = proc.stderr.read().decode(errors="replace")
        rc = proc.wait()
        if rc: raise RuntimeError(f"ffmpeg exited {rc}: {err[-2000:]}")
    finally:
        plt.close(fig)
        if proc.poll() is None: proc.kill(); proc.wait()
    return nout, encoder


def _encoder(ffmpeg: str) -> str:
    p = subprocess.run([ffmpeg, "-hide_banner", "-encoders"], capture_output=True, text=True, check=True)
    return "h264_nvenc" if "h264_nvenc" in p.stdout else "libx264"


def make_comparison(paths: list[Path], output: Path, ffmpeg: str, encoder: str) -> None:
    """Create a 2x2 comparison from three decoded clips and an explanatory panel."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import tempfile

    if len(paths) != 3:
        raise ValueError("comparison requires left, right, and blank clips in that order")
    probe = shutil.which("ffprobe")
    if not probe: raise RuntimeError("ffprobe unavailable")
    durations = []
    for p in paths:
        meta = subprocess.run([probe, "-v", "error", "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1", str(p)], capture_output=True, text=True, check=True)
        durations.append(float(meta.stdout.strip()))
        subprocess.run([ffmpeg, "-v", "error", "-i", str(p), "-f", "null", "-"], capture_output=True, check=True)
    duration = min(durations)
    fig = plt.figure(figsize=(9.6, 5.4), dpi=100, facecolor="#f7f8fa")
    ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off")
    ax.text(.075, .88, "SEED 311  •  ±30° HELD-OUT DN CONDITIONS", fontsize=19, weight="bold", color="#18212b")
    ax.text(.075, .72, "Upper left: odor on left\nUpper right: odor on right\nLower left: blank, no odor",
            fontsize=15, linespacing=1.8, color="#303b46", va="top")
    ax.text(.075, .43, "Each source clip shows recorded time, XY plan projection, measured body-yaw arrow, yaw command, and DN activity when recorded.",
            fontsize=12, wrap=True, color="#46515c", va="top")
    ax.text(.075, .26, "Target circles mark the 2 cm scoring radius projected onto XY; scoring uses the full 3D distance.\n2D trace replay • no OpenGL • same time scale in all three panels.",
            fontsize=11, linespacing=1.6, color="#56616e", va="top")
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
        panel = Path(f.name)
    try:
        fig.savefig(panel, dpi=100, facecolor=fig.get_facecolor())
    finally:
        plt.close(fig)
    output.parent.mkdir(parents=True, exist_ok=True)
    def encode(enc: str):
        cmd = [ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
               "-i", str(paths[0]), "-i", str(paths[1]), "-i", str(paths[2]),
               "-loop", "1", "-framerate", "30", "-i", str(panel), "-t", f"{duration:.6f}",
               "-filter_complex", "[0:v]scale=960:540:flags=lanczos,setsar=1[v0];"
               "[1:v]scale=960:540:flags=lanczos,setsar=1[v1];"
               "[2:v]scale=960:540:flags=lanczos,setsar=1[v2];"
               "[3:v]scale=960:540:flags=lanczos,setsar=1[v3];"
               "[v0][v1][v2][v3]xstack=inputs=4:layout=0_0|960_0|0_540|960_540:shortest=1[out]",
               "-map", "[out]", "-an", "-c:v", enc, "-preset", "p4" if enc == "h264_nvenc" else "medium"]
        cmd += ["-cq", "20"] if enc == "h264_nvenc" else ["-crf", "20"]
        cmd += ["-pix_fmt", "yuv420p", "-movflags", "+faststart", str(output)]
        return subprocess.run(cmd, capture_output=True, text=True)
    try:
        result = encode(encoder)
        used = encoder
        if result.returncode and encoder == "h264_nvenc":
            result = encode("libx264"); used = "libx264"
        if result.returncode: raise RuntimeError(result.stderr[-2000:])
    finally:
        panel.unlink(missing_ok=True)
    checked = subprocess.run([probe, "-v", "error", "-count_frames", "-select_streams", "v:0",
        "-show_entries", "stream=codec_name,nb_read_frames,width,height", "-of", "json", str(output)],
        capture_output=True, text=True, check=True)
    stream = json.loads(checked.stdout)["streams"][0]
    if stream.get("codec_name") != "h264" or int(stream.get("width", 0)) != 1920 or int(stream.get("height", 0)) != 1080:
        raise RuntimeError(f"comparison metadata mismatch: {stream}")
    subprocess.run([ffmpeg, "-v", "error", "-i", str(output), "-f", "null", "-"], capture_output=True, check=True)
    print(f"comparison={output} frames={stream['nb_read_frames']} encoder={used} decoded=h264", flush=True)


def render_dir(folder: Path, ffmpeg: str, encoder: str, log_path: Path) -> set[Path]:
    rendered: set[Path] = set()
    if not folder.exists(): return rendered
    with log_path.open("a", encoding="utf-8") as log:
        for source in sorted(folder.rglob("*.json")):
            # summaries are not traces; only records with a frame list are rendered.
            try:
                doc = json.loads(source.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if not isinstance(doc, dict) or not isinstance(doc.get("frames"), list) or not doc["frames"]:
                continue
            if source.name == "s307-left-r1.json" and source.parent.name == "pilot_scale050":
                log_path.parent.mkdir(parents=True, exist_ok=True)
                if not log_path.exists() or "EXCLUDED pilot_scale050" not in log_path.read_text(encoding="utf-8"):
                    log.write(f"EXCLUDED {source.relative_to(folder)}: wrong-scale one-frame pilot; not official evidence\n")
                continue
            dest = source.with_suffix(".mp4")
            newest_input = max(source.stat().st_mtime, Path(__file__).stat().st_mtime)
            if dest.exists() and dest.stat().st_mtime >= newest_input:
                rendered.add(source); continue
            # Avoid replacing videos for in-progress trials; they are picked up
            # on the next watch pass after reaching a terminal status.
            if doc.get("status") in ("running", None):
                continue
            try:
                try:
                    n, used = _draw(doc, source, ffmpeg, encoder)
                except RuntimeError:
                    # A listed NVENC encoder can still be unusable when no
                    # compatible GPU/driver is available to the process.
                    if encoder != "h264_nvenc": raise
                    n, used = _draw(doc, source, ffmpeg, "libx264")
                probe = shutil.which("ffprobe")
                if not probe: raise RuntimeError("ffprobe unavailable")
                check = subprocess.run([probe, "-v", "error", "-count_frames", "-select_streams", "v:0",
                    "-show_entries", "stream=codec_name,nb_read_frames", "-of", "json", str(dest)],
                    capture_output=True, text=True, check=True)
                stream = json.loads(check.stdout)["streams"][0]
                if stream.get("codec_name") != "h264" or int(stream.get("nb_read_frames", 0)) != n:
                    raise RuntimeError(f"decode count/codec mismatch: {stream}")
                # Full packet decode, not just metadata inspection.
                subprocess.run([ffmpeg, "-v", "error", "-i", str(dest), "-f", "null", "-"],
                               capture_output=True, check=True)
                line = f"OK {source.name} -> {dest.name} frames={n} encoder={used} decoded=h264\n"
                rendered.add(source)
            except Exception as exc:
                line = f"ERROR {source.name}: {type(exc).__name__}: {exc}\n"
            log.write(line); log.flush(); print(f"{folder.name}: {line.strip()}", flush=True)
    return rendered


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dirs", nargs="*", type=Path, default=list(DEFAULT_DIRS))
    ap.add_argument("--watch", action="store_true", help="keep scanning until interrupted")
    ap.add_argument("--interval", type=float, default=5.0)
    ap.add_argument("--comparison", nargs=3, type=Path, metavar=("LEFT", "RIGHT", "BLANK"))
    ap.add_argument("--output", type=Path, help="comparison output MP4 path")
    args = ap.parse_args()
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg: raise SystemExit("ffmpeg not found")
    encoder = _encoder(ffmpeg)
    print(f"renderer=2D matplotlib Agg (no OpenGL) ffmpeg_encoder={encoder}", flush=True)
    if args.comparison:
        if not args.output: ap.error("--comparison requires --output")
        make_comparison(args.comparison, args.output, ffmpeg, encoder)
        return 0
    while True:
        for folder in args.dirs:
            render_dir(folder, ffmpeg, encoder, folder / "render.log")
        if not args.watch: return 0
        time.sleep(max(.5, args.interval))


if __name__ == "__main__":
    raise SystemExit(main())
