"""Shared-world-scale comparison movies for DN30 tuning traces.

Raw trial records remain untouched. Individual movies are rendered by
near_field_movie.py; this module creates animated trajectory grids whose axes
and timeline are shared across all compared runs.
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load(path: Path) -> dict:
    doc = json.loads(path.read_text(encoding="utf-8"))
    if doc.get("status") in (None, "running") or len(doc.get("frames", [])) < 2:
        raise ValueError(f"trial is not complete: {path}")
    return doc


def _label(doc: dict, path: Path, setting: str) -> str:
    m = doc.get("metadata", {})
    speed = m.get("speed_m_s")
    gain = m.get("decoder_gain")
    detail = []
    if setting.lower() == "base":
        gain = 3.5 if gain is None else gain
        speed = .10 if speed is None else speed
    if gain is not None:
        detail.append(f"gain {gain:g}")
    if speed is not None:
        detail.append(f"speed {speed*100:g} cm/s")
    return f"{setting} | s{doc.get('seed')} {doc.get('condition')}" + (" | " + ", ".join(detail) if detail else "")


def render_baseline_references(index: Path) -> None:
    """Render explicit baseline references into tuning output, without copying JSON."""
    manifest = json.loads(index.read_text(encoding="utf-8"))
    for trial in manifest["trials"]:
        raw_path = Path(trial["source_json"])
        src = (ROOT / raw_path).resolve() if not raw_path.is_absolute() else raw_path.resolve()
        doc = load(src)
        doc.setdefault("metadata", {}).setdefault("decoder", {})["gain"] = trial["recorded_gain"]
        doc["metadata"]["speed_m_s"] = trial["recorded_speed_m_s"]
        dest = index.parent / f"{trial['trial_id']}.mp4"
        render_tuning_trial(doc, dest, "base")


def render_tuning_trial(doc: dict, output: Path, setting: str) -> None:
    """Render a labeled tuning trial through the legacy renderer without editing it."""
    from near_field_movie import _draw

    ffmpeg, ffprobe = shutil.which("ffmpeg"), shutil.which("ffprobe")
    if not ffmpeg or not ffprobe:
        raise RuntimeError("ffmpeg and ffprobe are required")
    enc = subprocess.run([ffmpeg, "-hide_banner", "-encoders"], capture_output=True, text=True, check=True)
    encoder = "h264_nvenc" if "h264_nvenc" in enc.stdout else "libx264"
    meta = doc.get("metadata", {})
    gain = meta.get("decoder_gain", meta.get("decoder", {}).get("gain"))
    speed = meta.get("speed_m_s")
    if gain is None or speed is None:
        raise ValueError("trace metadata must include decoder gain and speed_m_s")
    # The legacy label reads these trial fields. Keep this annotation in memory
    # so the shared renderer stays byte-for-byte unchanged.
    side = doc.get("condition", doc.get("trial", {}).get("odor_side", "unknown"))
    doc["trial"] = {"controller": f"{setting} gain={float(gain):g} speed={float(speed)*100:.1f}cm/s",
                    "odor_side": side, "gain": float(gain)}
    output.parent.mkdir(parents=True, exist_ok=True)
    # _draw writes beside its path argument; this synthetic name directs it to
    # the requested output without creating or changing a source JSON file.
    title_path = output.with_suffix(".json")
    expected, used = _draw(doc, title_path, ffmpeg, encoder)
    probe = subprocess.run([ffprobe, "-v", "error", "-count_frames", "-select_streams", "v:0",
        "-show_entries", "stream=codec_name,nb_read_frames", "-of", "json", str(output)],
        capture_output=True, text=True, check=True)
    stream = json.loads(probe.stdout)["streams"][0]
    if stream.get("codec_name") != "h264" or int(stream.get("nb_read_frames", 0)) != expected:
        raise RuntimeError(f"movie verification failed: {output} {stream}; expected {expected} frames")
    subprocess.run([ffmpeg, "-v", "error", "-i", str(output), "-f", "null", "-"], capture_output=True, check=True)
    print(f"OK {setting} {doc.get('trial_id', output.stem)} frames={expected} encoder={used} decoded=h264", flush=True)


def make_grid(records: list[tuple[str, Path]], output: Path, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    ffmpeg, ffprobe = shutil.which("ffmpeg"), shutil.which("ffprobe")
    if not ffmpeg or not ffprobe:
        raise RuntimeError("ffmpeg and ffprobe are required")
    docs = [(setting, path, load(path)) for setting, path in records]
    frames = [d[2]["frames"] for d in docs]
    ts = [np.asarray([float(f.get("t_s", i*.01)) for i, f in enumerate(fs)]) for fs in frames]
    xyz = [np.asarray([f["xyz_m"] for f in fs], dtype=float) for fs in frames]
    yaw = [np.asarray([float(f.get("yaw_rad", 0)) for f in fs]) for fs in frames]
    duration = min(t[-1] for t in ts)
    count = max(2, round(duration * 30) + 1)
    tout = np.linspace(0, duration, count)
    xy = [np.column_stack([np.interp(tout, t, p[:, j]) for j in range(2)]) for t, p in zip(ts, xyz)]
    yi = [np.interp(tout, t, y) for t, y in zip(ts, yaw)]
    all_xyz = np.concatenate(xyz)
    # Use the actual recorded scoring points, plus trajectories, for shared limits.
    target_xy = []
    for _, _, d in docs:
        points = d.get("metadata", {}).get("scoring_points_xyz_m", {})
        target_xy.extend([v[:2] for v in points.values()])
    combined = np.vstack([all_xyz[:, :2], np.asarray(target_xy)]) if target_xy else all_xyz[:, :2]
    pad = max(.012, float(np.ptp(combined, axis=0).max()) * .08)
    xmin, ymin = combined.min(axis=0) - pad
    xmax, ymax = combined.max(axis=0) + pad
    cols = 3
    rows = math.ceil(len(docs) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(15, 5.5*rows), squeeze=False,
                             facecolor="#f7f8fa")
    fig.suptitle(title, fontsize=17, weight="bold", color="#18212b")
    artists = []
    for i, (setting, path, d) in enumerate(docs):
        ax = axes.flat[i]
        ax.set_facecolor("#fbfcfd")
        ax.set_xlim(xmin, xmax); ax.set_ylim(ymin, ymax); ax.set_aspect("equal", adjustable="box")
        ax.grid(True, color="#e5e9ed", linewidth=.8)
        ax.set_xlabel("world X (m)"); ax.set_ylabel("world Y (m)")
        ax.set_title(_label(d, path, setting), fontsize=10)
        points = d.get("metadata", {}).get("scoring_points_xyz_m", {})
        for side, p in points.items():
            ax.add_patch(plt.Circle(p[:2], .020, facecolor="#dcefe6", edgecolor="#2c8d61", alpha=.8))
            ax.text(p[0], p[1], side[0].upper(), ha="center", va="center", fontsize=8, color="#256c4c")
        trail, = ax.plot([], [], color="#1976b9", lw=2)
        dot, = ax.plot([], [], "o", color="#f18a32", mec="#744216")
        arrow = ax.annotate("", xy=(0, 0), xytext=(0, 0),
                            arrowprops={"arrowstyle": "-|>", "lw": 1.8, "color": "#a44518"})
        stamp = ax.text(.02, .96, "", transform=ax.transAxes, va="top", fontsize=9,
                        bbox={"boxstyle": "round", "fc": "white", "alpha": .9})
        artists.append((trail, dot, arrow, stamp, xy[i], yi[i]))
    for ax in list(axes.flat)[len(docs):]:
        ax.remove()
    fig.text(.01, .01, "Measured XY projection • target circles are 2 cm scoring regions • shared world scale and recorded time",
             fontsize=9, color="#56616e")
    output.parent.mkdir(parents=True, exist_ok=True)
    encoder_result = subprocess.run([ffmpeg, "-hide_banner", "-encoders"], capture_output=True, text=True, check=True)
    encoder = "h264_nvenc" if "h264_nvenc" in encoder_result.stdout else "libx264"
    cmd = [ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-video_size", f"{fig.canvas.get_width_height()[0]}x{fig.canvas.get_width_height()[1]}",
           "-framerate", "30", "-i", "-", "-an", "-c:v", encoder,
           "-preset", "p4" if encoder == "h264_nvenc" else "medium"]
    cmd += ["-cq", "20"] if encoder == "h264_nvenc" else ["-crf", "20"]
    cmd += ["-pix_fmt", "yuv420p", "-movflags", "+faststart", str(output)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    try:
        for k, t in enumerate(tout):
            for trail, dot, arrow, stamp, points, angles in artists:
                x, y = points[k]
                trail.set_data(points[:k+1, 0], points[:k+1, 1]); dot.set_data([x], [y])
                length = max((xmax-xmin)*.035, .006)
                arrow.xy = (x+length*math.cos(angles[k]), y+length*math.sin(angles[k]))
                arrow.set_position((x, y)); stamp.set_text(f"t={t:.2f} s  yaw={angles[k]:+.2f} rad")
            fig.suptitle(f"{title}   •   t={t:.2f} s", fontsize=17, weight="bold", color="#18212b")
            fig.canvas.draw()
            proc.stdin.write(np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy().tobytes())
        proc.stdin.close()
        err = proc.stderr.read().decode(errors="replace")
        rc = proc.wait()
        if rc:
            raise RuntimeError(err[-2000:])
    finally:
        plt.close(fig)
        if proc.poll() is None:
            proc.kill(); proc.wait()
    probe = subprocess.run([ffprobe, "-v", "error", "-count_frames", "-select_streams", "v:0",
        "-show_entries", "stream=codec_name,nb_read_frames", "-of", "json", str(output)],
        capture_output=True, text=True, check=True)
    stream = json.loads(probe.stdout)["streams"][0]
    if stream.get("codec_name") != "h264" or int(stream.get("nb_read_frames", 0)) != count:
        raise RuntimeError(f"video metadata mismatch: {stream}; expected {count} frames")
    subprocess.run([ffmpeg, "-v", "error", "-i", str(output), "-f", "null", "-"], capture_output=True, check=True)
    print(f"OK {output} frames={count} encoder={encoder} decoded=h264", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path)
    ap.add_argument("--title")
    ap.add_argument("--record", action="append", nargs=2, metavar=("SETTING", "JSON"))
    ap.add_argument("--baseline-index", type=Path)
    ap.add_argument("--trial", type=Path)
    ap.add_argument("--setting")
    args = ap.parse_args()
    if args.baseline_index:
        render_baseline_references(args.baseline_index)
    if args.trial:
        if not args.output or not args.setting:
            ap.error("--trial requires --output and --setting")
        render_tuning_trial(load(args.trial), args.output, args.setting)
    if args.record:
        if not args.output or not args.title:
            ap.error("--record requires --output and --title")
        make_grid([(setting, Path(path)) for setting, path in args.record], args.output, args.title)
    elif not args.baseline_index:
        ap.error("provide --baseline-index or at least one --record")


if __name__ == "__main__":
    main()
