"""Render the finalized mosquito-wingbeat-04 prescribed and free trials."""
from __future__ import annotations

import importlib.util
import argparse
import csv
import shutil
import subprocess
from pathlib import Path

import mujoco
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports/mosquito-wingbeat-04"
RENDERER_PATH = ROOT / "tools/render_wingbeat_trial.py"

# The four one-cycle inputs are prescribed kinematic replays. The remaining
# four inputs are free-body simulations; each has active/off paired trials.
CASES = [
    ("cycle-rest", "PRESCRIBED cycle | rest | kinematic replay, not hover evidence"),
    ("cycle-forward", "PRESCRIBED cycle | forward | kinematic replay, not hover evidence"),
    ("cycle-forward-refine", "PRESCRIBED cycle | forward refine | kinematic replay, not hover evidence"),
    ("cycle-paper48", "PRESCRIBED cycle | paper 48 | kinematic replay, not hover evidence"),
    ("free-forward/active", "FREE | forward | active"),
    ("free-forward/off", "FREE | forward | off"),
    ("free-forward-refine/active", "FREE | forward refine | active"),
    ("free-forward-refine/off", "FREE | forward refine | off"),
]
ALTERNATE_CASES = [
    ("free-reference/active", "FREE | alternate outline | active"),
    ("free-reference/off", "FREE | alternate outline | off"),
    ("free-reference-refine/active", "FREE | alternate outline refine | active"),
    ("free-reference-refine/off", "FREE | alternate outline refine | off"),
]
WIDTH, HEIGHT, FPS = 1600, 900, 30


def force_trace(path: Path):
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        needed = {"time_s", "total_Fz_N"}
        if not needed.issubset(reader.fieldnames or []):
            raise ValueError(f"{path} must contain {', '.join(sorted(needed))}")
        result = [(float(row["time_s"]), float(row["total_Fz_N"])) for row in reader]
    if len(result) < 2 or any(b[0] <= a[0] for a, b in zip(result, result[1:])):
        raise ValueError(f"{path} needs at least two strictly increasing force samples")
    return result


def render_geometry_chart(ffmpeg: str, encoder: str) -> None:
    """Render force-versus-phase comparison without implying equivalent geometry."""
    trial = REPORT / "cycle-geometry-check"
    baseline = force_trace(REPORT / "cycle-paper48" / "trajectory.csv")
    reference = force_trace(trial / "trajectory.csv")
    fonts = "C:/Windows/Fonts/arial.ttf"
    font = ImageFont.truetype(fonts, 27)
    small = ImageFont.truetype(fonts, 20)
    title = ImageFont.truetype("C:/Windows/Fonts/arialbd.ttf", 34)
    values = [y for _, y in baseline + reference]
    ymin, ymax = min(values), max(values)
    pad = max((ymax - ymin) * 0.1, 1e-7)
    ymin, ymax = ymin - pad, ymax + pad
    plot = (165, 205, 1450, 735)
    duration = 6.0
    frames = int(duration * FPS)
    destination = trial / "review.mp4"
    destination.parent.mkdir(parents=True, exist_ok=True)
    command = [ffmpeg, "-y", "-hide_banner", "-loglevel", "error", "-f", "rawvideo",
               "-pix_fmt", "rgb24", "-s", f"{WIDTH}x{HEIGHT}", "-r", str(FPS),
               "-i", "-", "-an", "-c:v", encoder, "-pix_fmt", "yuv420p",
               "-movflags", "+faststart"]
    command += ["-preset", "p4", "-cq", "20"]
    command.append(str(destination))
    process = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert process.stdin is not None
    try:
        for frame in range(frames):
            image = Image.new("RGB", (WIDTH, HEIGHT), (247, 248, 249))
            draw = ImageDraw.Draw(image)
            draw.text((70, 42), "VERTICAL AERODYNAMIC FORCE OVER ONE PRESCRIBED CYCLE",
                      fill=(28, 37, 47), font=title)
            draw.text((72, 96), "2022 reference outline / prescribed replay",
                      fill=(158, 63, 40), font=font)
            draw.text((72, 139), "Force comparison only; planform is approximate and not mesh-equivalent.",
                      fill=(92, 101, 110), font=small)
            # Shared axes use phase normalized to the recorded cycle endpoints.
            x0, y0, x1, y1 = plot
            for i in range(5):
                y = y0 + (y1 - y0) * i / 4
                force = ymax - (ymax - ymin) * i / 4
                draw.line((x0, y, x1, y), fill=(229, 233, 237), width=2)
                draw.text((x0 - 12, y), f"{force * 1e6:.1f}", fill=(92, 101, 110), font=small, anchor="rm")
            for i in range(5):
                x = x0 + (x1 - x0) * i / 4
                draw.line((x, y0, x, y1), fill=(229, 233, 237), width=2)
                draw.text((x, y1 + 12), f"{i * 90}°", fill=(92, 101, 110), font=small, anchor="ma")
            draw.rectangle(plot, outline=(176, 184, 192), width=2)
            draw.text(((x0+x1)/2, y1+55), "wingbeat phase", fill=(92, 101, 110), font=font, anchor="ma")
            draw.text((x0, y0 - 40), "Vertical force Fz (µN)", fill=(92, 101, 110), font=font)
            required_force = 12.6e-6
            if ymin <= required_force <= ymax:
                required_y = y1 - (required_force - ymin) / (ymax - ymin) * (y1 - y0)
                for dash_x in range(x0, x1, 18):
                    draw.line((dash_x, required_y, min(dash_x + 9, x1), required_y),
                              fill=(75, 139, 94), width=2)
                draw.text((x1 - 8, required_y - 24), "required force 12.6 µN",
                          fill=(75, 139, 94), font=small, anchor="ra")
            progress = (frame + 1) / frames
            for trace, color in ((baseline, (33, 105, 172)), (reference, (196, 72, 44))):
                t0, t1 = trace[0][0], trace[-1][0]
                pts = []
                upto = max(2, min(len(trace), int(progress * len(trace))))
                for t, force in trace[:upto]:
                    phase = (t - t0) / (t1 - t0)
                    px = x0 + phase * (x1 - x0)
                    py = y1 - (force - ymin) / (ymax - ymin) * (y1 - y0)
                    pts.append((px, py))
                if len(pts) > 1:
                    draw.line(pts, fill=color, width=4)
            draw.line((1070, 165, 1125, 165), fill=(33, 105, 172), width=5)
            draw.text((1140, 151), "cycle-paper48 baseline", fill=(28, 37, 47), font=small)
            draw.line((1070, 195, 1125, 195), fill=(196, 72, 44), width=5)
            draw.text((1140, 181), "2022 reference outline", fill=(28, 37, 47), font=small)
            draw.text((70, 850), "Prescribed replay; force curves do not establish free-body hover.",
                      fill=(92, 101, 110), font=small)
            process.stdin.write(image.tobytes())
    finally:
        process.stdin.close()
    error = process.stderr.read().decode("utf-8", errors="replace") if process.stderr else ""
    if process.wait() != 0:
        destination.unlink(missing_ok=True)
        raise RuntimeError(f"ffmpeg {encoder} failed: {error.strip()}")
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        raise SystemExit("ffprobe executable was not found")
    info = subprocess.run([ffprobe, "-v", "error", "-count_frames", "-select_streams", "v:0",
                           "-show_entries", "stream=nb_read_frames,width,height,r_frame_rate",
                           "-of", "default=noprint_wrappers=1", str(destination)],
                          capture_output=True, text=True, check=True).stdout
    fields = dict(line.split("=", 1) for line in info.splitlines() if "=" in line)
    if fields.get("nb_read_frames") != str(frames) or fields.get("width") != str(WIDTH) or fields.get("height") != str(HEIGHT):
        raise RuntimeError(f"unexpected geometry chart stream metadata: {fields}")
    subprocess.run([ffmpeg, "-v", "error", "-i", str(destination), "-f", "null", "-"],
                   capture_output=True, check=True)
    print(f"{destination}: {fields['width']}x{fields['height']} {fields['r_frame_rate']} fps, "
          f"{frames} frames, {duration:.2f}s; full decode passed")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", nargs="*", help="optional case directory names to render")
    parser.add_argument("--alternate-mesh", type=Path,
                        help="generated local-Y 3.02 mm OBJ for free-reference cases")
    parser.add_argument("--geometry-chart-only", action="store_true",
                        help="regenerate only the cycle-geometry-check chart")
    args = parser.parse_args()
    requested = set(args.cases)
    cases = [item for item in CASES if not requested or item[0] in requested]
    alternate_cases = [item for item in ALTERNATE_CASES if item[0] in requested]
    unknown = requested - {item[0] for item in CASES + ALTERNATE_CASES}
    if unknown:
        parser.error(f"unknown case(s): {', '.join(sorted(unknown))}")
    if alternate_cases and not args.alternate_mesh:
        parser.error("--alternate-mesh is required for free-reference cases")
    if not requested and not args.geometry_chart_only:
        cases = CASES
    if args.geometry_chart_only:
        cases = []
        alternate_cases = []
    spec = importlib.util.spec_from_file_location("wingbeat_review_renderer", RENDERER_PATH)
    if spec is None or spec.loader is None:
        raise SystemExit(f"cannot load shared renderer: {RENDERER_PATH}")
    renderer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(renderer)
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise SystemExit("ffmpeg executable was not found")
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        raise SystemExit("ffprobe executable was not found")

    encoder = renderer.choose_encoder(ffmpeg)
    if encoder != "h264_nvenc":
        raise SystemExit("NVIDIA h264_nvenc is required for these review videos")
    print(f"MuJoCo {mujoco.__version__}; renderer OpenGL; ffmpeg encoder {encoder}")
    def render_cases(selected, configured, label_suffix):
        model, qadr, root_id, joint_ids, wing_ids, floor_id = configured
        try:
            for case, label in selected:
                trial_dir = REPORT / case
                trajectory, summary = trial_dir / "trajectory.csv", trial_dir / "summary.json"
                if not trajectory.is_file() or not summary.is_file():
                    raise SystemExit(f"missing finalized trajectory or summary under {trial_dir}")
                rows = renderer.load_rows(trajectory)
                dt = rows[1]["time_s"] - rows[0]["time_s"]
                zoom = renderer.cycle_window(rows)
                destination = trial_dir / "review.mp4"
                count, duration = renderer.encode(rows, f"{label} | {label_suffix} | dt {dt:g} s",
                                                  destination, model, qadr, joint_ids, root_id,
                                                  wing_ids, floor_id, zoom, ffmpeg, encoder)
                info = renderer.verify_video(destination, count)
                subprocess.run([ffmpeg, "-v", "error", "-i", str(destination), "-f", "null", "-"],
                               capture_output=True, check=True)
                print(f"{destination}: {info['width']}x{info['height']} {info['r_frame_rate']} fps, "
                      f"{count} frames, {duration:.2f}s; rows={len(rows)}, dt={dt:g}s; full decode passed")
        finally:
            del model

    if cases:
        render_cases(cases, renderer.configure_model(3.02), "wing 3.02 mm")
    if alternate_cases:
        # The generated alternate OBJ is already 3.02 mm along local Y; do not
        # pass wing_length_mm or it would be scaled a second time.
        render_cases(alternate_cases, renderer.configure_model(mesh_path=args.alternate_mesh),
                     "alternate outline | span 3.02 mm")
    if not requested or args.geometry_chart_only:
        render_geometry_chart(ffmpeg, encoder)


if __name__ == "__main__":
    main()
