"""Render the four wingbeat-05 fixed/feedback review trials."""
from __future__ import annotations

import argparse
import csv
import importlib.util
import math
import shutil
import subprocess
from pathlib import Path

import mujoco

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports/mosquito-wingbeat-05"
RENDERER_PATH = ROOT / "tools/render_wingbeat_trial.py"
REFERENCE_MESH = REPORT.parent / "mosquito-wingbeat-04/source/reference-wing.obj"
CASES = (
    "fixed",
    "feedback",
    "fixed-refine",
    "feedback-refine",
)
PILOT_CASES = {
    "pilot-fixed": (REPORT / "attempts/initial-gains/fixed/active", "FIXED WING KINEMATICS"),
    "pilot-feedback": (REPORT / "attempts/initial-gains/feedback/active", "WING-ONLY FEEDBACK"),
    "attempt-feedback": (REPORT / "attempts/endpoint-jump/feedback/active", "DISCARDED | final-step indexing error | WING-ONLY FEEDBACK"),
    "attempt-feedback-refine": (REPORT / "attempts/endpoint-jump/feedback-refine/active", "DISCARDED | final-step indexing error | WING-ONLY FEEDBACK"),
}
MAX_RENDER_ROWS = 6_000
PRESERVE_HEAD_ROWS = 2_000
PRESERVE_TAIL_ROWS = 1_500


def load_render_rows(renderer, trajectory: Path):
    """Use the shared loader normally; stream-subsample very large traces."""
    with trajectory.open("r", encoding="utf-8-sig", newline="") as handle:
        count = sum(1 for _ in handle) - 1
    if count <= MAX_RENDER_ROWS:
        return renderer.load_rows(trajectory)

    # Keep regularly spaced recorded states across the run and every state in
    # the ending window, where controller target transitions are most likely.
    required = ["time_s", "x_m", "y_m", "z_m", "q_w", "q_x", "q_y", "q_z", "contact"]
    required += [f"wing_{side}_{joint}_rad" for side in "LR"
                 for joint in ("stroke", "deviation", "feather")]
    head_end = min(count, PRESERVE_HEAD_ROWS)
    tail_start = max(head_end, count - PRESERVE_TAIL_ROWS)
    middle_slots = max(1, MAX_RENDER_ROWS - head_end - (count - tail_start))
    stride = max(1, math.ceil((tail_start - head_end) / middle_slots))
    rows = []
    previous_time = -math.inf
    with trajectory.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        missing = [name for name in required if name not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"{trajectory} is missing required columns: {', '.join(missing)}")
        for index, raw in enumerate(reader):
            try:
                time_s = float(raw["time_s"])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{trajectory}: row {index + 2} has invalid time_s") from exc
            if not math.isfinite(time_s) or time_s <= previous_time:
                raise ValueError(f"{trajectory}: time_s must be finite and strictly increasing")
            previous_time = time_s
            if index >= head_end and index < tail_start and (index - head_end) % stride != 0:
                continue
            try:
                row = {name: float(raw[name]) for name in required}
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{trajectory}: row {index + 2} has a nonnumeric required value") from exc
            if not all(math.isfinite(value) for value in row.values()):
                raise ValueError(f"{trajectory}: row {index + 2} has a non-finite required value")
            rows.append(row)
    if len(rows) < 2:
        raise ValueError(f"{trajectory} needs at least two recorded states")
    print(f"streamed {count} states; rendering {len(rows)} recorded samples")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    choices = (*CASES, *PILOT_CASES)
    parser.add_argument("cases", nargs="*", choices=choices,
                        help="optional trial directories to render")
    args = parser.parse_args()
    selected = args.cases or list(CASES)
    if not REFERENCE_MESH.is_file():
        raise SystemExit(f"missing actual reference mesh: {REFERENCE_MESH}")

    spec = importlib.util.spec_from_file_location("wingbeat_review_renderer", RENDERER_PATH)
    if spec is None or spec.loader is None:
        raise SystemExit(f"cannot load shared renderer: {RENDERER_PATH}")
    renderer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(renderer)
    # Two-second feedback traces are shown as 10-second videos to keep
    # reviews quick while retaining an intelligible motion timeline.
    renderer.PLAYBACK_SLOWDOWN = 5.0

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise SystemExit("ffmpeg executable was not found")
    if not shutil.which("ffprobe"):
        raise SystemExit("ffprobe executable was not found")
    encoder = renderer.choose_encoder(ffmpeg)
    if encoder != "h264_nvenc":
        raise SystemExit("NVIDIA h264_nvenc is required for these review videos")

    # The reference OBJ already carries its physical scale. Do not provide
    # wing_length_mm here: configure_model would scale the mesh a second time.
    model, qadr, root_id, joint_ids, wing_ids, floor_id = renderer.configure_model(
        mesh_path=REFERENCE_MESH
    )
    print(f"MuJoCo {mujoco.__version__}; renderer OpenGL; ffmpeg encoder {encoder}")
    try:
        for case in selected:
            pilot = case in PILOT_CASES
            trial_dir, base_label = PILOT_CASES[case] if pilot else (
                REPORT / case / "active",
                "FIXED WING KINEMATICS" if case.startswith("fixed") else "WING-ONLY FEEDBACK",
            )
            trajectory = trial_dir / "trajectory.csv"
            summary = trial_dir / "summary.json"
            if not trajectory.is_file() or not summary.is_file():
                raise SystemExit(f"missing finalized trajectory or summary under {trial_dir}")
            rows = load_render_rows(renderer, trajectory)
            zoom = renderer.cycle_window(rows)
            prefix = "PILOT | " if case.startswith("pilot-") else ("" if pilot else "")
            label = f"{prefix}{base_label} | {case} | active | actual reference mesh"
            destination = trial_dir / "review.mp4"
            count, duration = renderer.encode(
                rows, label, destination, model, qadr, joint_ids, root_id,
                wing_ids, floor_id, zoom, ffmpeg, encoder,
            )
            info = renderer.verify_video(destination, count)
            subprocess.run([ffmpeg, "-v", "error", "-i", str(destination), "-f", "null", "-"],
                           capture_output=True, check=True)
            print(f"{destination}: {info['width']}x{info['height']} {info['r_frame_rate']} fps, "
                  f"{count} frames, {duration:.2f}s; rows={len(rows)}; full decode passed")
    finally:
        del model


if __name__ == "__main__":
    main()
