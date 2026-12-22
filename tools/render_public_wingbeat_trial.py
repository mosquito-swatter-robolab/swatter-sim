"""Render the public wingbeat-02 trial sets with the shared review renderer.

Run from the simulator root with its .venv active:
    python tools/render_public_wingbeat_trial.py

Only wingbeat-02 reports are read or written. Each available active/off CSV
and summary pair receives a review.mp4 beside its source files.
"""
from __future__ import annotations

import importlib.util
import argparse
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports/mosquito-wingbeat-02"
RENDERER_PATH = ROOT / "tools/render_wingbeat_trial.py"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sets",
        nargs="+",
        choices=("main", "refine", "mass-corrected", "mass-corrected-refine"),
        default=("main", "refine"),
        help="report sets to render (default: main refine)",
    )
    args = parser.parse_args()
    if not RENDERER_PATH.is_file():
        raise SystemExit(f"missing shared renderer: {RENDERER_PATH}")
    spec = importlib.util.spec_from_file_location("wingbeat_review_renderer", RENDERER_PATH)
    if spec is None or spec.loader is None:
        raise SystemExit(f"cannot load shared renderer: {RENDERER_PATH}")
    renderer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(renderer)

    if not renderer.MODEL_PATH.is_file():
        raise SystemExit(f"missing MJCF model: {renderer.MODEL_PATH}")
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise SystemExit("ffmpeg executable was not found")

    model, qadr, root_id, joint_ids, wing_ids, floor_id = renderer.configure_model()
    encoder = renderer.choose_encoder(ffmpeg)
    print(f"MuJoCo {renderer.mujoco.__version__}; renderer OpenGL; ffmpeg encoder {encoder}")
    found = False
    for set_name in args.sets:
        for label in ("active", "off"):
            trial_dir = REPORT / set_name / label
            trajectory = trial_dir / "trajectory.csv"
            summary_path = trial_dir / "summary.json"
            if not trajectory.is_file() and not summary_path.is_file():
                continue
            if not trajectory.is_file() or not summary_path.is_file():
                raise SystemExit(f"incomplete {set_name}/{label}: expected trajectory.csv and summary.json")
            found = True
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            if summary.get("trial") != label:
                raise RuntimeError(f"{summary_path} trial label does not match directory")
            rows = renderer.load_rows(trajectory)
            zoom = renderer.cycle_window(rows)
            destination = trial_dir / "review.mp4"
            # The shared frame overlay prints its label as the trial identifier.
            # Include the report set so main/refine outputs cannot be mistaken
            # for the older wingbeat-01 "final" recording.
            display_label = f"{set_name} {label}"
            count, duration = renderer.encode(rows, display_label, destination, model, qadr, joint_ids,
                                              root_id, wing_ids, floor_id, zoom, ffmpeg, encoder)
            info = renderer.verify_video(destination, count)
            sim_duration = rows[-1]["time_s"] - rows[0]["time_s"]
            print(f"{destination}: {info['width']}x{info['height']} {info['r_frame_rate']} fps, "
                  f"{count} frames, {duration:.2f}s; rows={len(rows)}, sim={sim_duration:.6f}s")
    if not found:
        raise SystemExit(f"no wingbeat-02 active/off trajectory and summary pairs found under {REPORT}")


if __name__ == "__main__":
    main()
