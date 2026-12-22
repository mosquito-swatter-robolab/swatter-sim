"""Render all mosquito-wingbeat-03 review movies with measured wing geometry."""
from __future__ import annotations

import importlib.util
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports/mosquito-wingbeat-03"
RENDERER_PATH = ROOT / "tools/render_wingbeat_trial.py"
SETS = {"L250-main": 2.50, "L302-main": 3.02,
        "L250-refine": 2.50, "L302-refine": 3.02}


def main() -> None:
    spec = importlib.util.spec_from_file_location("wingbeat_review_renderer", RENDERER_PATH)
    if spec is None or spec.loader is None:
        raise SystemExit(f"cannot load shared renderer: {RENDERER_PATH}")
    renderer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(renderer)
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise SystemExit("ffmpeg executable was not found")

    encoder = renderer.choose_encoder(ffmpeg)
    print(f"MuJoCo {renderer.mujoco.__version__}; renderer OpenGL; ffmpeg encoder {encoder}")
    for set_name, wing_length_mm in SETS.items():
        model, qadr, root_id, joint_ids, wing_ids, floor_id = renderer.configure_model(wing_length_mm)
        try:
            for label in ("active", "off"):
                trial_dir = REPORT / set_name / label
                trajectory, summary_path = trial_dir / "trajectory.csv", trial_dir / "summary.json"
                if not trajectory.is_file() or not summary_path.is_file():
                    raise SystemExit(f"missing finalized {label} trajectory or summary under {trial_dir}")
                summary = json.loads(summary_path.read_text(encoding="utf-8"))
                if summary.get("trial") != label:
                    raise RuntimeError(f"{summary_path} trial label does not match directory")
                rows = renderer.load_rows(trajectory)
                dt = rows[1]["time_s"] - rows[0]["time_s"]
                zoom = renderer.cycle_window(rows)
                display_label = f"{set_name} | wing {wing_length_mm:.2f} mm | dt {dt:g} s | {label}"
                destination = trial_dir / "review.mp4"
                count, duration = renderer.encode(rows, display_label, destination, model, qadr,
                                                  joint_ids, root_id, wing_ids, floor_id,
                                                  zoom, ffmpeg, encoder)
                info = renderer.verify_video(destination, count)
                print(f"{destination}: {info['width']}x{info['height']} {info['r_frame_rate']} fps, "
                      f"{count} frames, {duration:.2f}s; rows={len(rows)}, dt={dt:g}s")
        finally:
            del model


if __name__ == "__main__":
    main()
