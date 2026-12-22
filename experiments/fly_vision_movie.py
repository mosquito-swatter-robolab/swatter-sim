"""Render vision-flight trajectories with eye images and measured neural traces."""
from __future__ import annotations
import json
from pathlib import Path
from typing import Any
import numpy as np


def validate_alignment(frames: list[dict[str, Any]], eye_pose_xyz: np.ndarray,
                       eye_pose_yaw: np.ndarray) -> None:
    """Require every image and sensory input to match the preceding body pose."""
    if len(eye_pose_xyz) != len(frames) or len(eye_pose_yaw) != len(frames):
        raise ValueError("eye image pose count does not match flight frame count")
    for index, frame in enumerate(frames):
        prior = frames[max(0, index - 1)]
        if not np.allclose(eye_pose_xyz[index], prior["xyz_m"], rtol=0, atol=1e-10):
            raise ValueError(f"eye image {index}: captured at unexpected body position")
        if abs(float(eye_pose_yaw[index]) - float(prior["yaw_rad"])) > 1e-10:
            raise ValueError(f"eye image {index}: captured at unexpected body yaw")
        if index and (not np.allclose(frame.get("vision_input_pose_xyz_m", []), prior["xyz_m"], rtol=0, atol=1e-10)
                      or abs(float(frame.get("vision_input_pose_yaw_rad", float("nan"))) - float(prior["yaw_rad"])) > 1e-10):
            raise ValueError(f"retina input at frame {index} is not aligned to the previous body pose")


def _pop_trace(frames, label: str, field: str, side_i: int | None = None):
    values = [float("nan")]
    for frame in frames[1:]:
        if field == "retina":
            record = frame.get("retina")
            key = label
            if not isinstance(record, dict) or key not in record.get("mean_spikes_per_cell", {}):
                raise ValueError(f"missing measured retina spike field {key}")
            values.append(float(record["mean_spikes_per_cell"][key]))
        elif field == "dn":
            if label not in frame.get("dn_type_means", {}):
                raise ValueError(f"missing frozen DN spike field {label}")
            values.append(float(frame["dn_type_means"][label][side_i]))
        elif field == "orn":
            cells = frame.get(label)
            if not isinstance(cells, list) or not cells:
                raise ValueError(f"missing measured ORN spike field {label}")
            values.append(float(np.mean(np.asarray(cells, dtype=float))))
    result = np.asarray(values, dtype=float)
    if not np.all(np.isfinite(result[1:])):
        raise ValueError(f"nonfinite measured values in population trace {label}")
    return result


def render_trial(document: dict[str, Any], output: Path) -> Path:
    import multiseed_dn as renderer
    import dp1m_movie as movie
    from PIL import Image, ImageDraw

    if document.get("experiment_id") != "fly-vision-radial-flight":
        raise ValueError("record is not a fly-vision flight")
    frames = document.get("frames", [])
    result = document.get("result", {})
    if document.get("status") != "duration_reached" or result.get("complete") is not True or len(frames) != result.get("expected_frames"):
        raise ValueError(f"refusing incomplete or prematurely terminated flight: status={document.get('status')} frames={len(frames)}/{result.get('expected_frames')}")
    metadata = document.get("metadata", {})
    mode = document.get("mode")
    if mode not in ("vision", "uniform") or metadata.get("vision", {}).get("mode") != mode:
        raise ValueError("mode metadata mismatch between trial and vision configuration")
    expected_semantics = ("per-eye captured RGB is sampled through v2 Voronoi local luminance receptive fields" if mode == "vision" else
                          "binocular grand-mean luminance is applied equally to both eyes; captured images are reference only")
    if metadata.get("vision", {}).get("mode_semantics") != expected_semantics:
        raise ValueError("mode semantics metadata is missing or inconsistent")
    if metadata.get("vision", {}).get("uniform_images_are_reference_only") is not (mode == "uniform"):
        raise ValueError("uniform image-display metadata is inconsistent")
    image_path = Path(metadata.get("vision", {}).get("eye_image_npz", ""))
    if not image_path.is_absolute():
        image_path = Path(__file__).resolve().parents[1] / image_path
    if not image_path.is_file():
        raise FileNotFoundError(f"missing recorded eye images: {image_path}")
    with np.load(image_path) as archive:
        left_eye, right_eye = archive["left"].copy(), archive["right"].copy()
        eye_pose_xyz, eye_pose_yaw = archive["capture_pose_xyz_m"].copy(), archive["capture_pose_yaw_rad"].copy()
    if len(left_eye) != len(frames) or len(right_eye) != len(frames):
        raise ValueError("eye image count does not match pose frame count")
    validate_alignment(frames, eye_pose_xyz, eye_pose_yaw)

    groups = []
    for pop in ("R1-6", "L1", "L2", "DNbe001", "DNge133"):
        groups.append((pop, [(_pop_trace(frames, f"{pop}_left", "retina"), movie.BLUE, "L"),
                             (_pop_trace(frames, f"{pop}_right", "retina"), movie.ORANGE, "R")]))
    for pop in metadata.get("frozen_candidate_order", []):
        groups.append((f"Frozen {pop}", [(_pop_trace(frames, pop, "dn", 0), movie.BLUE, "L"),
                                         (_pop_trace(frames, pop, "dn", 1), movie.ORANGE, "R")]))
    groups.append(("ORNs", [(_pop_trace(frames, "orn_spikes_left_per_cell", "orn"), movie.BLUE, "L"),
                            (_pop_trace(frames, "orn_spikes_right_per_cell", "orn"), movie.ORANGE, "R")]))
    if len(groups) > 8:
        raise ValueError(f"too many measured populations for panel layout: {len(groups)}")

    mapped_frames = [{"t": f["t_s"], "xyz": f["xyz_m"], "yaw": f["yaw_rad"],
                      "qpos": f["fly_qpos"], "counts": [0.0] * 4,
                      "dp": f.get("pool_LR", [0.0, 0.0]), "cmd": f.get("cmd_yaw_rate_rad_s", 0.0)} for f in frames]
    mapped = {"candidate_type": "Fly visual control / frozen DN pool", "seed": document["seed"],
              "odor_side": document["condition"], "condition_label": document.get("condition_label"),
              "candidate_cell_count": {"left": 0, "right": 0}, "fruit_gap": {}, "frames": mapped_frames}
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.stem}-render.json")
    temporary.write_text(json.dumps(mapped, allow_nan=False), encoding="utf-8")
    old_make_frame, old_steps = renderer._make_frame, renderer.STEPS
    renderer.STEPS = len(frames) - 1

    def frame_with_vision(raw: dict[str, Any], arrays: dict[str, Any], index: int, fly: Any, label: str):
        image = old_make_frame(raw, arrays, index, fly, label)
        draw = ImageDraw.Draw(image)
        draw.rectangle((22, 650, 1418, 879), fill=movie.BG, outline=movie.GRID, width=2)
        display = ("UNIFORM: equal shared luminance applied; eye images are reference only" if mode == "uniform"
                   else "VISION: v2 Voronoi local luminance at mapped columns in each eye")
        draw.text((40, 657), f"{display} · condition={document['condition']}", font=movie.F[13], fill=movie.INK)
        for x, eye, title in ((40, left_eye[index], "CAPTURED LEFT EYE"), (205, right_eye[index], "CAPTURED RIGHT EYE")):
            draw.text((x, 682), title, font=movie.F[11], fill=movie.MUTED)
            image.paste(Image.fromarray(eye).resize((144, 96)), (x, 699))
        chart_left, chart_top, chart_w, chart_h = 425, 690, 242, 75
        for ci, (title, series) in enumerate(groups):
            col, row_i = ci % 4, ci // 4
            left, top = chart_left + col * chart_w, chart_top + row_i * chart_h
            right, bottom = left + chart_w - 8, top + 58
            draw.text((left, top), title, font=movie.F[11], fill=movie.INK)
            draw.text((left, top + 13), "spikes/cell/10ms", font=movie.F[11], fill=movie.MUTED)
            x0, x1, y0, y1 = left + 32, right, top + 27, bottom
            draw.rectangle((x0, y0, x1, y1), outline=movie.GRID)
            finite = np.concatenate([v[np.isfinite(v)] for v, _, _ in series])
            ymax = max(0.01, float(np.max(finite)) * 1.15) if finite.size else 0.01
            draw.text((left + 1, y0), f"0-{ymax:.2g}", font=movie.F[11], fill=movie.MUTED)
            last = max(1, len(frames) - 1)
            for si, (values, color, side) in enumerate(series):
                lx = x0 + 2 + si * 38
                draw.line((lx, top + 19, lx + 10, top + 19), fill=color, width=2)
                draw.text((lx + 12, top + 14), side, font=movie.F[11], fill=movie.INK)
                pts = [(x0 + i / last * (x1 - x0), y1 - min(ymax, float(values[i])) / ymax * (y1 - y0))
                       for i in range(1, min(index, len(values) - 1) + 1) if np.isfinite(values[i])]
                if len(pts) > 1:
                    draw.line(pts, fill=color, width=2)
        now = frames[index]
        draw.text((40, 840), f"t={now['t_s']:.2f}s · yaw={now['yaw_rad']:+.3f} rad · yaw command={now.get('cmd_yaw_rate_rad_s', 0):+.3f} rad/s · actual Flybody qpos · no contact · no forced DN spikes",
                  font=movie.F[11], fill=movie.INK)
        return image

    renderer._make_frame = frame_with_vision
    try:
        with renderer.Logger(output.with_suffix(".render.log"), mode="w") as log:
            renderer._render_one(temporary, output, mapped["candidate_type"], log)
    except Exception:
        output.unlink(missing_ok=True)
        raise
    finally:
        renderer._make_frame, renderer.STEPS = old_make_frame, old_steps
        temporary.unlink(missing_ok=True)
    return output
