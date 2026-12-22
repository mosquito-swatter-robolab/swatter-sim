"""Render complete radial blank-flight records with recorded pose and spikes.

Uses the established multiseed renderer, including its NVIDIA NVENC probe and
portable encoder fallback. No trajectory or neural values are synthesized.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


def _map_record(document: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if document.get("experiment_id") != "radial-blank-frozen-dn-flight":
        raise ValueError("trial is not a radial blank-flight record")
    frames = document.get("frames")
    if not isinstance(frames, list) or len(frames) < 2:
        raise ValueError("trial has no complete pose/activity frames")
    meta, result = document.get("metadata", {}), document.get("result", {})
    expected = int(result.get("expected_frames", 0))
    if result.get("complete") is not True or len(frames) != expected:
        raise ValueError(f"refusing incomplete trial: {len(frames)} of {expected} frames")
    condition = document.get("condition")
    if condition not in ("left", "right", "blank"):
        raise ValueError(f"unknown trial condition: {condition!r}")
    if condition == "blank" and (meta.get("source_xyz_m") is not None or meta.get("source_offset_m") is not None):
        raise ValueError("blank record invents an odor source")
    names = list(meta.get("frozen_candidate_order", []))
    if not 1 <= len(names) <= 2:
        raise ValueError("record has no selected frozen DN types")
    if any(not isinstance(f.get("fly_qpos"), list) or not f.get("dn_type_means") for f in frames[1:]):
        raise ValueError("record lacks actual Flybody pose or DN activity")
    mapped_frames = []
    for frame in frames:
        pool = frame.get("pool_LR", [0.0, 0.0])
        mapped_frames.append({
            "t": frame["t_s"], "xyz": frame["xyz_m"], "yaw": frame["yaw_rad"],
            "qpos": frame.get("fly_qpos"), "counts": [0.0, 0.0, 0.0, 0.0],
            "dp": pool, "cmd": frame.get("cmd_yaw_rate_rad_s", 0.0),
        })
    mapped = {
        "candidate_type": "Frozen DN pool (raw per-type means)",
        "seed": document.get("seed"), "odor_side": condition,
        "condition_label": document.get("condition_label"),
        "candidate_cell_count": {side: sum(len(meta["frozen_candidate_ids"][name][side]) for name in names)
                                 for side in ("left", "right")},
        "fruit_gap": {"first_entry_s": result.get("entry_time_s_by_side"),
                      "first_entry_side": result.get("first_entry_side"),
                      "minimum_surface_gap_m": result.get("minimum_gap_m"),
                      "entry_threshold_m": meta.get("threshold_m"),
                      "result": result.get("outcome")},
        "frames": mapped_frames,
    }
    return mapped, frames


def render_trial(document: dict[str, Any], output: Path) -> Path:
    import multiseed_dn as renderer
    import dp1m_movie as movie
    from PIL import ImageDraw

    mapped, shown = _map_record(document)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.stem}-render.json")
    temporary.write_text(json.dumps(mapped, allow_nan=False), encoding="utf-8")
    old_make_frame, old_steps = renderer._make_frame, renderer.STEPS
    renderer.STEPS = len(shown) - 1
    def activity_frame(raw: dict[str, Any], arrays: dict[str, Any], index: int,
                       fly: Any, label: str):
        image = old_make_frame(raw, arrays, index, fly, label)
        draw = ImageDraw.Draw(image)
        draw.rectangle((22, 668, 1418, 879), fill=movie.BG, outline=movie.GRID, width=2)
        condition = str(document["condition"])
        caption = ("BLANK · two odorless banana targets · no odor source · antenna input 0 / 0"
                   if condition == "blank" else f"{condition.upper()} odor-side flight · fruit target shown")
        draw.text((40, 675), caption, font=movie.F[15], fill=movie.INK)
        draw.text((40, 699), "Measured neural activity per 10 ms bin", font=movie.F[13], fill=movie.MUTED)
        current = shown[:index + 1]
        all_frames = shown
        orn = np.asarray([[float(f["orn_rate_left_hz"]), float(f["orn_rate_right_hz"])] for f in all_frames])
        pool = np.asarray([f.get("pool_LR", [0.0, 0.0]) for f in all_frames], dtype=float)
        pn_names = list(all_frames[0].get("pn_type_means", {}))
        pn_name = "DP1m_adPN" if "DP1m_adPN" in pn_names else (pn_names[0] if pn_names else None)
        pn = np.asarray([f.get("pn_type_means", {}).get(pn_name, [0.0, 0.0]) for f in all_frames], dtype=float)
        definitions = [
            ("ORN firing rate", "spikes/s/cell", orn, max(1.0, float(np.max(orn)) * 1.1)),
            (f"{pn_name or 'PN'} activity", "mean spikes/cell/bin", pn, max(1.0, float(np.max(pn)) * 1.1)),
            ("Frozen DN pool", "raw summed mean spikes/bin", pool, max(0.01, float(np.max(pool)) * 1.1)),
        ]
        times = np.asarray([float(f["t_s"]) for f in current])
        total_duration = max(float(shown[-1]["t_s"]), 0.01)
        panel_x = ((34, 480), (499, 945), (964, 1410))
        top, bottom = 729, 833
        for (title, unit, values, ymax), (left, right) in zip(definitions, panel_x):
            draw.text((left + 4, 710), title, font=movie.F[13], fill=movie.INK)
            draw.text((left + 4, 724), unit, font=movie.F[11], fill=movie.MUTED)
            x0, x1 = left + 42, right - 5
            draw.rectangle((x0, top, x1, bottom), outline=movie.GRID)
            for tick in np.linspace(0.0, ymax, 4):
                y = bottom - float(tick) / ymax * (bottom - top)
                draw.line((x0, y, x1, y), fill=movie.GRID)
                draw.text((x0 - 4, y), f"{tick:.2g}", font=movie.F[11], fill=movie.MUTED, anchor="rm")
            for tick in np.linspace(0.0, total_duration, 4):
                x = x0 + float(tick) / total_duration * (x1 - x0)
                draw.line((x, top, x, bottom), fill=movie.GRID)
                draw.text((x, bottom + 3), f"{tick:.1f}s", font=movie.F[11], fill=movie.MUTED, anchor="ma")
            values_now = values[:index + 1]
            for side_i, color in enumerate((movie.BLUE, movie.ORANGE)):
                pts = [(x0 + float(times[j]) / total_duration * (x1 - x0),
                        bottom - float(values_now[j, side_i]) / ymax * (bottom - top))
                       for j in range(len(values_now))]
                if len(pts) > 1:
                    draw.line(pts, fill=color, width=3)
            draw.line((x0 + 4, 704, x0 + 24, 704), fill=movie.BLUE, width=3)
            draw.text((x0 + 28, 697), "L", font=movie.F[11], fill=movie.INK)
            draw.line((x0 + 53, 704, x0 + 73, 704), fill=movie.ORANGE, width=3)
            draw.text((x0 + 77, 697), "R", font=movie.F[11], fill=movie.INK)
        now = shown[index]
        draw.text((80, 857), f"actual DN L/R {pool[index,0]:.4g}/{pool[index,1]:.4g} spikes/bin · "
                  f"yaw command {float(now.get('cmd_yaw_rate_rad_s', 0.0)):+.3f} rad/s · "
                  "no forced spikes · full 5 s record", font=movie.F[11], fill=movie.INK)
        return image

    renderer._make_frame = activity_frame
    try:
        with renderer.Logger(output.with_suffix(".render.log"), mode="w") as log:
            # _render_one probes h264_nvenc first and records its encoder choice.
            renderer._render_one(temporary, output, mapped["candidate_type"], log)
    except Exception:
        output.unlink(missing_ok=True)
        raise
    finally:
        renderer._make_frame, renderer.STEPS = old_make_frame, old_steps
        temporary.unlink(missing_ok=True)
    return output





