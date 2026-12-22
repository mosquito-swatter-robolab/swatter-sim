"""Render a radial-DN trial with measured activity and the recorded Flybody pose.

Usage::
    python experiments/radial_dn_movie.py --seed 107 --side left

The saved JSON remains the complete five-second record. The movie stops at the
first 2 cm fruit entry, or shows the full record when no entry occurred.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments"
for _path in (ROOT, EXP):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import radial_dn


def _movie_payload(document: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if document.get("experiment_id") != "radial-dn-frozen-approach":
        raise ValueError("trial is not a frozen radial-DN record")
    frames = document.get("frames")
    if not isinstance(frames, list) or not frames:
        raise ValueError("trial has no recorded frames")
    result = document.get("result", {})
    entry_time = result.get("entry_time_s")
    if entry_time is None:
        shown = frames
    else:
        shown = [frame for frame in frames if float(frame["t_s"]) <= float(entry_time) + 1e-10]
        if not shown:
            shown = [frames[0]]
    meta = document["metadata"]
    counts = meta.get("candidate_cell_count", {})
    dn_names = list(meta.get("frozen_candidate_order", []))
    if not dn_names:
        dn_names = list(frames[0].get("dn_type_means", {}))
    frozen_ids = meta.get("frozen_candidate_ids", {})
    count_lr = {
        side: sum(int(counts.get(name, {}).get(side, len(frozen_ids.get(name, {}).get(side, []))))
                  for name in dn_names)
        for side in ("left", "right")
    }
    mapped = {
        "candidate_type": "Frozen five-type DN pool",
        "seed": document.get("seed"),
        "odor_side": document.get("side"),
        "candidate_cell_count": count_lr,
        "fruit_gap": {
            "first_entry_s": result.get("entry_time_s_by_side"),
            "first_entry_side": result.get("first_entry_side"),
            "minimum_surface_gap_m": result.get("minimum_gap_m"),
            "entry_threshold_m": float(meta.get("threshold_m", 0.02)),
            "result": result.get("outcome", result.get("choice", "unknown")),
        },
        "frames": [
            {"t": f["t_s"], "xyz": f["xyz_m"], "yaw": f["yaw_rad"], "qpos": f.get("fly_qpos"),
             "counts": [0.0, 0.0], "dp": [0.0, 0.0], "cmd": f.get("cmd_yaw_rate_rad_s", 0.0)}
            for f in shown
        ],
    }
    return mapped, shown


def render_trial(document: dict[str, Any], output: Path) -> Path:
    """Render one trial via the existing NVIDIA-preferred multiseed pipeline."""
    import multiseed_dn as renderer
    import dp1m_movie as movie
    from PIL import ImageDraw

    mapped, shown = _movie_payload(document)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.stem}-render.json")
    temporary.write_text(json.dumps(mapped, allow_nan=False), encoding="utf-8")
    old_make_frame, old_steps = renderer._make_frame, renderer.STEPS
    renderer.STEPS = len(shown) - 1

    def radial_dn_frame(raw: dict[str, Any], arrays: dict[str, Any], index: int,
                        fly: Any, label: str):
        image = old_make_frame(raw, arrays, index, fly, label)
        draw = ImageDraw.Draw(image)
        draw.rectangle((22, 668, 1418, 879), fill=movie.BG, outline=movie.GRID, width=2)
        draw.text((40, 676), "Measured neural activity per 10 ms bin", font=movie.F[15], fill=movie.INK)

        current = shown[:index + 1]
        times = np.asarray([float(frame["t_s"]) for frame in current], dtype=float)
        orn = np.asarray([[float(frame["orn_rate_left_hz"]), float(frame["orn_rate_right_hz"])]
                          for frame in current], dtype=float)
        pool = np.asarray([frame.get("pool_LR", [0.0, 0.0]) for frame in current], dtype=float)
        dn_names = list(current[-1].get("dn_type_scaled", {})) if current else []
        all_frames = shown
        available_pn = list(all_frames[0].get("pn_type_means", {}))
        pn_name = "DP1m_adPN" if "DP1m_adPN" in available_pn else (
            "DM1_lPN" if "DM1_lPN" in available_pn else (available_pn[0] if available_pn else None))
        pn_full = np.asarray([frame.get("pn_type_means", {}).get(pn_name, [0.0, 0.0])
                              for frame in all_frames], dtype=float) if pn_name else np.zeros((len(all_frames), 2))
        orn_full = np.asarray([[float(frame["orn_rate_left_hz"]), float(frame["orn_rate_right_hz"])]
                               for frame in all_frames], dtype=float)
        pool_full = np.asarray([frame.get("pool_LR", [0.0, 0.0]) for frame in all_frames], dtype=float)

        # Keep each signal family's scale independent so low-amplitude DN
        # activity remains visible beside ORN/PN rates.
        panel_defs = [
            ("ORN firing rate", "spikes/s/cell", orn_full, current, max(1.0, float(np.max(orn_full)) * 1.10),
             (movie.BLUE, movie.ORANGE)),
            (f"{pn_name or 'PN'} activity", "mean spikes/cell/bin", pn_full, current,
             max(1.0, float(np.max(pn_full)) * 1.10), (movie.BLUE, movie.ORANGE)),
            ("Frozen DN pool", "normalized counts/bin", pool_full, current,
             max(0.01, float(np.max(pool_full)) * 1.10), (movie.BLUE, movie.ORANGE)),
        ]
        panel_x = ((34, 480), (499, 945), (964, 1410))
        chart_top, chart_bottom = 716, 824
        shown_duration = max(float(shown[-1]["t_s"]), 0.01)
        for (title, unit, full_values, _prefix, ymax, colors), (left, right) in zip(panel_defs, panel_x):
            draw.text((left + 4, 695), title, font=movie.F[13], fill=movie.INK)
            draw.text((left + 4, 710), unit, font=movie.F[11], fill=movie.MUTED)
            gx0, gx1 = left + 42, right - 5
            draw.rectangle((gx0, chart_top, gx1, chart_bottom), outline=movie.GRID)
            for tick in np.linspace(0.0, ymax, 4):
                yy = chart_bottom - float(tick) / ymax * (chart_bottom - chart_top)
                draw.line((gx0, yy, gx1, yy), fill=movie.GRID)
                draw.text((gx0 - 4, yy), f"{tick:.2g}", font=movie.F[11], fill=movie.MUTED, anchor="rm")
            for tick in np.linspace(0.0, shown_duration, 4):
                xx = gx0 + float(tick) / shown_duration * (gx1 - gx0)
                draw.line((xx, chart_top, xx, chart_bottom), fill=movie.GRID)
                draw.text((xx, chart_bottom + 4), f"{tick:.2f}", font=movie.F[11], fill=movie.MUTED, anchor="ma")
            values = full_values[:index + 1]
            for side_i, color in enumerate(colors):
                points = [(gx0 + float(times[j]) / shown_duration * (gx1 - gx0),
                           chart_bottom - float(values[j, side_i]) / ymax * (chart_bottom - chart_top))
                          for j in range(len(values))]
                if len(points) > 1:
                    draw.line(points, fill=color, width=3)
            draw.line((gx0 + 4, 699, gx0 + 24, 699), fill=movie.BLUE, width=3)
            draw.text((gx0 + 28, 692), "L", font=movie.F[11], fill=movie.INK)
            draw.line((gx0 + 53, 699, gx0 + 73, 699), fill=movie.ORANGE, width=3)
            draw.text((gx0 + 77, 692), "R", font=movie.F[11], fill=movie.INK)
        pool_now = current[-1].get("pool_LR", [0.0, 0.0])
        cmd = float(current[-1].get("cmd_yaw_rate_rad_s", 0.0))
        draw.text((80, 853), f"DN pool L/R {float(pool_now[0]):.4f}/{float(pool_now[1]):.4f} normalized counts/bin"
                  f"   ·   yaw command {cmd:+.3f} rad/s   ·   robot off, no forced DN spikes",
                  font=movie.F[11], fill=movie.INK)
        return image

    renderer._make_frame = radial_dn_frame
    try:
        with renderer.Logger(output.with_suffix(".render.log"), mode="w") as log:
            renderer._render_one(temporary, output, "Frozen five-type DN pool", log)
    except Exception:
        output.unlink(missing_ok=True)
        raise
    finally:
        renderer._make_frame, renderer.STEPS = old_make_frame, old_steps
        temporary.unlink(missing_ok=True)
    return output


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=radial_dn.SEEDS, required=True)
    parser.add_argument("--side", choices=radial_dn.SIDES, required=True)
    parser.add_argument("--out-dir", type=Path, default=radial_dn.OUT)
    args = parser.parse_args(argv)
    source = radial_dn.trial_path(args.seed, args.side, args.out_dir)
    if not source.is_file():
        print(f"ERROR missing trial record: {source}", file=sys.stderr)
        return 1
    document = json.loads(source.read_text(encoding="utf-8"))
    output = args.out_dir / f"s{args.seed}-{args.side}.mp4"
    render_trial(document, output)
    print(json.dumps({"trial_id": document.get("trial_id"), "video": str(output)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
