"""Paired public FlyBody runs in the bedroom scene (fruit vs virtual CO2).

This is an identity-equivalence adapter experiment. The CO2 instrument is a
synthetic mapping of the upstream dimensionless odor field to arbitrary units
and back; it does not model host sensing, gas transport, or mosquito behavior.
"""
from __future__ import annotations

import argparse
import csv
import inspect
import json
import math
import os
from pathlib import Path
import shutil
import sys


PROJECT = Path(__file__).resolve().parents[1]
UPSTREAM = PROJECT / "reports" / "upstream-odor-navigation"
SRC = UPSTREAM / "src"
SYNTHETIC_SCALE = 2**20
TARGET_CM = (24.0, -5.0, 0.1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True,
                        help="new or empty output directory for both paired runs")
    parser.add_argument("--mode", choices=("paired", "co2-only"), default="paired",
                        help="run both conditions, or retry CO2 while preserving earlier artifacts")
    parser.add_argument("--fruit-summary", type=Path,
                        help="verified fruit summary required for --mode co2-only")
    args = parser.parse_args()
    output = args.output.resolve()
    if args.mode == "paired":
        if args.fruit_summary is not None:
            parser.error("--fruit-summary is only used with --mode co2-only")
        if output.exists() and any(output.iterdir()):
            parser.error(f"output directory must be empty for paired mode: {output}")
        modes = ("fruit", "co2")
        summary_output = output / "paired_summary.json"
    else:
        if args.fruit_summary is None:
            parser.error("--mode co2-only requires --fruit-summary from a completed fruit run")
        fruit_summary_path = args.fruit_summary.resolve()
        try:
            fruit_summary = json.loads(fruit_summary_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            parser.error(f"could not read fruit summary {fruit_summary_path}: {error}")
        if (fruit_summary.get("mode") != "fruit"
                or fruit_summary.get("first_target_entry_2cm_after_flight_start_s") is None
                or not fruit_summary.get("trajectory_samples")
                or not fruit_summary.get("actual_pose_logged_each_control_tick")):
            parser.error("fruit summary does not verify a completed target entry with full pose telemetry")
        fruit_root = fruit_summary_path.parent.parent
        fruit_video = fruit_root / fruit_summary.get("video", "")
        if not (fruit_summary_path.parent / "trajectory.csv").is_file() or not fruit_video.is_file():
            parser.error("verified fruit summary is missing its trajectory or original video")
        if output.exists() and not output.is_dir():
            parser.error(f"output path is not a directory: {output}")
        output.mkdir(parents=True, exist_ok=True)
        if (output / "co2-corrected").exists():
            parser.error(f"refusing to replace prior corrected/exploratory output: {output / 'co2-corrected'}")
        modes = ("co2",)
        summary_output = output / "co2-corrected-summary.json"
    output.mkdir(parents=True, exist_ok=True)

    sys.path.append(str(PROJECT / ".venv" / "Lib" / "site-packages"))
    sys.path.insert(0, str(SRC))
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import tensorflow.python.framework.type_spec as legacy_type_spec
    sys.modules.setdefault("tensorflow.python.framework.type_spec_registry", legacy_type_spec)
    import numpy as np
    import imageio
    from PIL import Image, ImageDraw
    import mundo_abierto_env
    import vida_de_mosca
    from bedroom_public_scene import install_scene

    # Install the same bedroom geometry/camera in both independently reset runs.
    install_scene(mundo_abierto_env)
    original_step = mundo_abierto_env.Cuerpo.paso
    original_render = mundo_abierto_env.Cuerpo.render
    original_brain_step = vida_de_mosca.Cerebro.paso_ms
    results = {}

    for mode in modes:
        run_dir = output / ("co2-corrected" if args.mode == "co2-only" else mode)
        final_dir = run_dir / "videos" / "final"
        final_dir.mkdir(parents=True)
        source_data = UPSTREAM / "data"
        (run_dir / "data").mkdir()
        for name in ("brain.npz", "neurons.parquet", "neuron_neuropil_out.parquet"):
            src = source_data / name
            dst = run_dir / "data" / name
            try:
                dst.hardlink_to(src)
            except OSError:
                shutil.copyfile(src, dst)

        rows = []
        odor_rows = []
        overview_cache = {}

        def traced_brain_step(self, estim, tacto=None):
            original = dict(estim)
            frame = inspect.currentframe().f_back
            local = frame.f_locals
            # Calibration calls have no simulation-loop locals and pass through.
            target_selected = ("p" in local and "j" in local and int(local["j"]) == 1
                               and 0 in local.get("comidos", set())
                               and 1 not in local.get("comidos", set()))
            supplied = dict(estim)
            scale = dim_l = dim_r = co2_l = co2_r = float("nan")
            raw_removed = False
            if target_selected:
                p = np.asarray(local["p"], dtype=float)
                yaw = float(local["yaw"])
                foods = vida_de_mosca.FOODS
                source = np.asarray(foods[1], dtype=float)
                distance = float(np.linalg.norm(p[:2] - source))
                lam = (vida_de_mosca.LAMBDA_AIRE if local["modo"] in ("VUELA", "ESCAPA")
                       else vida_de_mosca.LAMBDA_SUELO)
                concentration = float(np.exp(-distance / lam))
                bearing = vida_de_mosca.ang_norm(
                    np.arctan2(source[1] - p[1], source[0] - p[0]) - yaw)
                hunger = float(local["hambre"])
                scale = (vida_de_mosca.ESCALA_AIRE
                         if local["modo"] in ("VUELA", "ESCAPA")
                         else vida_de_mosca.ESCALA_OLOR)
                dim_l = concentration * (1 + 0.6 * np.sin(bearing))
                dim_r = concentration * (1 - 0.6 * np.sin(bearing))
                if mode == "co2":
                    # Remove both original target-fruit ORNs before the virtual
                    # instrument supplies independent left/right replacements.
                    supplied.pop("orn_L", None)
                    supplied.pop("orn_R", None)
                    raw_removed = "orn_L" not in supplied and "orn_R" not in supplied
                    if hunger > 0.2 and concentration > 0.01:
                        lateral_l = 1 + 0.6 * np.sin(bearing)
                        lateral_r = 1 - 0.6 * np.sin(bearing)
                        # Preserve upstream arithmetic: (scale * concentration)
                        # then multiply by each lateral factor. Binary scaling
                        # and its inverse are exact, so reconstructed Hz stays
                        # bit-identical when the original order is preserved.
                        base_hz = scale * concentration
                        co2_l = (base_hz * SYNTHETIC_SCALE) * lateral_l
                        co2_r = (base_hz * SYNTHETIC_SCALE) * lateral_r
                        supplied["orn_L"] = co2_l / SYNTHETIC_SCALE
                        supplied["orn_R"] = co2_r / SYNTHETIC_SCALE
                    else:
                        co2_l = co2_r = 0.0
                else:
                    # Fruit condition records exactly what the original loop
                    # supplied, without applying any adapter.
                    co2_l = co2_r = float("nan")
                adapter_left = float(supplied.get("orn_L", 0.0))
                adapter_right = float(supplied.get("orn_R", 0.0))
                ordered = {key: supplied[key] for key in original if key in supplied}
                ordered.update({key: value for key, value in supplied.items() if key not in ordered})
                ordered_keys_match = list(ordered) == list(original)
                supplied = ordered
                lateral_l = 1 + 0.6 * np.sin(bearing)
                lateral_r = 1 - 0.6 * np.sin(bearing)
                expected_left = scale * concentration * lateral_l if hunger > 0.2 and concentration > 0.01 else 0.0
                expected_right = scale * concentration * lateral_r if hunger > 0.2 and concentration > 0.01 else 0.0
                rates_match = (float(supplied.get("orn_L", 0.0)) == expected_left
                               and float(supplied.get("orn_R", 0.0)) == expected_right)
                odor_rows.append((float(local["t"]), local["modo"], distance,
                                  float(original.get("orn_L", 0.0)), float(original.get("orn_R", 0.0)),
                                  scale, dim_l, dim_r, co2_l, co2_r,
                                  adapter_left, adapter_right,
                                  float(supplied.get("orn_L", 0.0)), float(supplied.get("orn_R", 0.0)),
                                  raw_removed, supplied is not estim, ordered_keys_match, rates_match,
                                  adapter_left - float(original.get("orn_L", 0.0)),
                                  adapter_right - float(original.get("orn_R", 0.0))))
            return original_brain_step(self, supplied, tacto=tacto)

        def traced_render(self, camera, w=640, h=480):
            # Upstream camera_id=1 resolves to walker/track1 in the baseline.
            # A named lookup keeps that close view stable after adding the room.
            if camera == 1:
                camera = "walker/track1"
            return original_render(self, camera, w, h)

        def traced_body_step(self, ctrl):
            result = original_step(self, ctrl)
            pos, _ = self.pose()
            frame = inspect.currentframe().f_back
            local = frame.f_locals
            sim_t = float(local.get("t", len(rows) * mundo_abierto_env.CTRL_DT))
            mode_now = str(local.get("modo", ""))
            yaw = float(self.heading())
            dist = float(np.linalg.norm(np.asarray(pos) - np.asarray(TARGET_CM)))
            rows.append((sim_t, *np.asarray(pos, dtype=float).tolist(), yaw,
                         math.degrees(yaw), dist, mode_now))
            # Cache actual same-physics bedroom views for a paired inset every
            # tenth upstream video frame. The original close view stays intact.
            step_index = len(rows) - 1
            if step_index % 500 == 0:
                overview_cache[step_index // 50] = self.render("bedroom_overview", 640, 480)
            return result

        def composite_frames(ims):
            for n, frame in enumerate(ims):
                base = Image.fromarray(np.asarray(frame).astype("uint8"))
                overview = overview_cache.get((n // 10) * 10)
                if overview is not None:
                    inset = Image.fromarray(np.asarray(overview).astype("uint8"))
                    inset.thumbnail((max(240, base.width // 3), max(180, base.height // 3)))
                    x, y = base.width - inset.width - 12, 12
                    base.paste(inset, (x, y))
                    ImageDraw.Draw(base).text((x + 7, y + 5), "BEDROOM OVERVIEW", fill="black",
                                              stroke_width=2, stroke_fill="white")
                yield np.asarray(base)

        def write_paired_video(uri, ims):
            # Stream each composed frame directly to ffmpeg to avoid a second
            # multi-gigabyte copy of the upstream frame list.
            try:
                writer = imageio.get_writer(uri, fps=25, codec="h264_nvenc")
                for frame in composite_frames(ims):
                    writer.append_data(frame)
                writer.close()
            except Exception:
                try:
                    writer.close()
                except Exception:
                    pass
                Path(uri).unlink(missing_ok=True)
                print("NVENC unavailable; encoding paired video with libx264", flush=True)
                with imageio.get_writer(uri, fps=25, codec="libx264") as writer:
                    for frame in composite_frames(ims):
                        writer.append_data(frame)

        original_mimsave = imageio.mimsave

        def paired_mimsave(uri, ims, *args, **kwargs):
            return write_paired_video(uri, ims)

        vida_de_mosca.Cerebro.paso_ms = traced_brain_step
        mundo_abierto_env.Cuerpo.paso = traced_body_step
        mundo_abierto_env.Cuerpo.render = traced_render
        imageio.mimsave = paired_mimsave
        video = final_dir / "vida_de_mosca.mp4"
        script = SRC / "vida_de_mosca.py"
        old_cwd, old_argv = Path.cwd(), sys.argv[:]
        try:
            os.chdir(run_dir)
            sys.argv = [str(script), "--rapido", "--out", str(video)]
            vida_de_mosca.main()
        finally:
            os.chdir(old_cwd)
            sys.argv = old_argv
            mundo_abierto_env.Cuerpo.paso = original_step
            mundo_abierto_env.Cuerpo.render = original_render
            vida_de_mosca.Cerebro.paso_ms = original_brain_step
            imageio.mimsave = original_mimsave

        with (run_dir / "trajectory.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["sim_time_s", "x_cm", "y_cm", "z_cm", "heading_rad", "heading_deg",
                             "distance_to_target_3d_cm", "mode"])
            writer.writerows(rows)
        with (run_dir / "odor_adapter.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["sim_time_s", "mode", "distance_to_target_xy_cm", "original_orn_L_hz",
                             "original_orn_R_hz", "odor_scale_hz", "dimensionless_L", "dimensionless_R",
                             "synthetic_co2_L_au", "synthetic_co2_R_au", "adapter_L_hz", "adapter_R_hz",
                             "supplied_orn_L_hz", "supplied_orn_R_hz", "raw_orns_removed_before_adapter",
                             "independent_input_mapping", "ordered_input_keys_match", "recomputed_rates_match",
                             "delta_L_hz", "delta_R_hz"])
            writer.writerows(odor_rows)
        if not odor_rows:
            raise RuntimeError(f"{mode} run produced no samples with target food selected; see {run_dir}")
        if mode == "co2" and not all(r[14] and r[15] and r[16] and r[17] for r in odor_rows):
            raise RuntimeError(f"CO2 adapter failed raw-input/order/rate equivalence checks; see {run_dir}")
        max_delta = max(max(abs(r[18]), abs(r[19])) for r in odor_rows)
        log_file = final_dir / "vida_de_mosca_log.txt"
        log_text = log_file.read_text(encoding="utf-8") if log_file.exists() else ""
        flight_start = None
        for line in log_text.splitlines():
            if "escape completado; sigue volando" in line:
                try:
                    flight_start = float(line.split("t=", 1)[1].split("s", 1)[0])
                except (IndexError, ValueError):
                    pass
                break
        if flight_start is None:
            flight_start = next((r[0] for r in rows if r[-1] == "VUELA"), None)
        entry = next((r[0] for r in rows if flight_start is not None and r[0] >= flight_start and r[6] <= 2.0), None)
        summary = {
            "mode": mode, "seed": 0, "target_cm": TARGET_CM,
            "identity_equivalence_adapter": True,
            "host_sensing_or_real_co2": False,
            "synthetic_units_per_dimensionless_drive": SYNTHETIC_SCALE,
            "flight_start_s": flight_start, "first_target_entry_2cm_after_flight_start_s": entry,
            "trajectory_samples": len(rows), "odor_adapter_samples": len(odor_rows),
            "max_original_vs_supplied_orn_delta_hz": max_delta,
            "co2_raw_orns_removed_before_adapter": all(r[14] for r in odor_rows) if mode == "co2" else None,
            "adapter_mapping_uses_separate_dictionary": all(r[15] for r in odor_rows),
            "ordered_input_keys_match_original": all(r[16] for r in odor_rows),
            "independently_recomputed_orn_rates_match": all(r[17] for r in odor_rows),
            "actual_pose_logged_each_control_tick": True,
            "video": str(video.relative_to(output)), "events": str(log_file.relative_to(output)),
        }
        (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        (run_dir / "settings.json").write_text(json.dumps({
            "upstream_script": str(script), "mode": mode, "seed": 0,
            "bedroom_origin_m": [1.10, 0.0, 0.0], "target_cm": TARGET_CM,
            "fruit_positions_cm": [[5.0, 1.5], [24.0, -5.0]],
            "robot_arms": False, "co2_semantics": "synthetic identity-equivalence only",
            "adapter_scale": SYNTHETIC_SCALE,
        }, indent=2), encoding="utf-8")
        results[mode] = summary
        if mode == "fruit" and entry is None:
            print("Fruit run did not enter the 2 cm target radius during flight; skipping CO2 run.", flush=True)
            break

    summary_output.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Paired runs saved to {output}", flush=True)


if __name__ == "__main__":
    main()
