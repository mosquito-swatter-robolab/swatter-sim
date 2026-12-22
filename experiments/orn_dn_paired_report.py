"""Score and render the paired ORN versus archived DNpe002 pilot.

Usage: python experiments/orn_dn_paired_report.py score|render|all
The script only reads trial records and writes derived reports/videos.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "orn-dn-paired"
SEEDS = (53, 67)
SIDES = ("left", "right")
ORN_TYPES = ("ORN_DM1", "ORN_DM4", "ORN_DP1m", "ORN_DM2", "ORN_VA2", "ORN_VM2")
TAU, GAIN, LIMIT, DT, ENTRY = .10, 3.5, 1.5, .01, .02


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def laterality_gap_function():
    """Return the independent archived-trial geometry implementation."""
    import laterality_analysis
    return laterality_analysis._gap_metrics


def load(condition: str, seed: int, side: str) -> tuple[Path, dict[str, Any]]:
    if condition == "ORN":
        p = OUT / f"orn-s{seed}-{side}.json"
    else:
        p = ROOT / "reports" / "multiseed-dn" / "flight" / f"s{seed}-{side}.json"
    if not p.is_file():
        raise FileNotFoundError(p)
    d = json.loads(p.read_text(encoding="utf-8"))
    if d.get("seed") != seed or d.get("odor_side", d.get("side")) != side:
        raise ValueError(f"{p.name}: seed/odor-side mismatch")
    if d.get("status") not in (None, "completed"):
        raise ValueError(f"{p.name}: status={d.get('status')!r}")
    if condition == "ORN":
        if d.get("condition") != "ORN" or set(d.get("orn_types", [])) != set(ORN_TYPES):
            raise ValueError(f"{p.name}: ORN condition/type metadata mismatch")
    elif d.get("candidate_type") != "DNpe002":
        raise ValueError(f"{p.name}: archived comparator is not DNpe002")
    frames = d.get("frames")
    if not isinstance(frames, list) or len(frames) != 201:
        raise ValueError(f"{p.name}: expected 201 frames")
    return p, d


def _frame_array(frames: list[dict[str, Any]], key: str, n: int = 2) -> np.ndarray:
    arr = np.asarray([f.get(key, [0] * n) for f in frames], dtype=float)
    if arr.shape != (201, n) or not np.isfinite(arr).all():
        raise ValueError(f"invalid/nonfinite {key} array {arr.shape}")
    return arr


def score_trial(condition: str, seed: int, side: str) -> dict[str, Any]:
    path, d = load(condition, seed, side)
    fr = d["frames"]
    t = np.asarray([f["t"] for f in fr], dtype=float)
    xyz = np.asarray([f["xyz"] for f in fr], dtype=float)
    yaw = np.asarray([f["yaw"] for f in fr], dtype=float)
    cmd = np.asarray([f["cmd"] for f in fr], dtype=float)
    if xyz.shape != (201, 3) or not np.isfinite(xyz).all() or not np.isfinite(yaw).all() or not np.isfinite(cmd).all():
        raise ValueError(f"{path.name}: invalid xyz/yaw/cmd")
    if not np.allclose(np.diff(t), DT, atol=1e-9) or not np.allclose(t, np.arange(201) * DT, atol=1e-8):
        raise ValueError(f"{path.name}: expected timestamps 0..2 s at 10 ms")
    rates = _frame_array(fr, "rates")
    if condition == "ORN":
        inputs = _frame_array(fr, "decoder_input")
        # If runner saves explicit observed means, ensure they agree with decoder inputs.
        recorded = _frame_array(fr, "counts")
        if not np.allclose(inputs, recorded, atol=1e-9):
            raise ValueError(f"{path.name}: decoder_input differs from ORN mean counts")
        dn = _frame_array(fr, "dn_counts")
        for i, frame in enumerate(fr):
            ol = np.asarray(frame.get("orn_spikes_left", frame.get("spikes_left", [])), dtype=float)
            or_ = np.asarray(frame.get("orn_spikes_right", frame.get("spikes_right", [])), dtype=float)
            if not np.isfinite(ol).all() or not np.isfinite(or_).all():
                raise ValueError(f"{path.name}: nonfinite ORN counts at frame {i}")
            means = [float(ol.mean()) if ol.size else 0.0, float(or_.mean()) if or_.size else 0.0]
            if not np.allclose(means, inputs[i], atol=1e-9):
                raise ValueError(f"{path.name}: recorded ORN means mismatch at frame {i}")
            if list(map(int, frame.get("n_cells", []))) != [int(ol.size), int(or_.size)]:
                raise ValueError(f"{path.name}: ORN cell counts mismatch at frame {i}")
            if list(map(int, frame.get("totals", []))) != [int(ol.sum()), int(or_.sum())]:
                raise ValueError(f"{path.name}: ORN spike totals mismatch at frame {i}")
            if frame.get("orn_counts") is not None and not np.allclose(frame["orn_counts"], means, atol=1e-9):
                raise ValueError(f"{path.name}: explicit orn_counts mismatch at frame {i}")
            dn_pair = [frame.get("dn_spikes_left"), frame.get("dn_spikes_right")]
            if any(not isinstance(v, list) or len(v) != 1 for v in dn_pair):
                raise ValueError(f"{path.name}: expected one actual DNpe002 cell per side at frame {i}")
            if not np.allclose(dn[i], [dn_pair[0][0], dn_pair[1][0]], atol=1e-9):
                raise ValueError(f"{path.name}: dn_counts do not match actual DNpe002 observations at frame {i}")
        ids = d.get("dnpe002_ids") or d.get("dn_ids")
        if not isinstance(ids, dict) or not all(ids.get(s) for s in SIDES):
            raise ValueError(f"{path.name}: missing selected bilateral DNpe002 IDs")
        for i, frame in enumerate(fr):
            if frame.get("dn_ids") != [str(ids["left"]), str(ids["right"])]:
                raise ValueError(f"{path.name}: per-frame selected DN IDs mismatch at frame {i}")
    else:
        inputs = _frame_array(fr, "counts")
        dn = inputs.copy()
    # Independently reconstruct the documented AntennaSteering recurrence from
    # the recorded biological decoder inputs (not from stored cmd).
    contrast = 0.0
    recomputed = np.zeros(201, dtype=float)
    alpha = DT / (TAU + DT)
    for i in range(1, 201):
        l, r = inputs[i]
        raw = (l - r) / (l + r) if (l + r) else 0.0
        contrast += alpha * (raw - contrast)
        recomputed[i] = max(-LIMIT, min(LIMIT, GAIN * contrast))
    command_max_error = float(np.max(np.abs(recomputed - cmd)))

    # Recompute fruit surface distances from the saved 10 ms positions, with
    # linear interpolation at 2 ms intervals as specified in the plan.
    import banana_guard
    from banana_choice_gap import signed_surface_gap
    # Independent reconstruction of the archived 10 ms path at 2 ms intervals.
    fruit_surface = np.round(np.asarray(banana_guard._banana_pts(), dtype=float), 6)
    offsets = {"left": np.array([0.0, -0.10, 0.0]), "right": np.array([0.0, 0.10, 0.0])}
    dense_xyz = np.concatenate(
        [xyz[i] + (xyz[i + 1] - xyz[i]) * (np.arange(5, dtype=float) / 5.0)[:, None]
         for i in range(len(xyz) - 1)] + [xyz[-1:]], axis=0
    )
    dense_t = np.arange(len(dense_xyz), dtype=float) * 0.002
    gap_values = {name: np.asarray([signed_surface_gap(point, fruit_surface + offsets[name]) for point in dense_xyz]) for name in SIDES}
    first = {name: (float(dense_t[np.flatnonzero(g <= ENTRY)[0]]) if np.any(g <= ENTRY) else None)
             for name, g in gap_values.items()}
    first_side = None
    if first["left"] is not None and first["right"] is not None:
        if first["left"] < first["right"]: first_side = "left"
        elif first["right"] < first["left"]: first_side = "right"
    elif first["left"] is not None: first_side = "left"
    elif first["right"] is not None: first_side = "right"
    result = "no_entry" if first_side is None else ("correct_side_first" if first_side == side else "other_side_first")
    gap = {"entry_threshold_m": ENTRY, "first_entry_s": first,
           "minimum_surface_gap_m": {name: float(vals.min()) for name, vals in gap_values.items()},
           "first_entry_side": first_side, "result": result}
    independent_gap = laterality_gap_function()(xyz, side)
    gaps_agree = (
        gap["first_entry_side"] == independent_gap["first_entry_side"]
        and gap["first_entry_s"] == independent_gap["first_entry_s"]
        and all(abs(gap["minimum_surface_gap_m"][s] - independent_gap["minimum_surface_gap_m"][s]) <= 1e-9 for s in SIDES)
    )
    saved_gap = d.get("fruit_gap")
    saved_gap_matches = None
    if isinstance(saved_gap, dict):
        saved_mins = saved_gap.get("minimum_surface_gap_m", {})
        saved_first = saved_gap.get("first_entry_s", {})
        saved_gap_matches = (
            abs(float(saved_gap.get("entry_threshold_m", math.nan)) - gap["entry_threshold_m"]) <= 1e-12
            and saved_gap.get("first_entry_side") == gap["first_entry_side"]
            and saved_first == gap["first_entry_s"]
            and all(abs(float(saved_mins[s]) - gap["minimum_surface_gap_m"][s]) <= 1e-8 for s in SIDES)
        )
    q0 = np.asarray(d.get("initial_qpos", fr[0].get("qpos", [])), dtype=float)
    q0_frame = np.asarray(fr[0].get("qpos", []), dtype=float)
    qpos_match = bool(q0.size and q0.shape == q0_frame.shape and np.allclose(q0, q0_frame, atol=1e-9))
    expected_xyz = d.get("geometry", {}).get("start_xyz_m")
    initial_xyz_match = bool(expected_xyz is not None and np.allclose(xyz[0], expected_xyz, atol=1e-8))
    # Ensure all rendered Flybody poses are actual finite saved qpos values.
    qpos = [f.get("qpos") for f in fr]
    qpos_full = bool(all(isinstance(q, list) and len(q) == len(qpos[0]) for q in qpos) and
                      all(np.isfinite(np.asarray(q, dtype=float)).all() for q in qpos))
    return {
        "condition": condition, "seed": seed, "side": side,
        "source": str(path.relative_to(ROOT)).replace("\\", "/"), "source_sha256": sha(path),
        "status": d.get("status", "completed"), "frames": len(fr),
        "condition_label": d.get("condition_label", d.get("candidate_type", condition)),
        "dnpe002_ids": d.get("dnpe002_ids"),
        "candidate_ids": d.get("candidate_ids"),
        "initial_xyz_m": xyz[0].tolist(), "initial_xyz_matches_geometry": initial_xyz_match,
        "initial_qpos_matches_frame0": qpos_match, "all_qpos_finite": qpos_full,
        "initial_rates": rates[0].tolist(), "first_step_rates": rates[1].tolist(),
        "decoder_settings": d.get("decoder", {"tau_s": TAU, "gain": GAIN, "limit": LIMIT}),
        "decoder_input_units": "mean spikes per ORN cell per 10 ms bin" if condition == "ORN" else "DNpe002 spikes per 10 ms bin",
        "max_abs_command_reconstruction_error": command_max_error,
        "command_reconstruction_pass": command_max_error <= 1e-6,
        "command_integral_deg": float(np.rad2deg(np.sum(cmd[1:] * np.diff(t)))),
        "signed_yaw_change_deg": float(np.rad2deg(np.unwrap(yaw)[-1] - np.unwrap(yaw)[0])),
        "first_entry_side": gap["first_entry_side"], "first_entry_s": gap["first_entry_s"],
        "result": gap["result"], "success": gap["result"] == "correct_side_first",
        "minimum_surface_gap_m_2ms_recomputed": gap["minimum_surface_gap_m"],
        "laterality_gap_crosscheck": independent_gap,
        "independent_gap_algorithms_agree": gaps_agree,
        "stored_gap_matches_recomputed": saved_gap_matches,
        "stored_minimum_surface_gap_m": d.get("fruit_gap", {}).get("minimum_surface_gap_m"),
        "gap_threshold_m": gap["entry_threshold_m"],
        "source_metrics": d.get("metrics"),
        "settings": {k: d.get(k) for k in ("speed_m_s", "duration_s", "dt_s", "robot", "forced_activation", "mode", "geometry", "decoder")},
        "frames_data": fr,
    }


def make_report() -> dict[str, Any]:
    manifest = OUT / "prerun-sha256.csv"
    if not manifest.is_file():
        raise FileNotFoundError(f"missing pre-run source hash manifest: {manifest}")
    with manifest.open(newline="", encoding="utf-8-sig") as f:
        frozen_hashes = {row["path"].replace("\\", "/"): row["sha256"].lower() for row in csv.DictReader(f)}
    for seed in SEEDS:
        for side in SIDES:
            source = ROOT / "reports" / "multiseed-dn" / "flight" / f"s{seed}-{side}.json"
            expected = frozen_hashes.get(str(source.relative_to(ROOT)).replace("\\", "/"))
            if not expected or sha(source).lower() != expected:
                raise ValueError(f"archived DN source hash differs from pre-run manifest: {source}")
    winner_path = ROOT / "reports" / "multiseed-dn" / "frozen-winner.json"
    winner = json.loads(winner_path.read_text(encoding="utf-8"))
    winner_ids = winner.get("candidate_ids")
    if winner.get("candidate_type") != "DNpe002" or not isinstance(winner_ids, dict):
        raise ValueError("frozen winner metadata is missing bilateral DNpe002 IDs")
    winner_id_pair = {s: str((winner_ids.get(s) or [""])[0]) for s in SIDES}
    scored = [score_trial(cond, seed, side) for seed in SEEDS for side in SIDES for cond in ("ORN", "DN")]
    # Pair matching requires equal initial xyz, qpos, rates, and core settings.
    by_key = {(r["seed"], r["side"], r["condition"]): r for r in scored}
    pairs = []
    for seed in SEEDS:
        for side in SIDES:
            o, d = by_key[(seed, side, "ORN")], by_key[(seed, side, "DN")]
            frames_o, frames_d = o.pop("frames_data"), d.pop("frames_data")
            # Save frame arrays separately only for downstream rendering on-demand.
            o["initial_position_match"] = bool(np.allclose(o["initial_xyz_m"], d["initial_xyz_m"], atol=1e-8))
            q_o, q_d = frames_o[0].get("qpos"), frames_d[0].get("qpos")
            o["initial_pose_match"] = bool(q_o is not None and q_d is not None and np.allclose(q_o, q_d, atol=1e-8))
            o["initial_odor_rates_match"] = bool(np.allclose(o["initial_rates"], d["initial_rates"], atol=1e-9) and np.allclose(o["first_step_rates"], d["first_step_rates"], atol=1e-9))
            keys = ("speed_m_s", "duration_s", "dt_s", "robot", "forced_activation", "mode", "geometry")
            o["shared_settings_match"] = all(o["settings"].get(k) == d["settings"].get(k) for k in keys)
            decoder_keys = ("class", "tau_s", "gain", "limit")
            o["shared_decoder_parameters_match"] = all(
                o["decoder_settings"].get(k) == d["decoder_settings"].get(k) for k in decoder_keys
            )
            expected_ids = d.get("candidate_ids") or {}
            expected_ids = {s: str((expected_ids.get(s) or [""])[0]) for s in SIDES}
            observed_ids = o.get("dnpe002_ids") or {}
            o["dnpe002_identity_matches_archive"] = (
                all(str(observed_ids.get(s, "")) == expected_ids[s] for s in SIDES)
                and observed_ids == winner_id_pair
                and expected_ids == winner_id_pair
            )
            # These are gates, not descriptive booleans: invalid pairs never yield a report.
            gates = ("initial_position_match", "initial_pose_match", "initial_odor_rates_match",
                     "shared_settings_match", "shared_decoder_parameters_match", "dnpe002_identity_matches_archive")
            failed_gates = [name for name in gates if not o[name]]
            if failed_gates:
                raise ValueError(f"paired s{seed}-{side} failed matching checks: {failed_gates}")
            for record, label in ((o, "ORN"), (d, "DN")):
                if not record["all_qpos_finite"] or not record["initial_qpos_matches_frame0"] or not record["initial_xyz_matches_geometry"]:
                    raise ValueError(f"{label} s{seed}-{side}: invalid actual initial pose/xyz")
                if not record["command_reconstruction_pass"] or not record["independent_gap_algorithms_agree"]:
                    raise ValueError(f"{label} s{seed}-{side}: command/gap independent check failed")
                if record["max_abs_command_reconstruction_error"] > 1e-6:
                    raise ValueError(f"{label} s{seed}-{side}: decoder command does not match reconstructed input")
                if label == "DN" and record["stored_gap_matches_recomputed"] is not True:
                    raise ValueError(f"DN s{seed}-{side}: archived gap metrics differ from independent recomputation")
            o["condition_pair"] = {"DN_result": d["result"], "DN_minimum_gap_m": d["minimum_surface_gap_m_2ms_recomputed"],
                                    "gap_difference_ORN_minus_DN_m": {k: o["minimum_surface_gap_m_2ms_recomputed"][k] - d["minimum_surface_gap_m_2ms_recomputed"][k] for k in SIDES},
                                    "DN_command_reconstruction_error": d["max_abs_command_reconstruction_error"],
                                    "DN_source": d["source"], "DN_source_sha256": d["source_sha256"]}
            pairs.append(o)
    both_directions = {str(seed): all(next(p for p in pairs if p["seed"] == seed and p["side"] == side)["success"] for side in SIDES) for seed in SEEDS}
    return {"status": "completed", "experiment": "ORN versus DNpe002 paired mechanistic pilot",
            "interpretation_limit": "Four matched pairs only; pilot is conditional on these seeds/configuration and does not estimate population success rates or statistical significance.",
            "created_by": Path(__file__).name, "entry_rule": "first interpolated 2 cm fruit surface entry by 2 s",
            "reconstruction": {"tau_s": TAU, "gain": GAIN, "limit": LIMIT, "dt_s": DT,
                               "ORN input": "mean spikes per cell per 10 ms; denominator is per-side ORN population"},
            "seed_bidirectional_orn_success": both_directions, "pairs": pairs}


def write_score() -> dict[str, Any]:
    report = make_report()
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = OUT / "paired-summary.json.tmp"
    # CSV has one row per matched pair, with selected fields and JSON-encoded gaps.
    rows = []
    for p in report["pairs"]:
        rows.append({k: p.get(k) for k in ("seed", "side", "source", "source_sha256", "success", "result", "first_entry_side", "first_entry_s", "max_abs_command_reconstruction_error", "command_reconstruction_pass", "minimum_surface_gap_m_2ms_recomputed", "independent_gap_algorithms_agree", "initial_position_match", "initial_pose_match", "initial_odor_rates_match", "shared_settings_match", "shared_decoder_parameters_match", "dnpe002_identity_matches_archive", "condition_pair")})
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, OUT / "paired-summary.json")
    with (OUT / "paired-summary.csv.tmp").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for row in rows: w.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v for k, v in row.items()})
    os.replace(OUT / "paired-summary.csv.tmp", OUT / "paired-summary.csv")
    return report


def render() -> list[dict[str, Any]]:
    # Call the existing renderer and adapt only display metadata; immutable trial inputs
    # are never rewritten in place. Counts are ORN per-cell means, dp holds measured DN.
    sys.path.insert(0, str(ROOT / "experiments"))
    import multiseed_dn as renderer
    results = []
    temp_dir = OUT / ".render-inputs"
    temp_dir.mkdir(parents=True, exist_ok=True)
    base_make_frame = renderer._make_frame
    def _orn_make_frame(raw: dict[str, Any], arrays: dict[str, Any], index: int, fly: Any, label: str) -> Any:
        frame = base_make_frame(raw, arrays, index, fly, label)
        from PIL import ImageDraw
        draw = ImageDraw.Draw(frame)
        # Keep the existing renderer's purple DP1m adPN channel truthful. Replace
        # the candidate footer with explicit ORN mean/count units on every frame.
        draw.rectangle((72, 838, 545, 864), fill=(255, 255, 252))
        import dp1m_movie as movie
        total_l = float(np.sum(arrays["counts"][:index + 1, 0]))
        total_r = float(np.sum(arrays["counts"][:index + 1, 1]))
        draw.text((80, 845), f"ORN mean cumulative spikes/cell/bin: L {total_l:.2f} / R {total_r:.2f}",
                  font=movie.F[11], fill=movie.BLUE)
        return frame
    renderer._make_frame = _orn_make_frame
    with renderer.Logger(OUT / "render.log", mode="a") as log:
        for seed in SEEDS:
            for side in SIDES:
                src, raw = load("ORN", seed, side)
                frames = raw["frames"]
                if not all(isinstance(f.get("qpos"), list) and np.isfinite(np.asarray(f["qpos"], float)).all() for f in frames):
                    raise ValueError(f"{src.name}: missing/nonfinite actual qpos; refusing pose render")
                if raw.get("condition") != "ORN":
                    raise ValueError(f"{src.name}: expected condition=ORN")
                # map ORN cell means to candidate plot; keep DN channels in the purple plot.
                render_raw = dict(raw)
                # Use the same independently recomputed geometry shown in the score report.
                import banana_guard
                from banana_choice_gap import signed_surface_gap
                points = np.round(np.asarray(banana_guard._banana_pts(), dtype=float), 6)
                off = {"left": np.array([0.0, -0.10, 0.0]), "right": np.array([0.0, 0.10, 0.0])}
                xyz = np.asarray([f["xyz"] for f in frames], dtype=float)
                dense = np.concatenate([xyz[i] + (xyz[i + 1] - xyz[i]) * (np.arange(5) / 5)[:, None]
                                        for i in range(len(xyz) - 1)] + [xyz[-1:]], axis=0)
                ts = np.arange(len(dense)) * 0.002
                gaps = {s: np.asarray([signed_surface_gap(x, points + off[s]) for x in dense]) for s in SIDES}
                firsts = {s: (float(ts[np.flatnonzero(gaps[s] <= ENTRY)[0]]) if np.any(gaps[s] <= ENTRY) else None) for s in SIDES}
                if firsts["left"] is not None and firsts["right"] is not None and firsts["left"] == firsts["right"]:
                    entry_side = None
                    result = "tie"
                else:
                    entry_side = min(((t, s) for s, t in firsts.items() if t is not None), default=(None, None))[1]
                    result = "no_entry" if entry_side is None else ("correct_side_first" if entry_side == side else "other_side_first")
                render_raw["fruit_gap"] = {"entry_threshold_m": ENTRY, "first_entry_s": firsts,
                    "first_entry_side": entry_side, "result": result,
                    "minimum_surface_gap_m": {s: float(gaps[s].min()) for s in SIDES}}
                display_label = "ORN[DM1,DM4,DP1m,DM2,VA2,VM2]"
                render_raw.update({"candidate_type": display_label, "candidate_cell_count": {
                    "left": len(frames[0].get("spikes_left", [])),
                    "right": len(frames[0].get("spikes_right", [])),
                }})
                for f in frames:
                    f["counts"] = list(f.get("decoder_input", f.get("counts", [0, 0])))
                    # `dp` is intentionally retained as actual DP1m_adPN activity;
                    # DNpe002 remains separately scored and must not inherit that legend.
                tmp = temp_dir / src.name
                tmp.write_text(json.dumps(render_raw, allow_nan=False), encoding="utf-8")
                output = OUT / f"orn-s{seed}-{side}.mp4"
                try:
                    renderer._render_one(tmp, output, display_label, log)
                    # Append explicit units and actual count semantics in a sidecar.
                    results.append({"trial": str(src.relative_to(ROOT)).replace("\\", "/"), "video": str(output.relative_to(ROOT)).replace("\\", "/"), "status": "rendered", "encoder": "existing multiseed_dn renderer (NVENC preferred)", "orn_plot_units": "cumulative mean spikes per ORN cell per 10 ms bin", "purple_plot": "actual DP1m_adPN spikes per 10 ms"})
                except Exception as exc:
                    log.write(f"render {src.name}: ERROR {type(exc).__name__}: {exc}")
                    results.append({"trial": str(src.relative_to(ROOT)).replace("\\", "/"), "video": str(output.relative_to(ROOT)).replace("\\", "/"), "status": "failed", "error": f"{type(exc).__name__}: {exc}"})
    renderer._make_frame = base_make_frame
    for p in temp_dir.glob("*.json"): p.unlink()
    temp_dir.rmdir()
    status = "completed" if len(results) == 4 and all(item["status"] == "rendered" for item in results) else "incomplete"
    (OUT / "render-status.json").write_text(json.dumps({"status": status, "videos": results}, indent=2) + "\n", encoding="utf-8")
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("score", "render", "all"))
    args = parser.parse_args(argv)
    try:
        report = write_score() if args.command in ("score", "all") else None
        videos = render() if args.command in ("render", "all") else None
    except Exception as exc:
        print(f"ERROR {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    print(json.dumps({"summary": str(OUT / "paired-summary.json") if report else None,
                      "pairs": len(report["pairs"]) if report else None, "videos": videos}, indent=2))
    return 1 if videos is not None and any(item["status"] == "failed" for item in videos) else 0


if __name__ == "__main__":
    raise SystemExit(main())
