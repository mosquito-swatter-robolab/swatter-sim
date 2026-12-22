"""Radial-range fruit-odor distance comparison (seed 107).

One independent Flybody flight per invocation.  The static dimensionless plume
is ``exp(-r / 0.50 m)``, sampled at both virtual antenna tips.  The legacy
two-sensor encoder in :mod:`virtual_gas` drives the six cider ORN populations,
and the existing :class:`antenna_steering.AntennaSteering` decoder steers the
fly.  The robot arm is off and no neuron is forced.

This is a sensor-to-ORN translation experiment, not a natural descending-circuit
validation.

Examples:
    python experiments/radial_range.py trial --distance 0.18 --side left
    python experiments/radial_range.py render --distance 0.18 --side left
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT / "experiments"
for _path in (ROOT, EXPERIMENTS):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import banana_connectome as connectome
import banana_guard as guard
import flybody_wing
import flywire783
import virtual_gas
from antenna_steering import AntennaSteering
from banana_choice_gap import signed_surface_gap

SEED = virtual_gas.SEED
DT_S = virtual_gas.DT_S
GAP_DT_S = virtual_gas.GAP_DT_S
THRESHOLD_M = virtual_gas.THRESHOLD_M
ORN_TYPES = virtual_gas.ORN_TYPES
DURATION_S = 5.0
PLUME_SCALE_M = 0.50
SOURCE_OFFSET_M = 0.10
DISTANCES_M = (0.18, 0.50)
SIDES = ("left", "right")
EXPERIMENT_ID = "radial-range"
OUT = ROOT / "reports" / "radial-range"


def _plume(point: np.ndarray, source: np.ndarray, scale: float = PLUME_SCALE_M) -> float:
    """Static dimensionless concentration exp(-distance / scale)."""
    distance = float(np.linalg.norm(np.asarray(point, dtype=float) - np.asarray(source, dtype=float)))
    return math.exp(-distance / float(scale))


def sample_sensor_pair(
    xyz: np.ndarray,
    yaw: float,
    source: np.ndarray,
    scale: float = PLUME_SCALE_M,
) -> tuple[float, float]:
    """Sample the radial field at the two virtual antenna tips."""
    lateral = np.asarray([-math.sin(yaw), math.cos(yaw), 0.0], dtype=float)
    half = connectome.ANTENNA_SEP_M * 0.5
    xyz = np.asarray(xyz, dtype=float)
    source = np.asarray(source, dtype=float)
    left = _plume(xyz + lateral * half, source, scale)
    right = _plume(xyz - lateral * half, source, scale)
    return float(left), float(right)


def validate_sampler_equivalence() -> None:
    """Check the local sampler against virtual_gas at the legacy plume scale."""
    source = np.asarray(guard.FRUIT, dtype=float)
    poses = (
        (source + np.array([0.18, 0.0, 0.0]), math.pi),
        (source + np.array([0.50, 0.0, 0.0]), math.pi),
        (source + np.array([0.35, 0.08, 0.02]), 0.2),
        (source + np.array([0.12, -0.16, -0.01]), -1.1),
        (source + np.array([0.70, 0.03, 0.0]), 2.4),
    )
    for xyz, yaw in poses:
        for side in SIDES:
            odor_source = source + np.array([0.0, -SOURCE_OFFSET_M if side == "left" else SOURCE_OFFSET_M, 0.0])
            actual = sample_sensor_pair(xyz, yaw, odor_source, connectome.PLUME_SCALE_M)
            expected = virtual_gas.sample_sensor_pair(xyz, yaw, odor_source)
            if not np.allclose(actual, expected, rtol=0.0, atol=1e-12):
                raise RuntimeError(
                    f"radial sampler does not match virtual_gas geometry at {side} test pose"
                )


def _distance_cm(distance: float) -> int:
    return int(round(float(distance) * 100.0))


def _stem(distance: float, side: str) -> str:
    return f"s{SEED}-d{_distance_cm(distance):02d}cm-{side}"


def trial_path(out_dir: Path, distance: float, side: str) -> Path:
    return out_dir / f"{_stem(distance, side)}.json"


def trial_log_path(out_dir: Path, distance: float, side: str) -> Path:
    return out_dir / f"{_stem(distance, side)}.log"


def video_path(out_dir: Path, distance: float, side: str) -> Path:
    return out_dir / f"{_stem(distance, side)}.mp4"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _fly_ended(fly: Any) -> bool:
    ended = getattr(fly, "ended", False)
    return bool(ended() if callable(ended) else ended)


def _outcome(side: str, choice: str) -> str:
    if choice == "no_entry":
        return "no_entry"
    if choice == "tie":
        return "tie"
    return "target_first" if choice == side else "other_fruit_first"


_OUTCOME_LABELS = {
    "target_first": "목표 과일 선진입",
    "other_fruit_first": "반대 과일 선진입",
    "tie": "동시 진입",
    "no_entry": "미진입",
}


def _trial(root: Path, distance: float, side: str, output: Path) -> dict[str, Any]:
    fruit = np.asarray(guard.FRUIT, dtype=float)
    start = fruit + np.array([float(distance), 0.0, 0.0])
    source = fruit + np.array([0.0, -SOURCE_OFFSET_M if side == "left" else SOURCE_OFFSET_M, 0.0])
    fruit_points = np.round(np.asarray(guard._banana_pts(), dtype=float), 6)
    surfaces = {
        "left": fruit_points + np.array([0.0, -SOURCE_OFFSET_M, 0.0]),
        "right": fruit_points + np.array([0.0, SOURCE_OFFSET_M, 0.0]),
    }

    brain = flywire783.Brain(str(root), SEED, orn_types=ORN_TYPES)
    fly = flybody_wing.Fly(str(root), start, math.pi)
    steering = AntennaSteering()
    xyz = np.asarray(fly.pos(), dtype=float).reshape(3)
    yaw = float(fly.yaw())
    previous_xyz = xyz.copy()
    minimum = {key: float(signed_surface_gap(xyz, points)) for key, points in surfaces.items()}
    entries = {key: (0.0 if value <= THRESHOLD_M else None) for key, value in minimum.items()}
    first_entry_s = 0.0 if any(value is not None for value in entries.values()) else None
    frames: list[dict[str, Any]] = []
    status = "running"
    expected_frames = int(round(DURATION_S / DT_S)) + 1
    log_path = trial_log_path(output.parent, distance, side)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(
        f"experiment={EXPERIMENT_ID} trial={_stem(distance, side)} seed={SEED} "
        f"distance_m={distance:.3f} side={side} duration_s={DURATION_S:.3f} "
        f"plume_scale_m={PLUME_SCALE_M:.3f} expected_frames={expected_frames} "
        f"robot=off forced_activation=false\n",
        encoding="utf-8",
    )

    def record(
        t_s: float,
        raw_pair: tuple[float, float],
        used_pair: tuple[float, float],
        rates: tuple[float, float],
        left_counts: np.ndarray,
        right_counts: np.ndarray,
        cmd: float,
    ) -> None:
        current = np.asarray(fly.pos(), dtype=float).reshape(3)
        angle = float(fly.yaw())
        gaps = {key: float(signed_surface_gap(current, points)) for key, points in surfaces.items()}
        frames.append({
            "t_s": float(t_s),
            "xyz_m": current.tolist(),
            "yaw_rad": angle,
            "fly_qpos": np.asarray(fly.data.qpos, dtype=float).reshape(-1).tolist(),
            "sensor_raw_normalized_lr": [float(raw_pair[0]), float(raw_pair[1])],
            "sensor_used_normalized_lr": [float(used_pair[0]), float(used_pair[1])],
            "rates_applied_hz_lr": [float(rates[0]), float(rates[1])],
            "orn_spikes_left_per_cell": [int(value) for value in left_counts],
            "orn_spikes_right_per_cell": [int(value) for value in right_counts],
            "orn_rate_left_hz": float(brain.orn_rates[0]),
            "orn_rate_right_hz": float(brain.orn_rates[1]),
            "cmd_yaw_rate_rad_s": float(cmd),
            "surface_gap_m_lr": [gaps["left"], gaps["right"]],
        })

    def payload(current_status: str) -> dict[str, Any]:
        choice = virtual_gas._choice_from_entries(entries)
        return {
            "schema_version": 1,
            "experiment_id": EXPERIMENT_ID,
            "trial_id": _stem(distance, side),
            "seed": SEED,
            "distance_m": float(distance),
            "side": side,
            "status": current_status,
            "metadata": {
                "dt_s": DT_S,
                "duration_limit_s": DURATION_S,
                "interpolation_dt_s": GAP_DT_S,
                "threshold_m": THRESHOLD_M,
                "plume_scale_m": PLUME_SCALE_M,
                "plume_model": "static dimensionless concentration exp(-distance / 0.50 m)",
                "source_xyz_m": source.tolist(),
                "start_xyz_m": start.tolist(),
                "distance_m": float(distance),
                "source_offset_m": [0.0, -SOURCE_OFFSET_M if side == "left" else SOURCE_OFFSET_M, 0.0],
                "initial_yaw_rad": math.pi,
                "speed_m_s": connectome.SPEED_M_S,
                "banana_surface_xyz_m": {key: value.tolist() for key, value in surfaces.items()},
                "sensor_model": "left/right virtual antenna tip samples of the radial exponential field",
                "sensor_units": "dimensionless normalized synthetic plume intensity; not ppm",
                "sensor_encoder": "legacy base/contrast/gain/clip from virtual_gas.encode_sensor_pair",
                "legacy_constants": {
                    "antenna_sep_m": connectome.ANTENNA_SEP_M,
                    "concentration_sat": connectome.CONCENTRATION_SAT,
                    "contrast_gain": connectome.CONTRAST_GAIN,
                    "rate_min_hz": connectome.RATE_MIN_HZ,
                    "rate_max_hz": connectome.RATE_MAX_HZ,
                },
                "steering": {
                    "class": "AntennaSteering",
                    "tau_s": float(steering.tau),
                    "gain": float(steering.gain),
                    "limit": float(steering.limit),
                },
                "orn_types": list(ORN_TYPES),
                "robot": "off",
                "forced_activation": False,
                "interpretation_limit": (
                    "Sensor-to-ORN translation experiment; not a natural descending-circuit "
                    "validation. No measured ppm, fluid dynamics, learning, or biological-engineering claim."
                ),
                "references": {
                    "sensor_and_trial_scaffold": "experiments/virtual_gas.py",
                    "initialization_and_geometry": "experiments/banana_choice.py",
                    "renderer": "experiments/multiseed_dn.py",
                },
            },
            "result": {
                "entry_time_s": first_entry_s,
                "entry_time_s_by_side": entries,
                "minimum_gap_m": minimum,
                "choice": choice,
                "first_entry_side": choice if choice in SIDES else None,
                "outcome": _outcome(side, choice),
                "fly_ended": _fly_ended(fly),
                "expected_frames": expected_frames,
                "recorded_frames": len(frames),
                "complete": bool(current_status == "duration_reached" and len(frames) == expected_frames),
            },
            "frames": frames,
        }

    raw_pair = sample_sensor_pair(xyz, yaw, source)
    used_pair = raw_pair
    rates = virtual_gas.encode_sensor_pair(*used_pair)
    record(0.0, raw_pair, used_pair, rates, [0] * brain.nL, [0] * len(brain.orn_r), 0.0)
    virtual_gas._atomic_json(output, payload(status))

    total_steps = int(round(DURATION_S / DT_S))
    for step in range(1, total_steps + 1):
        raw_pair = sample_sensor_pair(xyz, yaw, source)
        used_pair = raw_pair
        rates = virtual_gas.encode_sensor_pair(*used_pair)
        before = np.asarray(brain.monitor.count, dtype=np.int64)[np.r_[brain.orn_l, brain.orn_r]].copy()
        brain.step(*rates, ms=10, read_orn=True)
        after = np.asarray(brain.monitor.count, dtype=np.int64)[np.r_[brain.orn_l, brain.orn_r]].copy()
        delta = after - before
        left_counts = delta[:brain.nL]
        right_counts = delta[brain.nL:]
        cmd = float(steering.step([brain.orn_rates[0]], [brain.orn_rates[1]], 1.0, DT_S))
        fly.advance(connectome.SPEED_M_S, cmd, DT_S)
        new_xyz = np.asarray(fly.pos(), dtype=float).reshape(3)
        substeps = int(round(DT_S / GAP_DT_S))
        for substep in range(1, substeps + 1):
            fraction = substep / substeps
            point = previous_xyz + (new_xyz - previous_xyz) * fraction
            t = (step - 1) * DT_S + fraction * DT_S
            for key, points in surfaces.items():
                gap = float(signed_surface_gap(point, points))
                minimum[key] = min(minimum[key], gap)
                if entries[key] is None and gap <= THRESHOLD_M:
                    entries[key] = t
        if first_entry_s is None and any(value is not None for value in entries.values()):
            first_entry_s = min(value for value in entries.values() if value is not None)
        record(step * DT_S, raw_pair, used_pair, rates, left_counts, right_counts, cmd)
        xyz = new_xyz
        yaw = float(fly.yaw())
        previous_xyz = new_xyz.copy()
        if _fly_ended(fly):
            status = "flight_terminated"
            virtual_gas._append_log(
                log_path,
                f"flight_terminated at t={step * DT_S:.3f}s after {len(frames)} frames",
            )
            break
        if step % 50 == 0:
            virtual_gas._atomic_json(output, payload("running"))
            print(f"{_stem(distance, side)}: {step * DT_S:.2f}/{DURATION_S:.2f} s", flush=True)
            virtual_gas._append_log(
                log_path,
                f"progress t={step * DT_S:.3f}s frames={len(frames)} entry_time_s={first_entry_s}",
            )

    if status == "running":
        status = "duration_reached"
    virtual_gas._atomic_json(output, payload(status))
    complete = status == "duration_reached" and len(frames) == expected_frames
    virtual_gas._append_log(
        log_path,
        f"status={status} frames={len(frames)} expected_frames={expected_frames} complete={complete}",
    )
    return payload(status)


def _load_trial(path: Path) -> dict[str, Any]:
    document = json.loads(path.read_text(encoding="utf-8"))
    if document.get("experiment_id") != EXPERIMENT_ID:
        raise ValueError(f"{path.name}: not a {EXPERIMENT_ID} trial")
    if not isinstance(document.get("frames"), list) or not document["frames"]:
        raise ValueError(f"{path.name}: missing frames")
    return document


def _render_payload(document: dict[str, Any]) -> dict[str, Any]:
    frames = document["frames"]
    side = document.get("side")
    if side not in SIDES:
        raise ValueError("trial record has no valid side")
    distance = float(document.get("distance_m"))
    display = f"Radial range | d={distance * 100:.0f} cm"
    condition_label = f"Radial range / {distance * 100:.0f} cm / source {side}"
    population_sizes = {
        "left": len(frames[0]["orn_spikes_left_per_cell"]),
        "right": len(frames[0]["orn_spikes_right_per_cell"]),
    }
    if any(
        len(frame["orn_spikes_left_per_cell"]) != population_sizes["left"]
        or len(frame["orn_spikes_right_per_cell"]) != population_sizes["right"]
        for frame in frames
    ):
        raise ValueError("ORN population size changes between frames")

    mapped_frames = []
    for frame in frames:
        mapped_frames.append({
            "t": frame["t_s"],
            "xyz": frame["xyz_m"],
            "yaw": frame["yaw_rad"],
            "qpos": frame["fly_qpos"],
            "cmd": frame["cmd_yaw_rate_rad_s"],
            "counts": [frame["orn_rate_left_hz"], frame["orn_rate_right_hz"]],
            "decoder_input": [
                float(np.mean(frame["orn_spikes_left_per_cell"])),
                float(np.mean(frame["orn_spikes_right_per_cell"])),
            ],
            "rates": frame["rates_applied_hz_lr"],
            "dp": [0, 0],
            "gap": frame.get("surface_gap_m_lr"),
            "sensor_raw_normalized_lr": frame["sensor_raw_normalized_lr"],
            "sensor_used_normalized_lr": frame["sensor_used_normalized_lr"],
        })

    result = document.get("result", {})
    outcome = result.get("outcome")
    return {
        "seed": document.get("seed", SEED),
        "condition": "ORN",
        "condition_label": condition_label,
        "candidate_type": display,
        "odor_side": side,
        "side": side,
        "candidate_cell_count": population_sizes,
        "geometry": document.get("metadata", {}),
        "fruit_gap": {
            "entry_threshold_m": THRESHOLD_M,
            "first_entry_s": result.get("entry_time_s_by_side"),
            "first_entry_side": result.get("first_entry_side"),
            "minimum_surface_gap_m": result.get("minimum_gap_m"),
            "result": _OUTCOME_LABELS.get(outcome, outcome),
        },
        "frames": mapped_frames,
    }


def render_trial(document: dict[str, Any], out_dir: Path, force: bool = False) -> dict[str, Any]:
    import dp1m_movie as movie
    import multiseed_dn as renderer
    from PIL import ImageDraw

    side = document.get("side")
    if side not in SIDES:
        raise ValueError("trial record has no valid side")
    distance = float(document.get("distance_m"))
    stem = _stem(distance, side)
    source = trial_path(out_dir, distance, side)
    target = video_path(out_dir, distance, side)
    if target.is_file() and target.stat().st_size > 0 and not force:
        return {"status": "existing", "source": source, "video": target}

    mapped = _render_payload(document)
    display = mapped["candidate_type"]
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = out_dir / f".render-{stem}.json"
    tmp.write_text(json.dumps(mapped, allow_nan=False), encoding="utf-8")

    original_make_frame = renderer._make_frame
    original_steps = renderer.STEPS
    renderer.STEPS = len(mapped["frames"]) - 1

    def radial_frame(
        raw: dict[str, Any],
        arrays: dict[str, Any],
        index: int,
        fly: Any,
        label: str,
    ) -> Any:
        image = original_make_frame(raw, arrays, index, fly, label)
        draw = ImageDraw.Draw(image)
        # Replace the cumulative-count panel with the measured per-side ORN
        # firing rates recorded by the trial.
        draw.rectangle((22, 668, 1418, 879), fill=movie.BG, outline=movie.GRID, width=2)
        draw.text((40, 679), "Measured ORN firing rate · mean spikes/s/cell", font=movie.F[15], fill=movie.INK)
        x0, x1, y0, y1 = 100, 1360, 716, 824
        draw.rectangle((x0, y0, x1, y1), outline=movie.GRID)
        values = np.asarray(arrays["counts"][:index + 1, :2], dtype=float)
        vmax = max(1.0, float(np.max(values)) * 1.1)
        for tick in np.linspace(0.0, vmax, 5):
            yy = y1 - (tick / vmax) * (y1 - y0)
            draw.line((x0, yy, x1, yy), fill=movie.GRID)
            draw.text((x0 - 8, yy), f"{tick:.0f}", font=movie.F[11], fill=movie.MUTED, anchor="rm")
        end_t = float(arrays["t"][-1]) or DT_S
        for tick in np.linspace(0.0, end_t, 5):
            xx = x0 + (tick / end_t) * (x1 - x0)
            draw.line((xx, y0, xx, y1), fill=movie.GRID)
            draw.text((xx, y1 + 5), f"{tick:.1f} s", font=movie.F[11], fill=movie.MUTED, anchor="ma")
        for channel, color in ((0, movie.BLUE), (1, movie.ORANGE)):
            points = []
            for k, rate in enumerate(values[:, channel]):
                frac = float(arrays["t"][k]) / end_t
                points.append((x0 + frac * (x1 - x0), y1 - (float(rate) / vmax) * (y1 - y0)))
            if len(points) > 1:
                draw.line(points, fill=color, width=3)
        draw.line((1080, 690, 1110, 690), fill=movie.BLUE, width=3)
        draw.text(
            (1118, 683),
            f"Left · n={raw['candidate_cell_count']['left']} cells",
            font=movie.F[11],
            fill=movie.INK,
        )
        draw.line((1270, 690, 1300, 690), fill=movie.ORANGE, width=3)
        draw.text(
            (1308, 683),
            f"Right · n={raw['candidate_cell_count']['right']}",
            font=movie.F[11],
            fill=movie.INK,
        )
        draw.text(
            (80, 855),
            f"d={distance:.2f} m · source {side} · threshold {THRESHOLD_M * 100:.0f} cm · robot off",
            font=movie.F[11],
            fill=movie.BLUE,
        )
        return image

    renderer._make_frame = radial_frame
    try:
        with renderer.Logger(out_dir / "render.log", mode="a") as log:
            renderer._render_one(tmp, target, display, log)
    except Exception:
        target.unlink(missing_ok=True)
        raise
    finally:
        renderer._make_frame = original_make_frame
        renderer.STEPS = original_steps
        tmp.unlink(missing_ok=True)
    return {"status": "rendered", "source": source, "video": target}


def _write_render_status(out_dir: Path, document: dict[str, Any], result: dict[str, Any]) -> None:
    path = out_dir / "render-status.json"
    existing: dict[str, Any] = {}
    if path.is_file():
        try:
            loaded = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                existing = loaded
        except (OSError, ValueError):
            existing = {}
    videos = [item for item in existing.get("videos", []) if isinstance(item, dict)]
    stem = document.get("trial_id") or _stem(float(document["distance_m"]), document["side"])
    entry = {
        "trial_id": stem,
        "status": result["status"],
        "source": str(result["source"]),
        "source_sha256": _sha256(result["source"]),
        "video": str(result["video"]),
        "video_sha256": _sha256(result["video"]),
        "renderer": "existing multiseed_dn; NVIDIA NVENC preferred; bright background",
        "condition_label": f"Radial range / {float(document['distance_m']) * 100:.0f} cm / source {document['side']}",
    }
    videos = [item for item in videos if item.get("trial_id") != stem]
    videos.append(entry)
    videos.sort(key=lambda item: str(item.get("trial_id", "")))
    log_path = out_dir / "render.log"
    virtual_gas._atomic_json(path, {
        "status": "completed" if all(item.get("status") in ("rendered", "existing") for item in videos) else "incomplete",
        "renderer_log": str(log_path) if log_path.is_file() else None,
        "renderer_log_sha256": _sha256(log_path) if log_path.is_file() else None,
        "videos": videos,
    })


def cmd_trial(args: argparse.Namespace) -> int:
    virtual_gas.validate_encoder_equivalence()
    validate_sampler_equivalence()
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    output = trial_path(out_dir, args.distance, args.side)
    document = _trial(args.root.resolve(), float(args.distance), args.side, output)
    print(json.dumps({
        "trial_id": document["trial_id"],
        "status": document["status"],
        "outcome": document["result"]["outcome"],
        "entry_time_s": document["result"]["entry_time_s"],
        "json": str(output),
    }, indent=2, allow_nan=False))
    return 0 if document["status"] in ("duration_reached", "flight_terminated") else 1


def cmd_render(args: argparse.Namespace) -> int:
    source = trial_path(args.out_dir, args.distance, args.side)
    if not source.is_file():
        print(f"ERROR missing trial record: {source}", file=sys.stderr)
        return 1
    try:
        document = _load_trial(source)
        if (
            abs(float(document.get("distance_m")) - float(args.distance)) > 1e-12
            or document.get("side") != args.side
        ):
            raise ValueError("trial record distance/side mismatch")
        result = render_trial(document, args.out_dir, force=bool(args.force))
        _write_render_status(args.out_dir, document, result)
    except Exception as exc:  # noqa: BLE001 - report a clean CLI error
        print(f"ERROR {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    print(json.dumps({
        "trial_id": document["trial_id"],
        "status": result["status"],
        "video": str(result["video"]),
        "video_sha256": _sha256(result["video"]),
    }, indent=2, allow_nan=False))
    return 0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    trial = subparsers.add_parser("trial", help="run one independent radial-range flight")
    trial.add_argument(
        "--distance",
        type=float,
        required=True,
        choices=DISTANCES_M,
        help="start x offset in metres (0.18 or 0.50; the plan's 18 or 50 cm)",
    )
    trial.add_argument("--side", required=True, choices=SIDES)
    trial.add_argument("--root", type=Path, default=ROOT)
    trial.add_argument("--out-dir", type=Path, default=OUT)
    trial.set_defaults(func=cmd_trial)

    render = subparsers.add_parser("render", help="render one recorded trial as a bright per-trial mp4")
    render.add_argument(
        "--distance",
        type=float,
        required=True,
        choices=DISTANCES_M,
        help="start x offset in metres (0.18 or 0.50; the plan's 18 or 50 cm)",
    )
    render.add_argument("--side", required=True, choices=SIDES)
    render.add_argument("--out-dir", type=Path, default=OUT)
    render.add_argument("--force", action="store_true", help="re-render an existing mp4")
    render.set_defaults(func=cmd_render)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
