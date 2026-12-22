"""Frozen descending-neuron control in the radial-range fruit-odor flight.

Run each seed/odor-side pair in its own process. This module records raw trial
data only; rendering is handled by the companion radial DN movie tool.
"""
from __future__ import annotations

import argparse
import gc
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

SEEDS = (107, 173)
SIDES = ("left", "right")
DURATION_S = 5.0
DT_S = 0.010
GAP_DT_S = 0.002
THRESHOLD_M = 0.020
ORN_TYPES = ("ORN_DM1", "ORN_DM4", "ORN_DP1m", "ORN_DM2", "ORN_VA2", "ORN_VM2")
PN_TYPES = tuple(
    f"{name.removeprefix('ORN_')}_{suffix}"
    for name in ORN_TYPES
    for suffix in ("adPN", "lPN", "vPN", "lvPN", "ilPN")
)
OUT = ROOT / "reports" / "radial-dn"
EXPERIMENT_ID = "radial-dn-frozen-approach"


def _stem(seed: int, side: str) -> str:
    return f"s{seed}-{side}"


def trial_path(seed: int, side: str, out_dir: Path = OUT) -> Path:
    return out_dir / f"{_stem(seed, side)}.json"


def _atomic_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def _ended(fly: Any) -> bool:
    value = getattr(fly, "ended", False)
    return bool(value() if callable(value) else value)


def _close_fly(fly: Any) -> None:
    owner = getattr(fly, "env", getattr(fly, "_env", None))
    close = getattr(owner, "close", None)
    if callable(close):
        try:
            close()
        except Exception:
            pass


def _run_trial(seed: int, side: str, out_dir: Path) -> dict[str, Any]:
    import banana_connectome as connectome
    import banana_guard as guard
    import dn_reversal
    import flybody_wing
    import flywire783
    import radial_range
    import virtual_gas
    from antenna_steering import AntennaSteering
    from banana_choice_gap import signed_surface_gap

    frozen = dn_reversal._read_frozen()
    np.random.seed(seed)
    fruit = np.asarray(guard.FRUIT, dtype=float)
    start = fruit + np.array([0.50, 0.0, 0.0])
    source = fruit + np.array([0.0, -0.10 if side == "left" else 0.10, 0.0])
    fruit_points = np.round(np.asarray(guard._banana_pts(), dtype=float), 6)
    surfaces = {
        "left": fruit_points + np.array([0.0, -0.10, 0.0]),
        "right": fruit_points + np.array([0.0, 0.10, 0.0]),
    }

    brain = flywire783.Brain(str(ROOT), seed, orn_types=ORN_TYPES)
    fly = flybody_wing.Fly(str(ROOT), start, math.pi)
    decoder = AntennaSteering()
    ids, _types, _sides, _classes = dn_reversal._metadata()
    id_to_index = {root_id: i for i, root_id in enumerate(ids)}
    dn_indices: dict[str, dict[str, np.ndarray]] = {}
    for name in frozen["candidate_order"]:
        dn_indices[name] = {}
        for anatomical_side in SIDES:
            cell_ids = frozen["candidate_ids"][name][anatomical_side]
            missing = [root_id for root_id in cell_ids if root_id not in id_to_index]
            if missing:
                raise ValueError(f"frozen DN cell IDs missing from connectome: {name}/{anatomical_side}: {missing}")
            indices = np.asarray([id_to_index[root_id] for root_id in cell_ids], dtype=int)
            if not len(indices):
                raise ValueError(f"frozen DN population is empty: {name}/{anatomical_side}")
            dn_indices[name][anatomical_side] = indices

    orn_l = np.concatenate([brain.type_indices[name][brain.sides[brain.type_indices[name]] == "left"] for name in ORN_TYPES])
    orn_r = np.concatenate([brain.type_indices[name][brain.sides[brain.type_indices[name]] == "right"] for name in ORN_TYPES])
    if not len(orn_l) or not len(orn_r):
        raise ValueError("expected bilateral measured ORN populations")
    pn_indices = {
        name: {
            "left": brain.type_indices.get(name, np.empty(0, dtype=int))[brain.sides[brain.type_indices.get(name, np.empty(0, dtype=int))] == "left"],
            "right": brain.type_indices.get(name, np.empty(0, dtype=int))[brain.sides[brain.type_indices.get(name, np.empty(0, dtype=int))] == "right"],
        }
        for name in PN_TYPES
    }
    pn_indices = {name: pair for name, pair in pn_indices.items() if pair["left"].size and pair["right"].size}

    xyz = np.asarray(fly.pos(), dtype=float).reshape(3)
    yaw = float(fly.yaw())
    previous_xyz = xyz.copy()
    minimum = {key: float(signed_surface_gap(xyz, points)) for key, points in surfaces.items()}
    entries: dict[str, float | None] = {key: (0.0 if gap <= THRESHOLD_M else None) for key, gap in minimum.items()}
    first_entry = 0.0 if any(value is not None for value in entries.values()) else None
    frames: list[dict[str, Any]] = []
    expected_frames = int(round(DURATION_S / DT_S)) + 1
    log_path = out_dir / f"{_stem(seed, side)}.log"
    output = trial_path(seed, side, out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path.write_text(
        f"experiment={EXPERIMENT_ID} seed={seed} side={side} duration_s={DURATION_S:.3f} "
        f"start_offset_m=0.500 source_offset_m=0.100 robot=off forced_dn_spikes=false\n",
        encoding="utf-8",
    )

    def payload(status: str) -> dict[str, Any]:
        choice = virtual_gas._choice_from_entries(entries)
        return {
            "schema_version": 1,
            "experiment_id": EXPERIMENT_ID,
            "trial_id": _stem(seed, side),
            "seed": seed,
            "side": side,
            "condition": "DN_frozen",
            "condition_label": "Frozen five-type descending-neuron pool",
            "status": status,
            "metadata": {
                "dt_s": DT_S,
                "duration_limit_s": DURATION_S,
                "interpolation_dt_s": GAP_DT_S,
                "threshold_m": THRESHOLD_M,
                "plume_scale_m": 0.50,
                "source_xyz_m": source.tolist(),
                "start_xyz_m": start.tolist(),
                "source_offset_m": [0.0, -0.10 if side == "left" else 0.10, 0.0],
                "initial_yaw_rad": math.pi,
                "speed_m_s": connectome.SPEED_M_S,
                "banana_surface_xyz_m": {key: value.tolist() for key, value in surfaces.items()},
                "sensor_model": "radial_range.sample_sensor_pair; dimensionless exp(-distance / 0.50 m)",
                "sensor_encoder": "virtual_gas.encode_sensor_pair",
                "orn_types": list(ORN_TYPES),
                "pn_types_recorded": list(pn_indices),
                "robot": "off",
                "forced_dn_spikes": False,
                "frozen_candidate_order": frozen["candidate_order"],
                "frozen_candidate_ids": frozen["candidate_ids"],
                "frozen_scales": frozen["scales"],
                "frozen_manifest_sha256": frozen["manifest_sha256"],
                "decoder": {"class": "AntennaSteering", "tau_s": decoder.tau, "gain": decoder.gain, "limit": decoder.limit,
                            "input": "sum of five frozen DN per-type side means divided by their frozen scales"},
                "references": {"radial_geometry": "experiments/radial_range.py", "frozen_pool": "experiments/dn_reversal.py"},
            },
            "result": {
                "entry_time_s": first_entry,
                "entry_time_s_by_side": entries,
                "minimum_gap_m": minimum,
                "choice": choice,
                "first_entry_side": choice if choice in SIDES else None,
                "outcome": ("no_entry" if choice == "no_entry" else "tie" if choice == "tie" else "target_first" if choice == side else "other_fruit_first"),
                "expected_frames": expected_frames,
                "recorded_frames": len(frames),
                "complete": status == "duration_reached" and len(frames) == expected_frames,
            },
            "frames": frames,
        }

    try:
        sensors = radial_range.sample_sensor_pair(xyz, yaw, source)
        rates = virtual_gas.encode_sensor_pair(*sensors)
        frames.append({
            "t_s": 0.0, "xyz_m": xyz.tolist(), "yaw_rad": yaw,
            "fly_qpos": np.asarray(fly.data.qpos, dtype=float).reshape(-1).tolist(),
            "sensor_raw_normalized_lr": list(map(float, sensors)), "sensor_used_normalized_lr": list(map(float, sensors)),
            "rates_applied_hz_lr": list(map(float, rates)), "orn_spikes_left_per_cell": [0] * len(orn_l),
            "orn_spikes_right_per_cell": [0] * len(orn_r), "orn_rate_left_hz": 0.0, "orn_rate_right_hz": 0.0,
            "pn_type_means": {name: [0.0, 0.0] for name in pn_indices},
            "dn_type_means": {name: [0.0, 0.0] for name in frozen["candidate_order"]},
            "dn_type_scaled": {name: [0.0, 0.0] for name in frozen["candidate_order"]},
            "pool_LR": [0.0, 0.0], "decoder_input": [0.0, 0.0], "cmd_yaw_rate_rad_s": 0.0,
            "surface_gap_m_lr": [minimum["left"], minimum["right"]],
        })
        _atomic_json(output, payload("running"))
        status = "running"
        for step in range(1, int(round(DURATION_S / DT_S)) + 1):
            sensors = radial_range.sample_sensor_pair(xyz, yaw, source)
            rates = virtual_gas.encode_sensor_pair(*sensors)
            before = np.asarray(brain.monitor.count, dtype=np.int64).copy()
            brain.step(*rates, ms=10, read_orn=True)
            delta = np.asarray(brain.monitor.count, dtype=np.int64) - before
            ol = [int(delta[i]) for i in orn_l]
            or_ = [int(delta[i]) for i in orn_r]
            dn_means: dict[str, list[float]] = {}
            dn_scaled: dict[str, list[float]] = {}
            pool = [0.0, 0.0]
            for name in frozen["candidate_order"]:
                per_side = []
                for anatomical_side in SIDES:
                    counts = [int(delta[i]) for i in dn_indices[name][anatomical_side]]
                    per_side.append(sum(counts) / len(counts))
                dn_means[name] = per_side
                dn_scaled[name] = [per_side[0] / float(frozen["scales"][name]), per_side[1] / float(frozen["scales"][name])]
                pool[0] += dn_scaled[name][0]
                pool[1] += dn_scaled[name][1]
            pn_means = {}
            for name, pair in pn_indices.items():
                pn_means[name] = [
                    sum(int(delta[i]) for i in pair["left"]) / pair["left"].size,
                    sum(int(delta[i]) for i in pair["right"]) / pair["right"].size,
                ]
            decoder_input = pool.copy()
            cmd = float(decoder.step([decoder_input[0]], [decoder_input[1]], 1.0, DT_S))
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
            if first_entry is None and any(value is not None for value in entries.values()):
                first_entry = min(value for value in entries.values() if value is not None)
            gaps_now = [float(signed_surface_gap(new_xyz, surfaces[key])) for key in SIDES]
            frames.append({
                "t_s": step * DT_S, "xyz_m": new_xyz.tolist(), "yaw_rad": float(fly.yaw()),
                "fly_qpos": np.asarray(fly.data.qpos, dtype=float).reshape(-1).tolist(),
                "sensor_raw_normalized_lr": list(map(float, sensors)), "sensor_used_normalized_lr": list(map(float, sensors)),
                "rates_applied_hz_lr": list(map(float, rates)), "orn_spikes_left_per_cell": ol,
                "orn_spikes_right_per_cell": or_, "orn_rate_left_hz": float(brain.orn_rates[0]),
                "orn_rate_right_hz": float(brain.orn_rates[1]), "pn_type_means": pn_means,
                "dn_type_means": dn_means, "dn_type_scaled": dn_scaled, "pool_LR": pool,
                "decoder_input": decoder_input, "cmd_yaw_rate_rad_s": cmd, "surface_gap_m_lr": gaps_now,
            })
            xyz = new_xyz
            yaw = float(fly.yaw())
            previous_xyz = new_xyz.copy()
            if step % 50 == 0:
                _atomic_json(output, payload("running"))
                with log_path.open("a", encoding="utf-8") as stream:
                    stream.write(f"progress t={step * DT_S:.2f}s entry={first_entry} cmd={cmd:+.5f} xyz={new_xyz.tolist()} yaw={yaw:+.5f}\n")
            if _ended(fly):
                status = "flight_terminated"
                break
        if status == "running":
            status = "duration_reached"
        document = payload(status)
        _atomic_json(output, document)
        with log_path.open("a", encoding="utf-8") as stream:
            stream.write(f"finished status={status} frames={len(frames)}/{expected_frames} entry={first_entry}\n")
        return document
    finally:
        _close_fly(fly)
        gc.collect()


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    for command in ("trial", "render"):
        sub = subs.add_parser(command)
        sub.add_argument("--seed", required=True, type=int, choices=SEEDS)
        sub.add_argument("--side", required=True, choices=SIDES)
        sub.add_argument("--out-dir", type=Path, default=OUT)
        if command == "trial":
            sub.set_defaults(func=cmd_trial)
        else:
            sub.set_defaults(func=cmd_render)
    return parser


def cmd_trial(args: argparse.Namespace) -> int:
    import radial_range
    import virtual_gas

    virtual_gas.validate_encoder_equivalence()
    radial_range.validate_sampler_equivalence()
    output = trial_path(args.seed, args.side, args.out_dir)
    log = args.out_dir / f"{_stem(args.seed, args.side)}.log"
    if output.exists() or log.exists():
        print(f"ERROR refusing to overwrite existing trial output: {output}", file=sys.stderr)
        return 1
    document = _run_trial(args.seed, args.side, args.out_dir)
    print(json.dumps({"trial_id": document["trial_id"], "status": document["status"],
                      "outcome": document["result"]["outcome"], "entry_time_s": document["result"]["entry_time_s"],
                      "json": str(output)}, indent=2, allow_nan=False))
    return 0 if document["status"] in ("duration_reached", "flight_terminated") else 1


def cmd_render(args: argparse.Namespace) -> int:
    source = trial_path(args.seed, args.side, args.out_dir)
    if not source.is_file():
        print(f"ERROR missing trial record: {source}", file=sys.stderr)
        return 1
    try:
        document = json.loads(source.read_text(encoding="utf-8"))
        import radial_dn_movie
        video = args.out_dir / f"{_stem(args.seed, args.side)}.mp4"
        radial_dn_movie.render_trial(document, video)
    except Exception as exc:  # noqa: BLE001 - report a concise CLI error
        print(f"ERROR {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    print(json.dumps({"trial_id": document.get("trial_id"), "video": str(video)}, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
