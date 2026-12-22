"""Five-second real Flybody flights for odor-side versus true blank.

The blank condition presents zero antenna signal to the ordinary ORN encoder;
it does not create an odor source or fruit.  Run one trial per process.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments"
for _path in (ROOT, EXP):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

SEEDS = (211,)
CONDITIONS = ("left", "right", "blank")
SIDES = ("left", "right")
DT_S = 0.010
DURATION_S = 5.0
GAP_DT_S = 0.002
THRESHOLD_M = 0.020
ORN_TYPES = ("ORN_DM1", "ORN_DM4", "ORN_DP1m", "ORN_DM2", "ORN_VA2", "ORN_VM2")
PN_TYPES = tuple(f"{name.removeprefix('ORN_')}_{suffix}" for name in ORN_TYPES
                 for suffix in ("adPN", "lPN", "vPN", "lvPN", "ilPN"))
OUT = ROOT / "reports" / "radial-blank" / "flight"
SCREEN_MANIFEST = ROOT / "reports" / "radial-blank" / "screen" / "frozen-selection.json"
EXPERIMENT_ID = "radial-blank-frozen-dn-flight"


def _sha_json(value: Any) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _read_manifest() -> dict[str, Any]:
    if not SCREEN_MANIFEST.is_file():
        raise ValueError(f"missing frozen blank-screen manifest: {SCREEN_MANIFEST}")
    frozen = json.loads(SCREEN_MANIFEST.read_text(encoding="utf-8"))
    if frozen.get("status") != "frozen":
        raise ValueError("blank-screen manifest is not frozen")
    expected = _sha_json({k: v for k, v in frozen.items() if k != "manifest_sha256"})
    if not frozen.get("manifest_sha256") or frozen["manifest_sha256"] != expected:
        raise ValueError("blank-screen frozen manifest SHA-256 mismatch")
    if not 1 <= len(frozen.get("selected_types", [])) <= 2:
        raise ValueError("frozen manifest must identify one or two DN types")
    if not all(name in frozen.get("selected_ids", {})
               for name in frozen["selected_types"]):
        raise ValueError("frozen manifest lacks selected candidate IDs")
    return frozen


def _atomic_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def _stem(seed: int, condition: str) -> str:
    return f"s{seed}-{condition}"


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


def _run_trial(seed: int, condition: str) -> dict[str, Any]:
    import banana_connectome as connectome
    import banana_guard as guard
    import dn_reversal
    import flybody_wing
    import flywire783
    import radial_range
    import virtual_gas
    from antenna_steering import AntennaSteering
    from banana_choice_gap import signed_surface_gap

    frozen = _read_manifest()
    np.random.seed(seed)
    fruit = np.asarray(guard.FRUIT, dtype=float)
    start = fruit + np.array([0.50, 0.0, 0.0])
    source = None if condition == "blank" else fruit + np.array(
        [0.0, -0.10 if condition == "left" else 0.10, 0.0])
    fruit_points = np.round(np.asarray(guard._banana_pts(), dtype=float), 6)
    surfaces = {"left": fruit_points + np.array([0.0, -0.10, 0.0]),
                "right": fruit_points + np.array([0.0, 0.10, 0.0])}
    brain = flywire783.Brain(str(ROOT), seed, orn_types=ORN_TYPES)
    fly = flybody_wing.Fly(str(ROOT), start, math.pi)
    decoder = AntennaSteering()
    ids, _types, _sides, _classes = dn_reversal._metadata()
    id_to_index = {root_id: i for i, root_id in enumerate(ids)}
    dn_indices: dict[str, dict[str, np.ndarray]] = {}
    for name in frozen["selected_types"]:
        dn_indices[name] = {}
        for side in SIDES:
            cell_ids = frozen["selected_ids"][name][side]
            missing = [root_id for root_id in cell_ids if root_id not in id_to_index]
            if missing:
                raise ValueError(f"frozen DN IDs missing from connectome: {name}/{side}: {missing}")
            ix = np.asarray([id_to_index[root_id] for root_id in cell_ids], dtype=int)
            if not len(ix):
                raise ValueError(f"empty frozen DN population: {name}/{side}")
            dn_indices[name][side] = ix

    orn_l = np.concatenate([brain.type_indices[n][brain.sides[brain.type_indices[n]] == "left"] for n in ORN_TYPES])
    orn_r = np.concatenate([brain.type_indices[n][brain.sides[brain.type_indices[n]] == "right"] for n in ORN_TYPES])
    if not len(orn_l) or not len(orn_r):
        raise ValueError("expected bilateral measured ORN populations")
    pn_indices = {n: {
        side: brain.type_indices.get(n, np.empty(0, dtype=int))[
            brain.sides[brain.type_indices.get(n, np.empty(0, dtype=int))] == side]
        for side in SIDES} for n in PN_TYPES}
    pn_indices = {n: pair for n, pair in pn_indices.items() if pair["left"].size and pair["right"].size}

    xyz = np.asarray(fly.pos(), dtype=float).reshape(3)
    yaw = float(fly.yaw())
    previous_xyz = xyz.copy()
    minimum = {key: float(signed_surface_gap(xyz, points)) for key, points in surfaces.items()}
    entries: dict[str, float | None] = {key: (0.0 if gap <= THRESHOLD_M else None) for key, gap in minimum.items()}
    first_entry = 0.0 if any(v is not None for v in entries.values()) else None
    frames: list[dict[str, Any]] = []
    expected_frames = int(round(DURATION_S / DT_S)) + 1
    out = OUT / f"{_stem(seed, condition)}.json"
    log = OUT / f"{_stem(seed, condition)}.log"
    OUT.mkdir(parents=True, exist_ok=True)
    log.write_text(f"experiment={EXPERIMENT_ID} seed={seed} condition={condition} duration_s=5.000 "
                   "start_offset_m=0.500 robot=off forced_dn_spikes=false\n", encoding="utf-8")

    def payload(status: str) -> dict[str, Any]:
        first_side = (min((side for side, value in entries.items() if value is not None),
                          key=lambda side: entries[side]) if first_entry is not None else None)
        if condition == "blank":
            outcome = "blank_no_entry" if first_entry is None else "blank_scoring_surface_entry"
        elif first_entry is None:
            outcome = "no_entry"
        else:
            outcome = "target_first" if first_side == condition else "other_fruit_first"
        return {
            "schema_version": 1, "experiment_id": EXPERIMENT_ID,
            "trial_id": _stem(seed, condition), "seed": seed,
            "condition": condition,
            "condition_label": ("No odor source; two odorless banana scoring targets; sensors fixed to zero" if condition == "blank"
                                else f"Radial fruit plume on {condition} side"),
            "status": status,
            "metadata": {
                "dt_s": DT_S, "duration_limit_s": DURATION_S, "interpolation_dt_s": GAP_DT_S,
                "threshold_m": THRESHOLD_M, "plume_scale_m": 0.50,
                "source_xyz_m": None if source is None else source.tolist(),
                "source_offset_m": None if source is None else [0.0, -0.10 if condition == "left" else 0.10, 0.0],
                "start_xyz_m": start.tolist(), "initial_yaw_rad": math.pi,
                "speed_m_s": connectome.SPEED_M_S,
                "banana_surface_xyz_m": {key: value.tolist() for key, value in surfaces.items()},
                "blank_definition": "No odor source; the two scored banana surfaces are odorless; raw antenna pair fixed at [0, 0].",
                "sensor_model": "radial_range.sample_sensor_pair; exp(-distance / 0.50 m), only for odor conditions",
                "sensor_encoder": "virtual_gas.encode_sensor_pair; blank receives (0.0, 0.0)",
                "orn_types": list(ORN_TYPES), "pn_types_recorded": list(pn_indices),
                "robot": "off", "forced_dn_spikes": False,
                "frozen_candidate_order": frozen["selected_types"],
                "frozen_candidate_ids": frozen["selected_ids"], "frozen_scales": frozen.get("scales", {name: 1.0 for name in frozen["selected_types"]}),
                "frozen_manifest_path": str(SCREEN_MANIFEST.relative_to(ROOT)).replace("\\", "/"),
                "frozen_manifest_sha256": frozen["manifest_sha256"],
                "decoder": {"class": "AntennaSteering", "tau_s": decoder.tau, "gain": decoder.gain,
                            "limit": decoder.limit,
                            "input": "sum of selected per-type side means; screen manifest scales are 1.0 (no scaling)"},
                "references": {"radial_geometry": "experiments/radial_range.py",
                               "frozen_pool": "experiments/radial_blank_screen.py"},
            },
            "result": {"entry_time_s": first_entry, "entry_time_s_by_side": entries,
                       "first_entry_side": first_side, "minimum_gap_m": minimum, "outcome": outcome,
                       "expected_frames": expected_frames, "recorded_frames": len(frames),
                       "complete": status == "duration_reached" and len(frames) == expected_frames},
            "frames": frames,
        }

    try:
        sensors = ((0.0, 0.0) if source is None else radial_range.sample_sensor_pair(xyz, yaw, source))
        rates = virtual_gas.encode_sensor_pair(*sensors)
        frames.append({"t_s": 0.0, "xyz_m": xyz.tolist(), "yaw_rad": yaw,
            "fly_qpos": np.asarray(fly.data.qpos, dtype=float).reshape(-1).tolist(),
            "sensor_raw_normalized_lr": list(map(float, sensors)), "sensor_used_normalized_lr": list(map(float, sensors)),
            "rates_applied_hz_lr": list(map(float, rates)), "orn_spikes_left_per_cell": [0] * len(orn_l),
            "orn_spikes_right_per_cell": [0] * len(orn_r), "orn_rate_left_hz": 0.0, "orn_rate_right_hz": 0.0,
            "pn_type_means": {n: [0.0, 0.0] for n in pn_indices},
            "dn_type_means": {n: [0.0, 0.0] for n in frozen["selected_types"]},
            "dn_type_scaled": {n: [0.0, 0.0] for n in frozen["selected_types"]},
            "pool_LR": [0.0, 0.0], "decoder_input": [0.0, 0.0], "cmd_yaw_rate_rad_s": 0.0,
            "surface_gap_m_lr": [minimum["left"], minimum["right"]]})
        _atomic_json(out, payload("running"))
        status = "running"
        for step in range(1, int(round(DURATION_S / DT_S)) + 1):
            sensors = ((0.0, 0.0) if source is None else radial_range.sample_sensor_pair(xyz, yaw, source))
            rates = virtual_gas.encode_sensor_pair(*sensors)
            before = np.asarray(brain.monitor.count, dtype=np.int64).copy()
            brain.step(*rates, ms=10, read_orn=True)
            delta = np.asarray(brain.monitor.count, dtype=np.int64) - before
            ol, or_ = [int(delta[i]) for i in orn_l], [int(delta[i]) for i in orn_r]
            dn_means: dict[str, list[float]] = {}
            dn_scaled: dict[str, list[float]] = {}
            pool = [0.0, 0.0]
            for name in frozen["selected_types"]:
                means = [sum(int(delta[i]) for i in dn_indices[name][side]) / len(dn_indices[name][side])
                         for side in SIDES]
                dn_means[name] = means
                dn_scaled[name] = [means[i] / float(frozen.get("scales", {}).get(name, 1.0)) for i in range(2)]
                pool[0] += dn_scaled[name][0]
                pool[1] += dn_scaled[name][1]
            pn_means = {n: [sum(int(delta[i]) for i in pair[side]) / pair[side].size for side in SIDES]
                        for n, pair in pn_indices.items()}
            decoder_input = pool.copy()
            cmd = float(decoder.step([pool[0]], [pool[1]], 1.0, DT_S))
            fly.advance(connectome.SPEED_M_S, cmd, DT_S)
            new_xyz = np.asarray(fly.pos(), dtype=float).reshape(3)
            for substep in range(1, int(round(DT_S / GAP_DT_S)) + 1):
                fraction = substep / int(round(DT_S / GAP_DT_S))
                point = previous_xyz + (new_xyz - previous_xyz) * fraction
                t = (step - 1) * DT_S + fraction * DT_S
                for key, points in surfaces.items():
                    gap = float(signed_surface_gap(point, points))
                    minimum[key] = min(minimum[key], gap)
                    if entries[key] is None and gap <= THRESHOLD_M:
                        entries[key] = t
            if first_entry is None and any(v is not None for v in entries.values()):
                first_entry = min(v for v in entries.values() if v is not None)
            frames.append({"t_s": step * DT_S, "xyz_m": new_xyz.tolist(), "yaw_rad": float(fly.yaw()),
                "fly_qpos": np.asarray(fly.data.qpos, dtype=float).reshape(-1).tolist(),
                "sensor_raw_normalized_lr": list(map(float, sensors)), "sensor_used_normalized_lr": list(map(float, sensors)),
                "rates_applied_hz_lr": list(map(float, rates)), "orn_spikes_left_per_cell": ol,
                "orn_spikes_right_per_cell": or_, "orn_rate_left_hz": float(brain.orn_rates[0]),
                "orn_rate_right_hz": float(brain.orn_rates[1]), "pn_type_means": pn_means,
                "dn_type_means": dn_means, "dn_type_scaled": dn_scaled, "pool_LR": pool,
                "decoder_input": decoder_input, "cmd_yaw_rate_rad_s": cmd,
                "surface_gap_m_lr": [float(signed_surface_gap(new_xyz, surfaces[s])) for s in SIDES]})
            xyz, yaw, previous_xyz = new_xyz, float(fly.yaw()), new_xyz.copy()
            if step % 50 == 0:
                _atomic_json(out, payload("running"))
                with log.open("a", encoding="utf-8") as stream:
                    stream.write(f"progress t={step * DT_S:.2f}s entry={first_entry} cmd={cmd:+.5f} xyz={new_xyz.tolist()} yaw={yaw:+.5f}\n")
            if _ended(fly):
                status = "flight_terminated"
                break
        if status == "running":
            status = "duration_reached"
        doc = payload(status)
        _atomic_json(out, doc)
        with log.open("a", encoding="utf-8") as stream:
            stream.write(f"finished status={status} frames={len(frames)}/{expected_frames} entry={first_entry}\n")
        return doc
    finally:
        _close_fly(fly)
        gc.collect()


def cmd_trial(args: argparse.Namespace) -> int:
    import radial_range
    import virtual_gas
    virtual_gas.validate_encoder_equivalence()
    radial_range.validate_sampler_equivalence()
    out = OUT / f"{_stem(args.seed, args.condition)}.json"
    log = OUT / f"{_stem(args.seed, args.condition)}.log"
    video = OUT / f"{_stem(args.seed, args.condition)}.mp4"
    if any(p.exists() for p in (out, log, video)):
        print(f"ERROR refusing to overwrite existing outputs: {out}", file=sys.stderr)
        return 1
    document = _run_trial(args.seed, args.condition)
    print(json.dumps({"trial_id": document["trial_id"], "status": document["status"], "json": str(out)}, indent=2))
    return 0 if document["status"] in ("duration_reached", "flight_terminated") else 1


def cmd_render(args: argparse.Namespace) -> int:
    import radial_blank_movie
    source = OUT / f"{_stem(args.seed, args.condition)}.json"
    video = OUT / f"{_stem(args.seed, args.condition)}.mp4"
    if not source.is_file():
        print(f"ERROR missing trial record: {source}", file=sys.stderr)
        return 1
    try:
        document = json.loads(source.read_text(encoding="utf-8"))
        radial_blank_movie.render_trial(document, video)
    except Exception as exc:
        print(f"ERROR {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    print(json.dumps({"trial_id": document.get("trial_id"), "video": str(video)}, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    for command in ("trial", "render"):
        sub = subs.add_parser(command)
        sub.add_argument("--seed", type=int, choices=SEEDS, required=True)
        sub.add_argument("--condition", choices=CONDITIONS, required=True)
        sub.set_defaults(func=cmd_trial if command == "trial" else cmd_render)
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())





