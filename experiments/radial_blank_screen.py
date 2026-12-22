"""Fixed-pose radial odor screen for blank/equal controls and DN pool selection.

Only ``probe`` advances the connectome. ``freeze`` reads the twelve archived
probe records and exhaustively scores bilateral DN type pools of size one or
two with the existing AntennaSteering decoder.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT / "experiments"
if str(EXPERIMENTS) not in sys.path:
    sys.path.insert(0, str(EXPERIMENTS))

OUT = ROOT / "reports" / "radial-blank" / "screen"
SEEDS = (19, 31, 43)
CONDITIONS = ("left", "right", "blank", "equal")
ORN_TYPES = ("ORN_DM1", "ORN_DM4", "ORN_DP1m", "ORN_DM2", "ORN_VA2", "ORN_VM2")
PN_SUFFIXES = ("adPN", "lPN", "vPN", "lvPN", "ilPN")
DT_S = 0.010
BINS = 50
DURATION_S = BINS * DT_S
EXPERIMENT = "radial-blank-screen"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _manifest_hash(value: dict[str, Any]) -> str:
    body = {key: item for key, item in value.items() if key != "manifest_sha256"}
    raw = json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def _read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _probe(seed: int, condition: str) -> Path:
    import banana_connectome as connectome
    import banana_guard as guard
    import dn_reversal
    import radial_range
    import virtual_gas
    import flywire783

    ids, types, sides, classes = dn_reversal._metadata()
    np.random.seed(seed)
    brain = flywire783.Brain(str(ROOT), seed, orn_types=ORN_TYPES)
    id_to_idx = {root_id: i for i, root_id in enumerate(ids)}
    if len(brain.sides) != len(ids):
        raise ValueError("connectome and metadata cell order differs")

    groups: dict[str, dict[str, np.ndarray]] = {}
    for name in ORN_TYPES:
        groups[name] = {}
        for side in ("left", "right"):
            groups[name][side] = np.asarray(
                [i for i, (typ, anatomical_side) in enumerate(zip(types, sides))
                 if typ == name and anatomical_side == side], dtype=int)
    pn_names = sorted({f"{typ.removeprefix('ORN_')}_{suffix}"
                       for typ in ORN_TYPES for suffix in PN_SUFFIXES})
    pn_names = [name for name in pn_names if any(t == name for t in types)]
    for name in pn_names:
        groups[name] = {side: np.asarray([i for i, (typ, anatomical_side) in enumerate(zip(types, sides))
                                         if typ == name and anatomical_side == side], dtype=int)
                        for side in ("left", "right")}
    dn_names = sorted({typ for typ, cls in zip(types, classes)
                       if cls.strip().lower() == "descending" and typ})
    # Include official descending-class names plus any bilateral types already
    # recognized in the earlier DN reversal screen metadata.
    prior = ROOT / "reports" / "dn-reversal" / "frozen-selection.json"
    if prior.is_file():
        prior_data = _read(prior)
        dn_names = sorted(set(dn_names) | set(prior_data.get("candidate_order", [])))
    dn_names = [name for name in dn_names if np.any(np.asarray(types) == name)]
    for name in dn_names:
        groups[name] = {side: np.asarray([i for i, (typ, anatomical_side) in enumerate(zip(types, sides))
                                         if typ == name and anatomical_side == side], dtype=int)
                        for side in ("left", "right")}
    bilateral_dn = [name for name in dn_names if groups[name]["left"].size and groups[name]["right"].size]
    if not bilateral_dn:
        raise ValueError("metadata contains no bilateral descending neuron types")

    start = np.asarray(guard.FRUIT, dtype=float) + np.array([0.50, 0.0, 0.0])
    yaw = float(np.pi)
    sources = {
        "left": np.asarray(guard.FRUIT, dtype=float) + np.array([0.0, -0.10, 0.0]),
        "right": np.asarray(guard.FRUIT, dtype=float) + np.array([0.0, 0.10, 0.0]),
    }
    raw_sensors: list[list[float]] = []
    applied_rates: list[list[float]] = []
    for _ in range(BINS):
        if condition in ("left", "right"):
            sensor = radial_range.sample_sensor_pair(start, yaw, sources[condition])
        elif condition == "blank":
            sensor = (0.0, 0.0)
        elif condition == "equal":
            left_pair = radial_range.sample_sensor_pair(start, yaw, sources["left"])
            right_pair = radial_range.sample_sensor_pair(start, yaw, sources["right"])
            # Same mean concentration presented identically to both sensors.
            mean = 0.25 * sum(left_pair + right_pair)
            sensor = (mean, mean)
        else:
            raise ValueError(f"unknown condition: {condition}")
        raw_sensors.append(list(map(float, sensor)))
        applied_rates.append(list(map(float, virtual_gas.encode_sensor_pair(*sensor))))

    # Build contiguous monitor indices by group and record the actual per-cell
    # spike counts in every 10 ms window (without any injected spikes).
    monitor_groups = {name: pair for name, pair in groups.items()
                      if pair["left"].size or pair["right"].size}
    cells: dict[str, dict[str, list[str]]] = {}
    cell_indices: dict[str, dict[str, np.ndarray]] = {}
    for name, pair in monitor_groups.items():
        cells[name] = {}
        cell_indices[name] = {}
        for side in ("left", "right"):
            idx = pair[side]
            cell_indices[name][side] = idx
            cells[name][side] = [ids[i] for i in idx]
    per_cell = {name: {side: np.zeros((BINS, len(pair[side])), dtype=np.int16)
                       for side in ("left", "right")}
                for name, pair in cell_indices.items()}
    rates_hz = np.asarray(applied_rates, dtype=float)
    for bin_index in range(BINS):
        before = np.asarray(brain.monitor.count, dtype=np.int64).copy()
        brain.step(*rates_hz[bin_index], ms=10, read_orn=False)
        delta = np.asarray(brain.monitor.count, dtype=np.int64) - before
        for name, pair in cell_indices.items():
            for side, indices in pair.items():
                if indices.size:
                    per_cell[name][side][bin_index, :] = delta[indices].astype(np.int16)

    group_means: dict[str, dict[str, list[float] | None]] = {}
    for name, pair in per_cell.items():
        group_means[name] = {}
        for side, values in pair.items():
            group_means[name][side] = (values.mean(axis=1).astype(float).tolist() if values.shape[1] else None)
    result = {
        "schema_version": 1, "experiment": EXPERIMENT,
        "trial_id": f"s{seed}-{condition}", "seed": seed, "condition": condition,
        "status": "completed", "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "metadata": {"fixed_pose_xyz_m": start.tolist(), "fixed_pose_yaw_rad": yaw,
                     "duration_s": DURATION_S, "dt_s": DT_S, "bins": BINS,
                     "sensor": "radial_range.sample_sensor_pair at original 51 cm pose",
                     "encoder": "virtual_gas.encode_sensor_pair", "blank_sensor": [0.0, 0.0],
                     "blank_rates_hz": list(virtual_gas.encode_sensor_pair(0.0, 0.0)),
                     "blank_has_odor_source": False,
                     "blank_condition": "sensor pair [0, 0] passed through the existing encoder; baseline ORN rates retained",
                     "equal_definition": "mean of four left/right antenna samples from left- and right-shifted source, duplicated to both sensors",
                     "robot": "off", "forced_dn_spikes": False,
                     "orn_types": list(ORN_TYPES), "pn_types_recorded": pn_names,
                     "bilateral_dn_types": bilateral_dn,
                     "group_counts_per_side": {name: {side: int(len(pair[side])) for side in ("left", "right")}
                                               for name, pair in cell_indices.items()},
                     "cell_ids": cells},
        "sensor_raw_normalized_lr": raw_sensors,
        "rates_applied_hz_lr": rates_hz.tolist(),
        "per_type_per_side_counts_per_bin": {name: {side: values.tolist() for side, values in pair.items()}
                                               for name, pair in per_cell.items()},
        "per_type_per_side_mean_spikes_per_cell_per_bin": group_means,
        "input_orn_mean_spikes_per_cell_per_bin": {
            side: np.concatenate([per_cell[name][side] for name in ORN_TYPES], axis=1).mean(axis=1).tolist()
            for side in ("left", "right")},
        "log": f"s{seed}-{condition}.log",
    }
    out = OUT / f"s{seed}-{condition}.json"
    _write(out, result)
    log = OUT / f"s{seed}-{condition}.log"
    log.write_text(f"experiment={EXPERIMENT} seed={seed} condition={condition} bins={BINS} dt_s={DT_S:.3f} "
                   f"blank_rates_hz={result['metadata']['blank_rates_hz']} robot=off forced_dn_spikes=false\n",
                   encoding="utf-8")
    owner = getattr(brain, "env", getattr(brain, "_env", None))
    close = getattr(owner, "close", None)
    if callable(close):
        close()
    print(out)
    return out


def _score_batch(means: np.ndarray, combos: np.ndarray) -> np.ndarray:
    """Vectorized exact AntennaSteering output, shape (records, batch)."""
    from antenna_steering import AntennaSteering

    # means: records x bins x types x sides, as spikes/cell/bin.
    pooled = means[:, :, combos, :].sum(axis=3, dtype=np.float64) / DT_S
    # Advanced indexing yields records x bins x batch x sides.
    pooled = np.moveaxis(pooled, 2, 1)  # records x batch x bins x sides
    decoder = AntennaSteering()
    alpha = DT_S / (decoder.tau + DT_S)
    contrast = np.zeros(pooled.shape[:2], dtype=np.float64)
    total = np.zeros_like(contrast)
    for bin_index in range(BINS):
        left = pooled[:, :, bin_index, 0]
        right = pooled[:, :, bin_index, 1]
        denom = left + right
        raw = np.divide(left - right, denom, out=np.zeros_like(left), where=denom > 0.0)
        contrast += alpha * (raw - contrast)
        command = np.clip(decoder.gain * contrast, -decoder.limit, decoder.limit)
        total += command * DT_S
    return total


def _freeze() -> Path:
    records: dict[tuple[int, str], dict[str, Any]] = {}
    hashes: dict[str, str] = {}
    for seed in SEEDS:
        for condition in CONDITIONS:
            path = OUT / f"s{seed}-{condition}.json"
            if not path.is_file():
                raise FileNotFoundError(f"missing probe result: {path}")
            record = _read(path)
            if record.get("status") != "completed" or record.get("metadata", {}).get("forced_dn_spikes") is not False:
                raise ValueError(f"invalid/incomplete screen result: {path}")
            records[(seed, condition)] = record
            hashes[path.name] = _sha256(path)
    candidates = sorted(set.intersection(*[
        set(records[(seed, condition)]["metadata"]["bilateral_dn_types"])
        for seed in SEEDS for condition in CONDITIONS]))
    if not candidates:
        raise ValueError("no bilateral DN types are common across all twelve probes")
    record_order = [(seed, condition) for seed in SEEDS for condition in CONDITIONS]
    means = np.asarray([
        [[record["per_type_per_side_mean_spikes_per_cell_per_bin"][name][side][i]
          for name in candidates for side in ("left", "right")]
         for i in range(BINS)]
        for record in (records[key] for key in record_order)
    ], dtype=np.float64).reshape(len(record_order), BINS, len(candidates), 2)
    # Only the three odor conditions constrain selection; retain blank probes
    # in the source hashes and records as a separate baseline control.
    scoring_rows = [i for i, (_, condition) in enumerate(record_order) if condition in ("left", "right", "equal")]
    scoring_means = means[scoring_rows]
    from itertools import combinations

    best: tuple[float, tuple[str, ...], dict[str, dict[str, float]]] | None = None
    evaluated = 0
    batch_size = 20_000
    for size in (1, 2):
        combos_iter = combinations(range(len(candidates)), size)
        while True:
            batch = list(itertools.islice(combos_iter, batch_size))
            if not batch:
                break
            combo_array = np.asarray(batch, dtype=np.int32)
            totals = _score_batch(scoring_means, combo_array)
            # rows are seed-major, each seed ordered left/right/equal.
            shaped = totals.reshape(len(SEEDS), 3, len(batch))
            margins = np.stack((shaped[:, 0], -shaped[:, 1],
                                shaped[:, 0] - shaped[:, 2], shaped[:, 2] - shaped[:, 1]), axis=1)
            worst = margins.min(axis=(0, 1))
            qualified = np.flatnonzero(worst > 0.0)
            evaluated += len(batch)
            for local in qualified:
                selected = tuple(candidates[int(i)] for i in combo_array[local])
                margin = float(worst[local])
                if best is None or margin > best[0] or (margin == best[0] and selected < best[1]):
                    vals = shaped[:, :, local]
                    scores = {str(seed): {condition: float(vals[sidx, cidx])
                                          for cidx, condition in enumerate(("left", "right", "equal"))}
                              for sidx, seed in enumerate(SEEDS)}
                    best = (margin, selected, scores)
    if best is None:
        payload: dict[str, Any] = {
            "status": "no-pass", "experiment": EXPERIMENT,
            "frozen_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "selection_rule": "enumerate every 1- or 2-type bilateral DN pool; raw per-bin side means summed equally by type with no scale, then exact AntennaSteering; require left > equal > right cumulative yaw in all training seeds; maximize the minimum four-way directional margin, lexical tie break",
            "candidate_types": candidates, "evaluated_pools": evaluated,
            "probe_sha256": hashes, "selected_types": None, "selected_ids": None, "scales": None,
            "scale_rule": "none; each selected type has implicit scale 1.0",
            "best_margin": None, "scores_cumulative_yaw_rad": None,
        }
    else:
        margin, selected, scores = best
        selected_ids = {name: records[(SEEDS[0], CONDITIONS[0])]["metadata"]["cell_ids"][name]
                        for name in selected}
        payload = {
            "status": "frozen", "experiment": EXPERIMENT,
            "frozen_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "selection_rule": "enumerate every 1- or 2-type bilateral DN pool; raw per-bin side means summed equally by type with no scale, then exact AntennaSteering; require left > equal > right cumulative yaw in all training seeds; maximize the minimum four-way directional margin, lexical tie break",
            "candidate_types": candidates, "evaluated_pools": evaluated,
            "probe_sha256": hashes, "selected_types": list(selected), "selected_ids": selected_ids,
            "scales": {name: 1.0 for name in selected}, "scale_rule": "none; each selected type has implicit scale 1.0",
            "best_margin": margin, "scores_cumulative_yaw_rad": scores,
        }
    payload["manifest_sha256"] = _manifest_hash(payload)
    out = OUT / "frozen-selection.json"
    _write(out, payload)
    print(out)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    probe = commands.add_parser("probe")
    probe.add_argument("--seed", type=int, choices=SEEDS, required=True)
    probe.add_argument("--condition", choices=CONDITIONS, required=True)
    commands.add_parser("freeze")
    args = parser.parse_args()
    if args.command == "probe":
        _probe(args.seed, args.condition)
    else:
        _freeze()


if __name__ == "__main__":
    main()
