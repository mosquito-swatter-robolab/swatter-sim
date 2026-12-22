"""Measure observed signed event-drive proxies into the matched PN populations.

This is a paired seed-19 repeat of the four fixed-pose screen conditions. It
records actual connectome spike-count deltas and projects them through the
archived signed weights; it does not change weights or neuron dynamics.

Usage: python experiments/radial_blank_drive.py --condition left
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments"
if str(EXP) not in sys.path:
    sys.path.insert(0, str(EXP))

OUT = ROOT / "reports" / "radial-blank" / "drive"
SCREEN_OUT = ROOT / "reports" / "radial-blank" / "screen"
SEED = 19
CONDITIONS = ("left", "right", "blank", "equal")
SIDES = ("left", "right")
ORN_TYPES = ("ORN_DM1", "ORN_DM4", "ORN_DP1m", "ORN_DM2", "ORN_VA2", "ORN_VM2")
DT_S = 0.010
BINS = 50
W_SYN_MV = 0.275


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def _stimulus(condition: str, start: np.ndarray, yaw: float) -> tuple[tuple[float, float], tuple[float, float]]:
    import banana_guard as guard
    import radial_range
    import virtual_gas

    sources = {
        "left": np.asarray(guard.FRUIT, dtype=float) + np.array([0.0, -0.10, 0.0]),
        "right": np.asarray(guard.FRUIT, dtype=float) + np.array([0.0, 0.10, 0.0]),
    }
    if condition in ("left", "right"):
        sensor = radial_range.sample_sensor_pair(start, yaw, sources[condition])
    elif condition == "blank":
        sensor = (0.0, 0.0)
    elif condition == "equal":
        left = radial_range.sample_sensor_pair(start, yaw, sources["left"])
        right = radial_range.sample_sensor_pair(start, yaw, sources["right"])
        mean = 0.25 * sum(left + right)
        sensor = (mean, mean)
    else:
        raise ValueError(f"unknown condition {condition}")
    return tuple(map(float, sensor)), tuple(map(float, virtual_gas.encode_sensor_pair(*sensor)))


def _load_edges() -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    import pandas as pd

    base = ROOT / "reports" / "Drosophila_brain_model-main"
    ids = pd.read_csv(base / "Completeness_783.csv", index_col=0).index.astype(str).tolist()
    conn = pd.read_parquet(base / "Connectivity_783.parquet", columns=[
        "Presynaptic_Index", "Postsynaptic_Index", "Excitatory x Connectivity"])
    pre = conn["Presynaptic_Index"].to_numpy(dtype=np.int32)
    post = conn["Postsynaptic_Index"].to_numpy(dtype=np.int32)
    signed = conn["Excitatory x Connectivity"].to_numpy(dtype=np.float64)
    if (pre.size != post.size or pre.size != signed.size or
            (pre.size and (pre.min() < 0 or post.min() < 0 or pre.max() >= len(ids) or post.max() >= len(ids)))):
        raise ValueError("connectivity indices do not align to the v783 root ID table")
    return pre, post, signed, ids


def _project_bin(
    delta: np.ndarray,
    pre: np.ndarray,
    edge_pre: np.ndarray,
    edge_weight: np.ndarray,
    target_positions: np.ndarray,
    target_count: int,
    is_selected_orn: np.ndarray,
    is_recorded_pn: np.ndarray,
    orn_type_masks: dict[str, np.ndarray],
) -> dict[str, Any]:
    """Project presynaptic event counts to target cells using actual signed edges."""
    active_spikes = delta[edge_pre].astype(np.float64, copy=False)
    weighted_mv = active_spikes * edge_weight * W_SYN_MV
    total_per_target = np.bincount(target_positions, weights=weighted_mv, minlength=target_count)
    edge_selected_orn = is_selected_orn[edge_pre]
    edge_recurrent = is_recorded_pn[edge_pre]
    categories: dict[str, float] = {}
    categories_per_orn: dict[str, float] = {}

    def total(mask: np.ndarray) -> float:
        return float(np.sum(weighted_mv[mask], dtype=np.float64))

    categories["selected_orns"] = total(edge_selected_orn)
    for name, membership in orn_type_masks.items():
        categories_per_orn[name] = total(edge_selected_orn & membership[edge_pre])
    other = ~edge_selected_orn & ~edge_recurrent
    categories["other_positive"] = total(other & (edge_weight > 0.0))
    categories["other_negative"] = total(other & (edge_weight < 0.0))
    categories["recorded_pn_recurrent_positive"] = total(edge_recurrent & (edge_weight > 0.0))
    categories["recorded_pn_recurrent_negative"] = total(edge_recurrent & (edge_weight < 0.0))
    categories["all_inbound"] = float(sum(categories[name] for name in (
        "selected_orns", "other_positive", "other_negative",
        "recorded_pn_recurrent_positive", "recorded_pn_recurrent_negative")))
    categories_per_cell = {name: value / target_count for name, value in categories.items()}
    categories_per_cell_by_orn = {name: value / target_count for name, value in categories_per_orn.items()}
    return {
        "weighted_event_sum_mV": categories,
        "weighted_event_mean_mV_per_pn_cell": categories_per_cell,
        "selected_orn_type_event_sum_mV": categories_per_orn,
        "selected_orn_type_mean_mV_per_pn_cell": categories_per_cell_by_orn,
        "sum_of_all_inbound_by_target_cell_mV": total_per_target.tolist(),
        "all_inbound_mean_mV_per_pn_cell": float(np.mean(total_per_target)) if target_count else 0.0,
        "postsynaptic_cell_count": int(target_count),
    }


def run(condition: str) -> Path:
    import banana_guard as guard
    import dn_reversal
    import flywire783

    trial_id = f"s{SEED}-{condition}"
    archived_path = SCREEN_OUT / f"{trial_id}.json"
    out_path = OUT / f"{trial_id}.json"
    log_path = OUT / f"{trial_id}.log"
    OUT.mkdir(parents=True, exist_ok=True)
    log_lines = [f"experiment=radial-blank-observed-drive seed={SEED} condition={condition}"]

    def log(message: str) -> None:
        log_lines.append(message)
        log_path.write_text("\n".join(log_lines) + "\n", encoding="utf-8")

    try:
        if not archived_path.is_file():
            raise FileNotFoundError(f"required archived screen probe is missing: {archived_path}")
        archived = json.loads(archived_path.read_text(encoding="utf-8"))
        if (archived.get("experiment") != "radial-blank-screen" or archived.get("status") != "completed"
                or int(archived.get("seed", -1)) != SEED or archived.get("condition") != condition):
            raise ValueError(f"invalid archived screen probe: {archived_path}")
        if (archived.get("metadata", {}).get("forced_dn_spikes") is not False or
                archived.get("metadata", {}).get("robot") != "off"):
            raise ValueError("archived screen record does not document passive, no-robot operation")

        ids, _types, _sides, _classes = dn_reversal._metadata()
        pre, post, signed_weight, connectome_ids = _load_edges()
        if ids != connectome_ids:
            raise ValueError("dn_reversal metadata and connectivity root ID order differ")
        root_to_index = {rid: i for i, rid in enumerate(ids)}
        np.random.seed(SEED)
        brain = flywire783.Brain(str(ROOT), SEED, orn_types=ORN_TYPES)
        if len(brain.sides) != len(ids):
            raise ValueError("brain and connectivity cell orders do not match")

        archived_meta = archived["metadata"]
        pn_types = list(archived_meta.get("pn_types_recorded", []))
        if len(pn_types) != 8:
            raise ValueError(f"expected eight recorded matched PN types, got {len(pn_types)}")
        pn_indices: dict[str, dict[str, np.ndarray]] = {}
        pn_ids: dict[str, dict[str, list[str]]] = {}
        pn_universe = np.zeros(len(ids), dtype=bool)
        for name in pn_types:
            if name not in brain.type_indices:
                raise ValueError(f"PN type not monitored by flywire783.Brain: {name}")
            pn_indices[name], pn_ids[name] = {}, {}
            for side in SIDES:
                idx = brain.type_indices[name][brain.sides[brain.type_indices[name]] == side]
                pn_indices[name][side] = idx
                pn_ids[name][side] = [ids[i] for i in idx]
                pn_universe[idx] = True
                archived_ids = archived_meta["cell_ids"].get(name, {}).get(side, [])
                if archived_ids != pn_ids[name][side]:
                    raise ValueError(f"archived cell IDs differ for {name}/{side}")

        selected_orn = np.zeros(len(ids), dtype=bool)
        orn_type_masks: dict[str, np.ndarray] = {}
        orn_indices: dict[str, dict[str, np.ndarray]] = {}
        for name in ORN_TYPES:
            orn_type_masks[name] = np.zeros(len(ids), dtype=bool)
            orn_indices[name] = {}
            for side in SIDES:
                idx = brain.type_indices.get(name, np.empty(0, dtype=int))
                idx = idx[brain.sides[idx] == side]
                orn_indices[name][side] = idx
                archived_ids = archived_meta["cell_ids"].get(name, {}).get(side, [])
                observed_ids = [ids[i] for i in idx]
                if archived_ids != observed_ids:
                    raise ValueError(f"archived ORN IDs differ for {name}/{side}")
                selected_orn[idx] = True
                orn_type_masks[name][idx] = True
        edge_targets_by_group: dict[str, dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]] = {}
        selected_membership = selected_orn
        for name in pn_types:
            edge_targets_by_group[name] = {}
            for side in SIDES:
                target_ids = pn_indices[name][side]
                position = np.full(len(ids), -1, dtype=np.int32)
                position[target_ids] = np.arange(len(target_ids), dtype=np.int32)
                edge_mask = position[post] >= 0
                edge_targets_by_group[name][side] = (pre[edge_mask], signed_weight[edge_mask], position[post[edge_mask]])

        start = np.asarray(guard.FRUIT, dtype=float) + np.array([0.50, 0.0, 0.0])
        yaw = math.pi
        sensors, applied_rates = _stimulus(condition, start, yaw)
        expected_counts = archived.get("per_type_per_side_counts_per_bin", {})
        expected_pn: dict[str, dict[str, np.ndarray]] = {}
        for name in pn_types:
            expected_pn[name] = {}
            for side in SIDES:
                matrix = np.asarray(expected_counts[name][side], dtype=np.int64)
                if matrix.shape != (BINS, len(pn_indices[name][side])):
                    raise ValueError(f"archived PN matrix shape invalid for {name}/{side}: {matrix.shape}")
                expected_pn[name][side] = matrix

        # Confirm this repeat uses precisely the same static sensor pair and rates.
        if not np.allclose(np.asarray(archived["sensor_raw_normalized_lr"]), np.tile(sensors, (BINS, 1)), rtol=0, atol=1e-12):
            raise ValueError("recomputed fixed-pose sensor samples differ from archived screen")
        if not np.allclose(np.asarray(archived["rates_applied_hz_lr"]), np.tile(applied_rates, (BINS, 1)), rtol=0, atol=1e-12):
            raise ValueError("recomputed encoder rates differ from archived screen")

        selected_pc = np.zeros(len(ids), dtype=bool)
        selected_pn_counts = np.zeros((BINS, len(pn_types), 2), dtype=np.int64)
        per_bin: list[dict[str, Any]] = []
        total_brain_spikes: list[int] = []
        log(f"brain initialized; monitored neurons={len(ids)}; PN types={len(pn_types)}; bins={BINS}; dt_s={DT_S:.3f}")
        log(f"input sensor={sensors}; applied_rates_hz={applied_rates}; seed={SEED}; robot=off; forced_spikes=false")
        for bin_index in range(BINS):
            before = np.asarray(brain.monitor.count, dtype=np.int64).copy()
            brain.step(*applied_rates, ms=10, read_orn=False)
            delta = np.asarray(brain.monitor.count, dtype=np.int64) - before
            if delta.shape != (len(ids),) or np.any(delta < 0):
                raise ValueError(f"unexpected full-neuron monitor delta in bin {bin_index}")
            total_brain_spikes.append(int(delta.sum()))
            group_values: dict[str, dict[str, Any]] = {}
            for pidx, name in enumerate(pn_types):
                group_values[name] = {}
                for side_idx, side in enumerate(SIDES):
                    target = pn_indices[name][side]
                    actual = delta[target]
                    expected = expected_pn[name][side][bin_index]
                    if not np.array_equal(actual, expected):
                        raise ValueError(
                            f"reproducibility mismatch at bin {bin_index} ({bin_index * DT_S:.2f}s) "
                            f"for {name}/{side}: actual={actual.tolist()} archived={expected.tolist()}"
                        )
                    selected_pn_counts[bin_index, pidx, side_idx] = int(actual.sum())
                    edge_pre, edge_weights, target_positions = edge_targets_by_group[name][side]
                    projected = _project_bin(delta, pre, edge_pre, edge_weights, target_positions,
                                             len(target), selected_membership, pn_universe, orn_type_masks)
                    group_values[name][side] = {
                        "observed_pn_spikes_per_cell": actual.astype(int).tolist(),
                        "observed_pn_spike_total": int(actual.sum()),
                        "drive": projected,
                    }
            pn_totals = {name: {side: int(delta[pn_indices[name][side]].sum()) for side in SIDES}
                         for name in pn_types}
            per_bin.append({"bin": bin_index, "t_start_s": bin_index * DT_S,
                            "t_end_s": (bin_index + 1) * DT_S,
                            "full_neuron_spikes": int(delta.sum()), "pn_spike_totals_by_type_side": pn_totals,
                            "pn_types": group_values})
            log(f"bin={bin_index:02d} t={bin_index * DT_S:.2f}s full_neuron_spikes={int(delta.sum())} "
                f"pn_spike_totals={json.dumps(pn_totals, sort_keys=True)} exact_per_cell_match=true")

        summary: dict[str, Any] = {}
        for name in pn_types:
            summary[name] = {}
            for side in SIDES:
                edge_pre, edge_weights, target_positions = edge_targets_by_group[name][side]
                target_count = len(pn_indices[name][side])
                # Sum actual event-drive across bins. Each bin remains available
                # above for checking where the cumulative proxy was accrued.
                sums = {key: 0.0 for key in (
                    "selected_orns", "other_positive", "other_negative",
                    "recorded_pn_recurrent_positive", "recorded_pn_recurrent_negative", "all_inbound")}
                orn_sums = {orn: 0.0 for orn in ORN_TYPES}
                total_per_target = np.zeros(target_count, dtype=np.float64)
                for bin_index in range(BINS):
                    # Re-projecting from stored per-bin drive would require
                    # retaining all full-neuron deltas. Use bin payload scalars.
                    drive = per_bin[bin_index]["pn_types"][name][side]["drive"]
                    for key in sums:
                        sums[key] += float(drive["weighted_event_sum_mV"][key])
                    for orn in ORN_TYPES:
                        orn_sums[orn] += float(drive["selected_orn_type_event_sum_mV"][orn])
                    total_per_target += np.asarray(drive["sum_of_all_inbound_by_target_cell_mV"], dtype=float)
                summary[name][side] = {
                    "weighted_event_total_mV": sums,
                    "weighted_event_total_mean_mV_per_pn_cell": {key: value / target_count if target_count else 0.0
                                                                  for key, value in sums.items()},
                    "selected_orn_type_event_total_mV": orn_sums,
                    "selected_orn_type_mean_mV_per_pn_cell": {key: value / target_count if target_count else 0.0
                                                               for key, value in orn_sums.items()},
                    "all_inbound_event_total_mV_per_pn_cell": total_per_target.tolist(),
                    "all_inbound_mean_mV_per_pn_cell": float(np.mean(total_per_target)) if target_count else 0.0,
                    "observed_pn_spike_total": int(selected_pn_counts[:, pn_types.index(name), SIDES.index(side)].sum()),
                    "observed_pn_mean_spikes_per_cell": float(selected_pn_counts[:, pn_types.index(name), SIDES.index(side)].sum() / target_count)
                    if target_count else 0.0,
                    "postsynaptic_cell_count": target_count,
                }

        payload = {
            "schema_version": 1, "experiment": "radial-blank-observed-drive",
            "trial_id": trial_id, "seed": SEED, "condition": condition,
            "status": "completed", "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "source_screen_record": str(archived_path.relative_to(ROOT)),
            "metadata": {
                "fixed_pose_xyz_m": start.tolist(), "fixed_pose_yaw_rad": yaw,
                "duration_s": BINS * DT_S, "dt_s": DT_S, "bins": BINS,
                "sensor_raw_normalized_lr": list(sensors), "rates_applied_hz_lr": list(applied_rates),
                "orn_types_stimulated": list(ORN_TYPES), "pn_types_recorded": pn_types,
                "pn_cell_ids_by_type_and_side": pn_ids,
                "robot": "off", "forced_spikes": False, "weight_source_column": "Excitatory x Connectivity",
                "weight_convention": "Presynaptic_Index is pre/i; Postsynaptic_Index is post/j; presynaptic spike applies g_post += w",
                "weight_scale_mV": W_SYN_MV,
                "categories": {
                    "selected_orns": "all direct signed edges from the six stimulated ORN classes",
                    "other_positive": "all other positive signed edges excluding selected ORNs and recorded-PN recurrent sources",
                    "other_negative": "all other negative signed edges excluding selected ORNs and recorded-PN recurrent sources",
                    "recorded_pn_recurrent_positive_negative": "edges from any of the eight measured PN types into a measured PN target, partitioned by sign",
                    "normalization": "sum over target cells divided by the number of cells in each PN type and side",
                },
                "units": "mV summed-event proxy = observed presynaptic spike count × signed connectivity multiplier × 0.275 mV; not a membrane-voltage prediction",
                "limitations": [
                    "event totals omit within-bin event timing and synaptic decay",
                    "event totals omit refractory state and nonlinear membrane integration",
                    "the mV-scaled weighted sum is an event-drive proxy, not an actual voltage change",
                ],
                "archived_pn_counts_verified_exactly_per_bin": True,
            },
            "full_neuron_spike_count_per_bin": total_brain_spikes,
            "observed_pn_spikes_per_cell_per_bin": {
                name: {
                    side: np.asarray(
                        [entry["pn_types"][name][side]["observed_pn_spikes_per_cell"] for entry in per_bin],
                        dtype=np.int64,
                    ).reshape(BINS, len(pn_indices[name][side])).tolist()
                    for side in SIDES
                }
                for name in pn_types
            },
            "summary": summary, "per_bin": per_bin,
        }
        _write_json(out_path, payload)
        log(f"completed; archived PN spikes matched exactly in all {BINS} bins; output={out_path}")
        return out_path
    except Exception as exc:
        log(f"FAILED: {type(exc).__name__}: {exc}")
        raise


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--condition", choices=CONDITIONS, required=True)
    args = parser.parse_args(argv)
    path = run(args.condition)
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
