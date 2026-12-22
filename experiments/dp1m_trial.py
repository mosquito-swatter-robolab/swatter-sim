from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import brian2 as b
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "experiments") not in sys.path:
    sys.path.insert(0, str(ROOT / "experiments"))

import banana_connectome as c
import banana_guard as g
import banana_choice_gap as choice_gap
import flybody_wing
import flywire783
from antenna_steering import AntennaSteering

DT = 0.01
DURATION = 2.0
SPEED = 0.14
DP_TYPE = "DP1m_adPN"
TRACE_PATH = ROOT / "reports" / "dp1m-trace.json"
FRUIT_POINTS = np.round(np.asarray(g._banana_pts(), dtype=float), 6)
FRUIT_OFFSETS = {"left": np.array([0.0, -0.10, 0.0]), "right": np.array([0.0, 0.10, 0.0])}
ENTRY_GAP_M = 0.020


def _trace_data(path: Path = TRACE_PATH) -> tuple[str, list[str]]:
    doc = json.loads(path.read_text(encoding="utf-8"))
    selected_type = doc.get("selected_type")
    selected_ids = doc.get("selected_ids")
    if not isinstance(selected_type, str) or not isinstance(selected_ids, list) or len(selected_ids) != 2:
        raise ValueError("dp1m-trace.json must contain selected_type and selected_ids [left, right]")
    if not all(isinstance(value, str) for value in selected_ids):
        raise ValueError("selected_ids must be a string list [left, right]")
    if not selected_type:
        raise ValueError("selected_type must be a nonempty primary_type name")
    return selected_type, selected_ids


def _validated_trace_indices(root: Path, trace_path: Path) -> tuple[str, list[str], np.ndarray, np.ndarray, list[str]]:
    selected_type, selected_ids = _trace_data(trace_path)
    labels = pd.read_csv(root / "reports" / "Drosophila_brain_model-main" / "Completeness_783.csv", index_col=0).index.astype(str)
    types = pd.read_csv(root / "reports" / "codex783-types.csv.gz", dtype=str).set_index("root_id")["primary_type"].reindex(labels).fillna("")
    sides = pd.read_csv(root / "reports" / "codex783-sides.csv.gz", dtype=str).set_index("root_id")["side"].reindex(labels).fillna("")
    indices = labels.get_indexer(selected_ids)
    if np.any(indices < 0):
        raise ValueError(f"selected downstream ids absent from connectome: {selected_ids}")
    for side, index, rid in zip(("left", "right"), indices, selected_ids):
        if types.iloc[index] != selected_type or sides.iloc[index] != side:
            raise ValueError(f"trace id {rid} is {types.iloc[index]!r}/{sides.iloc[index]!r}, expected {selected_type}/{side}")
    if indices[0] == indices[1]:
        raise ValueError("left and right selected downstream ids must be distinct")
    dp_indices = np.asarray([
        np.flatnonzero((types.to_numpy() == DP_TYPE) & (sides.to_numpy() == side))[0]
        if np.count_nonzero((types.to_numpy() == DP_TYPE) & (sides.to_numpy() == side)) == 1
        else -1
        for side in ("left", "right")
    ], dtype=int)
    if np.any(dp_indices < 0):
        raise ValueError("connectome must contain exactly one DP1m_adPN on each anatomical side")
    dp_ids = [str(labels[int(index)]) for index in dp_indices]
    return selected_type, selected_ids, indices.astype(int), dp_indices, dp_ids


def _cut_dp_output(brain, dp_indices: np.ndarray) -> None:
    syn = brain.net["default_synapses"]
    presynaptic = np.asarray(syn.i[:], dtype=int)
    edges = np.flatnonzero(np.isin(presynaptic, dp_indices))
    if edges.size == 0:
        raise ValueError("selected DP1m_adPN neurons have no outgoing simulation synapses")
    syn.w[edges] = 0 * b.mV


def _frame(t, fly, cmd, counts, dp, rates, orn):
    return {
        "t": float(t), "xyz": np.asarray(fly.pos(), dtype=float).reshape(-1).tolist(),
        "yaw": float(fly.yaw()), "cmd": float(cmd),
        "qpos": np.asarray(fly.data.qpos, dtype=float).reshape(-1).tolist(),
        "rates": [float(v) for v in rates], "counts": [int(v) for v in counts],
        "dp": [int(v) for v in dp], "orn": [int(v) for v in orn],
    }


def _gap_metrics(frames: list[dict], side: str) -> dict:
    xyz = np.asarray([frame["xyz"] for frame in frames], dtype=float)
    dense_xyz = np.concatenate(
        [xyz[i] + (xyz[i + 1] - xyz[i]) * (np.arange(5, dtype=float) / 5.0)[:, None]
         for i in range(len(xyz) - 1)] + [xyz[-1:]], axis=0
    )
    times = np.arange(len(dense_xyz), dtype=float) * (DT / 5.0)
    surfaces = {name: FRUIT_POINTS + offset for name, offset in FRUIT_OFFSETS.items()}
    gaps = {name: np.asarray([choice_gap.signed_surface_gap(point, pts) for point in dense_xyz])
            for name, pts in surfaces.items()}
    first = {
        name: (float(times[indices[0]]) if (indices := np.flatnonzero(values <= ENTRY_GAP_M)).size else None)
        for name, values in gaps.items()
    }
    if first["left"] is None and first["right"] is None:
        result = "no_entry"
        first_side = None
    elif first["left"] is not None and first["right"] is not None and first["left"] == first["right"]:
        result = "tie"
        first_side = None
    else:
        first_side = "left" if first["right"] is None or (first["left"] is not None and first["left"] < first["right"]) else "right"
        result = "correct_side_first" if first_side == side else "other_side_first"
    return {
        "entry_threshold_m": ENTRY_GAP_M,
        "first_entry_s": first,
        "minimum_surface_gap_m": {name: float(values.min()) for name, values in gaps.items()},
        "first_entry_side": first_side,
        "result": result,
    }


def run(side: str, seed: int, cut: bool = False, trace_path: Path = TRACE_PATH) -> Path:
    selected_type, selected_ids, dn_indices, dp_indices, dp_ids = _validated_trace_indices(ROOT, trace_path)
    orn_types = ("ORN_DM1", "ORN_DM4", "ORN_DP1m", "ORN_DM2", "ORN_VA2", "ORN_VM2")
    np.random.seed(seed)
    brain = flywire783.Brain(str(ROOT), seed, orn_types=orn_types)
    fly = flybody_wing.Fly(str(ROOT), g.FRUIT + np.array([0.18, 0.0, 0.0]), math.pi)
    decoder = AntennaSteering()
    source = g.FRUIT + np.array([0.0, -0.10 if side == "left" else 0.10, 0.0])

    # This mutation is applied before the first network step and affects both bilateral
    # DP1m_adPN source neurons, regardless of which side receives odor.
    if cut:
        _cut_dp_output(brain, dp_indices)

    sides = brain.sides
    orn_l = np.concatenate([brain.type_indices[name][sides[brain.type_indices[name]] == "left"] for name in orn_types])
    orn_r = np.concatenate([brain.type_indices[name][sides[brain.type_indices[name]] == "right"] for name in orn_types])
    dp_l = brain.type_indices[DP_TYPE][sides[brain.type_indices[DP_TYPE]] == "left"]
    dp_r = brain.type_indices[DP_TYPE][sides[brain.type_indices[DP_TYPE]] == "right"]
    if not np.array_equal(np.sort(np.r_[dp_l, dp_r]), np.sort(dp_indices)) or dp_l.size != 1 or dp_r.size != 1:
        raise ValueError("metadata-derived DP1m ids do not match the simulation's bilateral DP1m_adPN population")

    frames = [_frame(0.0, fly, 0.0, [0, 0], [0, 0], [0.0, 0.0], [0, 0])]
    for step in range(int(round(DURATION / DT))):
        rates = c._firing_rates(np.asarray(fly.pos(), dtype=float), fly.yaw(), source, "upwind")
        before = np.asarray(brain.monitor.count, dtype=np.int64).copy()
        brain.step(*rates, ms=10)
        delta = np.asarray(brain.monitor.count, dtype=np.int64) - before
        counts = delta[dn_indices]
        # Keep the established positive left-sign DNa15 decoder, driven only by measured spikes.
        cmd = float(np.asarray(decoder.step([counts[0]], [counts[1]], 1.0, DT)).reshape(-1)[0])
        dp = [int(delta[dp_l[0]]), int(delta[dp_r[0]])]
        orn = [int(delta[orn_l].sum()), int(delta[orn_r].sum())]
        fly.advance(SPEED, cmd, DT)
        frames.append(_frame((step + 1) * DT, fly, cmd, counts, dp, rates, orn))

    if len(frames) != 201:
        raise RuntimeError(f"full 2 s trial required, got {len(frames)} frames")
    metrics = _gap_metrics(frames, side)

    mode = "cut" if cut else "intact"
    payload = {
        "seed": int(seed), "side": side, "mode": mode,
        "selected_type": selected_type, "selected_ids": selected_ids,
        "dp_ids": dp_ids,
        "ended": bool(getattr(fly, "ended", False)), "frames": frames,
        "fruit_gap": metrics,
    }
    out = ROOT / "reports" / f"dp1m-{mode}-s{seed}-{side}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("side", choices=("left", "right"))
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--cut", action="store_true", help="zero outgoing weights from both DP1m_adPN cells before simulation")
    parser.add_argument("--trace", type=Path, default=TRACE_PATH)
    args = parser.parse_args(argv)
    print(run(args.side, args.seed, args.cut, args.trace))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
