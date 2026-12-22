"""Replay archived odor inputs through the existing connectome and trace cells.

This is a neural replay only: archived left/right firing rates are fed to
``Brain.step`` and no flight trajectory is recomputed.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REP = ROOT / "reports"
if str(ROOT / "experiments") not in sys.path:
    sys.path.insert(0, str(ROOT / "experiments"))

import flywire783

TRIALS = ("dp1m-intact-s31-left.json", "dp1m-intact-s31-right.json",
          "dp1m-intact-s43-left.json", "dp1m-intact-s43-right.json")
ORN_TYPES = ("ORN_DM1", "ORN_DM4", "ORN_DP1m", "ORN_DM2", "ORN_VA2", "ORN_VM2")
DP_TYPE = "DP1m_adPN"
BIN_MS = 10


def selected_paths(trace_path: Path) -> tuple[str, list[str], dict]:
    trace = json.loads(trace_path.read_text(encoding="utf-8"))
    typ, ids = trace.get("selected_type"), trace.get("selected_ids")
    paths = trace.get("baseline_pathways_and_spikes")
    if not isinstance(typ, str) or not isinstance(ids, list) or len(ids) != 2:
        raise ValueError("trace must identify selected_type and selected_ids [left, right]")
    if not isinstance(paths, dict):
        raise ValueError("trace must contain discovery paths")
    return typ, [str(v) for v in ids], paths


def _cell_metadata() -> tuple[list[str], np.ndarray, np.ndarray]:
    base = REP / "Drosophila_brain_model-main"
    ids = pd.read_csv(base / "Completeness_783.csv", index_col=0).index.astype(str).tolist()
    types = pd.read_csv(REP / "codex783-types.csv.gz", dtype=str).set_index("root_id")["primary_type"].reindex(ids).fillna("").to_numpy()
    sides = pd.read_csv(REP / "codex783-sides.csv.gz", dtype=str).set_index("root_id")["side"].reindex(ids).fillna("").to_numpy()
    return ids, types, sides


def _counts_delta(brain, rates: list[float], expected_steps: int) -> np.ndarray:
    before = np.asarray(brain.monitor.count, dtype=np.int64).copy()
    brain.step(*rates, ms=BIN_MS)
    delta = np.asarray(brain.monitor.count, dtype=np.int64) - before
    if delta.size != before.size:
        raise RuntimeError("brain monitor population size changed")
    return delta


def replay(trial_path: Path, trace_path: Path, out_path: Path) -> dict:
    trial = json.loads(trial_path.read_text(encoding="utf-8"))
    if trial.get("mode") != "intact":
        raise ValueError(f"expected intact archive: {trial_path}")
    frames = trial.get("frames")
    if not isinstance(frames, list) or len(frames) != 201:
        raise ValueError(f"{trial_path} must contain 201 archived frames")
    typ, chosen_ids, paths = selected_paths(trace_path)
    ids, types, sides = _cell_metadata()
    index = {rid: i for i, rid in enumerate(ids)}
    if typ not in types:
        raise ValueError(f"unknown selected type {typ}")
    selected = {"left": chosen_ids[0], "right": chosen_ids[1]}
    if any(rid not in index for rid in chosen_ids):
        raise ValueError("selected pathway cell missing from connectome")
    # Include each cell on each documented discovery path, preserving the
    # path's recorded role and order, without claiming unlike stages are homologous.
    path_cells = []
    for side in ("left", "right"):
        path = paths.get(side)
        if not isinstance(path, list):
            raise ValueError(f"trace paths[{side!r}] must be a list")
        for entry in path:
            rid = str(entry.get("root_id", "")) if isinstance(entry, dict) else str(entry)
            if rid not in index:
                raise ValueError(f"path cell {rid!r} missing from connectome")
            path_cells.append({"side": side, "root_id": rid,
                               "type": str(types[index[rid]]),
                               "anatomical_side": str(sides[index[rid]]),
                               "role": entry.get("role") if isinstance(entry, dict) else None,
                               "index": index[rid]})

    seed, side = int(trial["seed"]), str(trial["side"])
    np.random.seed(seed)
    brain = flywire783.Brain(str(ROOT), seed, orn_types=ORN_TYPES)
    orn_idx = {}
    for s in ("left", "right"):
        orn_idx[s] = np.concatenate([brain.type_indices[name][brain.sides[brain.type_indices[name]] == s]
                                     for name in ORN_TYPES])
    dp_idx = {s: brain.type_indices[DP_TYPE][brain.sides[brain.type_indices[DP_TYPE]] == s]
              for s in ("left", "right")}
    if any(len(v) != 1 for v in dp_idx.values()):
        raise ValueError("expected one bilateral DP1m_adPN cell")
    count_bins = []
    replay_frames = []
    input_rates = []
    for i, frame in enumerate(frames[1:]):
        rates = [float(v) for v in frame["rates"]]
        if len(rates) != 2:
            raise ValueError(f"frame {i+1} has invalid archived odor rates")
        input_rates.append(rates)
        delta = _counts_delta(brain, rates, len(frames) - 1)
        count_bins.append({cell["root_id"]: int(delta[cell["index"]]) for cell in path_cells})
        replay_frames.append({
            "t": float(frame["t"]), "rates_used_hz": rates,
            "counts": [int(delta[index[rid]]) for rid in chosen_ids],
            "dp": [int(delta[dp_idx[s][0]]) for s in ("left", "right")],
            "orn": [int(delta[orn_idx[s]].sum()) for s in ("left", "right")],
        })

    # Verify neural replay framewise against the source record. Trajectory is
    # provenance only; it is not simulated or compared to a newly generated path.
    comparisons = {"rates": [], "counts": [], "dp": [], "orn": []}
    for replayed, archived in zip(replay_frames, frames[1:]):
        comparisons["rates"].append(replayed["rates_used_hz"] == [float(v) for v in archived["rates"]])
        for key in comparisons:
            if key != "rates":
                comparisons[key].append(replayed[key] == archived[key])
    checks = {key: {"matching_frames": int(sum(values)), "total_frames": len(values),
                    "exact": bool(all(values))} for key, values in comparisons.items()}
    cells_out = [{k: v for k, v in cell.items() if k != "index"} for cell in path_cells]
    payload = {
        "status": "verified" if all(v["exact"] for v in checks.values()) else "failed_reproduction",
        "replay_kind": "archived_odor_rate_neural_replay_only",
        "trajectory_status": "archived_only_no_flight_rerun",
        "source_trial": str(trial_path), "seed": seed, "odor_side": side,
        "selected_type": typ, "selected_ids": selected,
        "path_cells": cells_out, "bin_ms": BIN_MS,
        "input_rates": {"source": "archived matching trial frame rates [left_hz, right_hz]",
                        "frame_count": len(input_rates), "first": input_rates[0],
                        "last": input_rates[-1]},
        "framewise_checks": checks,
        "archived_trajectory": {"frame_count": len(frames), "start_xyz": frames[0]["xyz"],
                                "end_xyz": frames[-1]["xyz"], "note": "copied as provenance; not rerun"},
        "spike_counts_per_10ms_bin": [
            {"t": float(frame["t"]), "cells": count_bins[i]}
            for i, frame in enumerate(frames[1:])
        ],
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    return payload


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, default=REP / "dp1m-trace.json")
    parser.add_argument("--trial", type=Path, action="append", help="archived intact JSON; repeatable (default: four seed 31/43 trials)")
    parser.add_argument("--out-dir", type=Path, default=REP)
    args = parser.parse_args(argv)
    trials = args.trial or [REP / name for name in TRIALS]
    failed = False
    for source in trials:
        out = args.out_dir / f"dp1m-relay-{source.stem}.json"
        try:
            if out.exists():
                raise FileExistsError(f"refusing to overwrite existing output: {out}")
            result = replay(source, args.trace, out)
            print(f"{result['status']}: {source.name} -> {out}")
            for name, check in result["framewise_checks"].items():
                print(f"  {name}: {check['matching_frames']}/{check['total_frames']} exact")
            failed |= result["status"] != "verified"
        except Exception as exc:
            failed = True
            print(f"failed_reproduction: {source}: {type(exc).__name__}: {exc}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
