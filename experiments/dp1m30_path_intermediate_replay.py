"""Measure all selected-path cells in six frozen old-rate neural replays.

Creates a fresh FlyWire Brain for each seed/condition, reuses the exact archived
ORN rates for the first 300 ms, and checks all previously recorded DP1m/DN bins.
This does not update selection or any frozen inputs.
"""
from __future__ import annotations

import gc
import hashlib
import json
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REP = ROOT / "reports"
SCREEN = REP / "dp1m30" / "screen"
TRACES = REP / "near-field-validation" / "dn" / "angle30"
OUT = SCREEN / "path-intermediate-replay.json"
SEEDS = (311, 313)
CONDITIONS = ("left", "right", "blank")
ORN_TYPES = ("ORN_DM1", "ORN_DM4", "ORN_DP1m", "ORN_DM2", "ORN_VA2", "ORN_VM2")

if str(ROOT / "experiments") not in sys.path:
    sys.path.insert(0, str(ROOT / "experiments"))
import flywire783


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def load_paths(selection, anatomy):
    by_type = {x["type"]: x for x in anatomy["eligible_types"]}
    records = []
    for typ in selection["selected_types"]:
        for side in ("left", "right"):
            selected_ids = set(map(str, selection["selected_ids"][typ][side]))
            candidates = [c for c in by_type[typ][f"{side}_cells"] if c["root_id"] in selected_ids]
            if not candidates:
                raise ValueError(f"no frozen path for selected {typ} {side} cell(s)")
            cell = min(candidates, key=lambda c: (c["distance_hops"], c["root_id"]))
            records.append({"type": typ, "side": side, "selected_root_id": cell["root_id"],
                            "distance_hops": cell["distance_hops"], "nodes": cell["path"]["nodes"],
                            "edges": cell["path"]["edges"]})
    return records


def run_one(seed: int, condition: str, path_records, root_index, old_replay):
    trace_path = TRACES / f"s{seed}-{condition}-r1.json"
    trace = json.loads(trace_path.read_text(encoding="utf-8"))
    frames = trace["frames"]
    bins = [f for f in frames if 0.0 < float(f["t_s"]) <= 0.30000001]
    if len(bins) != 30:
        raise ValueError(f"{trace_path}: expected exactly 30 bins, got {len(bins)}")
    rates = [[float(x) for x in f["rates_applied_hz_lr"]] for f in bins]
    if rates != old_replay["rates_applied_hz_lr"]:
        raise ValueError(f"input rate mismatch between archived source and frozen replay: {trace_path}")

    selected_ids = set()
    for p in path_records:
        selected_ids.update(str(n["root_id"]) for n in p["nodes"])
    unknown = selected_ids - set(root_index)
    if unknown:
        raise ValueError(f"selected path cell(s) absent from aligned v783 root IDs: {sorted(unknown)}")
    ordered_ids = sorted(selected_ids)
    indices = np.asarray([root_index[rid] for rid in ordered_ids], dtype=int)
    np.random.seed(seed)
    brain = flywire783.Brain(str(ROOT), seed, orn_types=ORN_TYPES)
    if len(brain.monitor.count) != len(root_index):
        raise ValueError(f"monitor/connectome size mismatch: {len(brain.monitor.count)} != {len(root_index)}")
    counts = {rid: [] for rid in ordered_ids}
    for pair in rates:
        before = np.asarray(brain.monitor.count, dtype=np.int64).copy()
        brain.step(pair[0], pair[1], ms=10)
        delta = np.asarray(brain.monitor.count, dtype=np.int64) - before
        for rid, ix in zip(ordered_ids, indices):
            counts[rid].append(int(delta[ix]))

    # Compare every observed path node against the matching prior replay stream.
    comparisons = {}
    for rid, values in counts.items():
        if rid in old_replay["per_cell_spikes"]:
            expected = [int(x) for x in old_replay["per_cell_spikes"][rid]]
            comparisons[rid] = {"source": "previous per_cell_spikes", "exact": values == expected,
                                "mismatch_bins": sum(a != b for a, b in zip(values, expected))}
        else:
            # Prior replay recorded bilateral DP1m type means. v783 has exactly
            # one DP1m_adPN per side, so its recorded mean is the cell count.
            node = next(n for p in path_records for n in p["nodes"] if str(n["root_id"]) == rid)
            if node["type"] == "DP1m_adPN":
                expected = [int(x) for x in old_replay["dp1m_adPN_per_cell_spikes"][node["side"]]]
                comparisons[rid] = {"source": "previous DP1m_adPN_per_cell_spikes", "exact": values == expected,
                                    "mismatch_bins": sum(a != b for a, b in zip(values, expected))}
    del brain
    gc.collect()
    return {"seed": seed, "condition": condition, "source_trace": str(trace_path.relative_to(ROOT)).replace("\\", "/"),
            "source_trace_sha256": sha(trace_path), "rates_exact_vs_frozen_replay": True,
            "path_cell_spikes": counts, "previous_replay_checks": comparisons,
            "all_previous_checks_exact": all(x["exact"] for x in comparisons.values())}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--enrich-existing", action="store_true",
                        help="add metadata classes to an already measured output without rerunning neurons")
    args = parser.parse_args()
    meta = pd.read_csv(REP / "codex783-sides.csv.gz", dtype=str).set_index("root_id")
    if args.enrich_existing:
        existing = json.loads(OUT.read_text(encoding="utf-8"))
        for path in existing.get("path_records", []):
            for node in path.get("nodes", []):
                rid = str(node["root_id"])
                if rid in meta.index:
                    node["super_class"] = str(meta.loc[rid, "super_class"])
        OUT.write_text(json.dumps(existing, indent=2, allow_nan=False), encoding="utf-8")
        print("Added v783 super_class metadata to existing measurements; no replay rerun.")
        return
    selection_path = SCREEN / "frozen-selection.json"
    anatomy_path = SCREEN / "anatomy.json"
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    if selection.get("status") != "frozen":
        raise ValueError(f"expected frozen selection; saw {selection.get('status')!r}")
    anatomy = json.loads(anatomy_path.read_text(encoding="utf-8"))
    path_records = load_paths(selection, anatomy)
    ids = pd.read_csv(REP / "Drosophila_brain_model-main" / "Completeness_783.csv", index_col=0).index.astype(str).tolist()
    root_index = {rid: i for i, rid in enumerate(ids)}
    observations = []
    for seed in SEEDS:
        for condition in CONDITIONS:
            replay_path = SCREEN / "replay" / f"s{seed}-{condition}.json"
            old_replay = json.loads(replay_path.read_text(encoding="utf-8"))
            observation = run_one(seed, condition, path_records, root_index, old_replay)
            observations.append(observation)
            print(f"s{seed}-{condition}: {len(observation['path_cell_spikes'])} cells, exact prior checks={observation['all_previous_checks_exact']}", flush=True)

    # Add per-node measured totals and silence/activity classifications by trial.
    activity = []
    for p in path_records:
        nodes = []
        for n in p["nodes"]:
            rid = str(n["root_id"])
            trial_stats = {}
            for obs in observations:
                values = obs["path_cell_spikes"][rid]
                total = sum(values)
                trial_stats[f"s{obs['seed']}-{obs['condition']}"] = {
                    "status": "inactive_zero_spikes" if total == 0 else "active_spikes_observed",
                    "total_spikes": total, "nonzero_bins": sum(x != 0 for x in values),
                    "counts_per_10ms_bin": values,
                }
            nodes.append({**n, "super_class": str(meta.loc[str(n["root_id"]), "super_class"]),
                          "activity_by_trial": trial_stats})
        activity.append({**p, "nodes": nodes})
    all_exact = all(o["all_previous_checks_exact"] for o in observations)
    payload = {
        "status": "verified_exact_replay" if all_exact else "replay_mismatch",
        "selection_status": selection["status"], "selected_types": selection["selected_types"],
        "path_observation_scope": "Four selected-type representative left/right paths. Fresh seeded neural runs replay the archived first 0.30 s ORN rates; only this separate measurement is added.",
        "claim_limit": "Activity is observed in replayed model cells; observed activation along an anatomical path does not establish causal transmission or steering.",
        "bin_ms": 10, "bin_count": 30, "path_records": activity,
        "trial_checks": observations,
        "inputs_sha256": {"frozen-selection.json": sha(selection_path), "anatomy.json": sha(anatomy_path),
                          **{f"replay/s{seed}-{cond}.json": sha(SCREEN / "replay" / f"s{seed}-{cond}.json")
                             for seed in SEEDS for cond in CONDITIONS}},
    }
    OUT.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    summary = []
    for p in activity:
        summary.append({"type": p["type"], "side": p["side"], "selected_root_id": p["selected_root_id"],
                        "node_activity": [{"root_id": n["root_id"], "type": n["type"],
                                           "class": n.get("super_class"),
                                           "totals": {k: v["total_spikes"] for k, v in n["activity_by_trial"].items()}}
                                          for n in p["nodes"]]})
    print(json.dumps({"status": payload["status"], "all_six_exact": all_exact,
                      "paths": summary, "output": str(OUT)}, indent=2))


if __name__ == "__main__":
    main()
