"""Analyze archived bilateral banana lateralization trials without changing inputs."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
sys.path.insert(0, str(ROOT / "experiments"))
import banana_guard
from banana_choice_gap import signed_surface_gap

WINDOWS = [(0, .25), (.25, .5), (.5, 1), (1, 2), (0, 2)]
TRIALS = [
    ("dna15-baseline-left", "seed7", "baseline", "left", "dna15"),
    ("dna15-baseline-right", "seed7", "baseline", "right", "dna15"),
    ("dna15-block-left", "seed7", "block", "left", "dna15"),
    ("dna15-block-right", "seed7", "block", "right", "dna15"),
    ("lateral-dm1-baseline-s19-left", "seed19", "baseline", "left", "dm1"),
    ("lateral-dm1-baseline-s19-right", "seed19", "baseline", "right", "dm1"),
    ("lateral-dm1-block-s19-left", "seed19", "block", "left", "dm1"),
    ("lateral-dm1-block-s19-right", "seed19", "block", "right", "dm1"),
    ("lateral-cider-baseline-s19-left", "seed19", "baseline", "left", "cider"),
    ("lateral-cider-baseline-s19-right", "seed19", "baseline", "right", "cider"),
    ("lateral-cider-block-s19-left", "seed19", "block", "left", "cider"),
    ("lateral-cider-block-s19-right", "seed19", "block", "right", "cider"),
]
BANANA = np.round(np.asarray(banana_guard._banana_pts(), float), 6)
OFFSETS = {"left": np.array([0., -.10, 0.]), "right": np.array([0., .10, 0.])}


def _frame_arrays(frames: list[dict]) -> dict[str, np.ndarray]:
    out = {key: np.asarray([f[key] for f in frames], float) for key in ("t", "xyz", "yaw", "cmd", "pn", "rates")}
    out["counts"] = np.asarray([f["counts"] for f in frames], float)
    out["orn"] = np.asarray([f.get("orn", [0, 0]) for f in frames], float)
    return out


def _gap_metrics(xyz: np.ndarray, side: str) -> dict:
    # Frames are sampled every 10 ms; interpolate five equal subintervals (2 ms).
    points = np.concatenate([xyz[i] + (xyz[i + 1] - xyz[i]) * np.arange(5)[:, None] / 5
                             for i in range(len(xyz) - 1)] + [xyz[-1:]], axis=0)
    fruits = {s: BANANA + off for s, off in OFFSETS.items()}
    gaps = {s: np.asarray([signed_surface_gap(p, fruits[s]) for p in points]) for s in fruits}
    ts = np.arange(len(points)) * .002
    entry_threshold_m = 0.020
    first = {s: (float(ts[np.flatnonzero(g <= entry_threshold_m)[0]]) if np.any(g <= entry_threshold_m) else None)
              for s, g in gaps.items()}
    winner = None
    if first["left"] is not None and first["right"] is not None:
        if first["left"] < first["right"]: winner = "left"
        elif first["right"] < first["left"]: winner = "right"
    elif first["left"] is not None: winner = "left"
    elif first["right"] is not None: winner = "right"
    return {"entry_threshold_m": entry_threshold_m, "first_entry_s": first,
            "minimum_surface_gap_m": {s: float(g.min()) for s, g in gaps.items()},
            "correct_side": side, "first_entry_side": winner,
            "correct_side_first": bool(winner == side), "tie_or_no_entry": winner is None}


def _window_metrics(a: dict[str, np.ndarray], family: str, cider: bool, run: str) -> list[dict]:
    rows = []
    t = a["t"]
    for start, end in WINDOWS:
        # Activity in frame t represents (t - 0.01, t], so windows use end stamps.
        mask = (t > start + 1e-9) & (t <= end + 1e-9)
        orn = a["orn"][mask] if cider else a["orn"][mask]
        pn = a["pn"][mask]
        yaw_unwrapped = np.unwrap(a["yaw"])
        i0 = int(np.argmin(np.abs(t - start)))
        i1 = int(np.argmin(np.abs(t - end)))
        yaw_net = float(np.rad2deg(yaw_unwrapped[i1] - yaw_unwrapped[i0]))
        rows.append({"run": run, "layer": family, "window_start_s": start, "window_end_s": end,
                     "sample_count": int(mask.sum()), "ORN_left_raw": float(orn[:, 0].sum()), "ORN_right_raw": float(orn[:, 1].sum()),
                     "ORN_left_per_cell": float(orn[:, 0].sum() / 35), "ORN_right_per_cell": float(orn[:, 1].sum() / 33),
                     "PN_left": float(pn[:, 0].sum()), "PN_right": float(pn[:, 1].sum()),
                     "DNa15_left": float(a["counts"][mask, 0].sum()), "DNa15_right": float(a["counts"][mask, 1].sum()),
                     "yaw_net_deg": yaw_net, "yaw_mean_rad": float(np.angle(np.mean(np.exp(1j * a["yaw"][mask])))) if mask.any() else None})
    return rows


def _structural_analysis() -> dict:
    base = REPORTS / "Drosophila_brain_model-main"
    needed = [base / "Completeness_783.csv", base / "Connectivity_783.parquet",
              REPORTS / "codex783-types.csv.gz", REPORTS / "codex783-sides.csv.gz"]
    if not all(p.is_file() for p in needed):
        return {"available": False, "missing": [str(p.relative_to(ROOT)) for p in needed if not p.is_file()]}
    import pandas as pd
    root_ids = pd.read_csv(needed[0], index_col=0).index.astype(str)
    types_df = pd.read_csv(needed[2], dtype=str)
    types_df = types_df.set_index("root_id" if "root_id" in types_df else types_df.columns[0]).reindex(root_ids)
    sides_df = pd.read_csv(needed[3], dtype=str)
    sides_df = sides_df.set_index("root_id" if "root_id" in sides_df else sides_df.columns[0]).reindex(root_ids)
    types = types_df["primary_type"].fillna("").to_numpy()
    sides = sides_df["side"].fillna("").to_numpy()
    conn = pd.read_parquet(needed[1], columns=["Presynaptic_Index", "Postsynaptic_Index", "Excitatory x Connectivity"])
    orn_ids = np.flatnonzero(types == "ORN_DM1")
    lpn_ids = np.flatnonzero(types == "DM1_lPN")
    groups: dict[str, dict[str, float]] = {}
    for pre_side in ("left", "right"):
        for post_side in ("left", "right"):
            selected = conn[conn.Presynaptic_Index.isin(orn_ids) & conn.Postsynaptic_Index.isin(lpn_ids)]
            selected = selected[(sides[selected.Presynaptic_Index.to_numpy(int)] == pre_side) &
                                (sides[selected.Postsynaptic_Index.to_numpy(int)] == post_side)]
            groups[f"{pre_side}_ORN_DM1_to_{post_side}_DM1_lPN"] = {
                "edge_count": int(len(selected)), "signed_weight_sum": float(selected["Excitatory x Connectivity"].sum())}
    root_to_i = {rid: i for i, rid in enumerate(root_ids)}
    direct_drive = {}
    # Match banana_dn_probe_trace.py's archived whole-neuron count extraction.
    for condition in ("odor-left", "odor-right"):
        npz = REPORTS / f"banana-dn-probe-{condition}.npz"
        if not npz.is_file():
            direct_drive[condition] = {"available": False, "missing": npz.name}
            continue
        archive = np.load(npz)
        key = next((k for k in archive.files if "count" in k.lower()), archive.files[0])
        spikes = np.asarray(archive[key])
        if spikes.ndim > 1:
            spikes = spikes[:, -1] if spikes.shape[0] == len(root_ids) else spikes[-1, :]
        spikes = spikes.astype(float).ravel()
        detail = {}
        for post_side in ("left", "right"):
            target_idx = np.flatnonzero((types == "DM1_lPN") & (sides == post_side))
            rows = conn[conn.Postsynaptic_Index.isin(target_idx)]
            pre_idx = rows.Presynaptic_Index.to_numpy(int)
            weights = rows["Excitatory x Connectivity"].to_numpy(float)
            contributions = weights * spikes[pre_idx]
            is_orn = np.isin(pre_idx, orn_ids)
            detail[post_side] = {
                "all_presynaptic_signed_spike_weight_sum": float(contributions.sum()),
                "all_presynaptic_positive_weight_contribution": float(contributions[weights > 0].sum()),
                "all_presynaptic_negative_weight_contribution": float(contributions[weights < 0].sum()),
                "direct_orn_dm1_signed_spike_weight_sum": float(contributions[is_orn].sum()),
                "direct_orn_dm1_positive_weight_contribution": float(contributions[is_orn & (weights > 0)].sum()),
                "direct_orn_dm1_negative_weight_contribution": float(contributions[is_orn & (weights < 0)].sum()),
                "target_neuron_count": int(len(target_idx)),
                "input_edge_count": int(len(rows)),
            }
        direct_drive[condition] = {"available": True, "count_file": npz.name, "target_sides": detail,
                                   "interpretation": "static signed edge weight multiplied by archived whole-neuron spike count; not a time-aligned or causal drive estimate"}
    return {"available": True, "method": "v783 direct ORN_DM1 -> DM1_lPN edges; sum signed Excitatory x Connectivity grouped by pre/post side",
            "groups": groups, "orn_neurons": int(len(orn_ids)), "lpn_neurons": int(len(lpn_ids)),
            "archived_spike_weight_totals": direct_drive,
            "causal_limit": "Anatomical signed connectivity and aggregate spike-weight totals do not establish effective drive or causal behavioral contribution."}


def main() -> None:
    results, window_rows = {}, []
    for stem, cohort, mode, side, layer in TRIALS:
        path = REPORTS / f"{stem}.json"
        if not path.is_file():
            results[stem] = {"available": False, "missing": path.name}
            continue
        doc = json.loads(path.read_text(encoding="utf-8"))
        frames = doc.get("frames", [])
        record = {"available": True, "file": path.name, "cohort": cohort, "mode": mode, "target_side": side,
                  "seed": doc.get("seed"), "ended": doc.get("ended"), "frame_count": len(frames)}
        if len(frames) < 2:
            record["error"] = "insufficient frames"
            results[stem] = record
            continue
        a = _frame_arrays(frames)
        duration = float(a["t"][-1] - a["t"][0])
        record["duration_s"] = duration
        record["validation"] = {"duration_2s": bool(abs(duration - 2.) < 1e-8),
                                "ended_false": doc.get("ended") is False,
                                "frame_schema": bool(a["xyz"].shape == (len(frames), 3) and a["counts"].shape == (len(frames), 4)
                                                      and a["pn"].shape == (len(frames), 2) and a["rates"].shape == (len(frames), 2))}
        record["gaps"] = _gap_metrics(a["xyz"], side)
        record["counts_total"] = {"counts": a["counts"].sum(0).tolist(), "orn_field": a["orn"].sum(0).tolist(),
                                   "pn": a["pn"].sum(0).tolist(), "rates_sum": a["rates"].sum(0).tolist()}
        if layer == "cider":
            # Preserve all named activity populations; do not pool unrelated PNs.
            activity_types = {}
            for fr in frames:
                for typ, values in fr.get("activity", {}).items():
                    activity_types.setdefault(typ, []).append(values)
            record["activity_populations"] = {}
            for typ, rows in activity_types.items():
                vals = np.asarray(rows, float)
                if vals.ndim == 2 and vals.shape[0] == len(frames) and vals.shape[1] == 2:
                    n_cells = next((fr.get("n_cells", {}).get(typ) for fr in frames if typ in fr.get("n_cells", {})), None)
                    measured_total = vals[a["t"] > 1e-9].sum(0)
                    record["activity_populations"][typ] = {"n_cells": n_cells, "raw_total_by_side": measured_total.tolist(),
                                                            "per_cell_total_by_side": (measured_total / float(n_cells)).tolist() if n_cells else None}
            record["activity_window_sums"] = {}
            tvals = a["t"]
            for typ, rows in activity_types.items():
                vals = np.asarray(rows, float)
                if vals.ndim != 2 or vals.shape != (len(frames), 2):
                    continue
                record["activity_window_sums"][typ] = {}
                n_cells = next((fr.get("n_cells", {}).get(typ) for fr in frames if typ in fr.get("n_cells", {})), None)
                for start, end in WINDOWS:
                    mask = (tvals > start + 1e-9) & (tvals <= end + 1e-9)
                    total = vals[mask].sum(0)
                    record["activity_window_sums"][typ][f"{start:g}-{end:g}"] = {
                        "sample_count": int(mask.sum()), "raw_left": float(total[0]), "raw_right": float(total[1]),
                        "per_cell_left": float(total[0] / n_cells) if n_cells else None,
                        "per_cell_right": float(total[1] / n_cells) if n_cells else None}
            # Use specified ORN_DM1 activity for comparable window rows.
            orn_rows = [fr.get("activity", {}).get("ORN_DM1", [0, 0]) for fr in frames]
            a["orn"] = np.asarray(orn_rows, float)
        else:
            record["activity_populations"] = None
        family = "cider" if layer == "cider" else layer
        run_windows = _window_metrics(a, family, layer == "cider", stem)
        window_rows.extend(run_windows)
        expected_samples = [25, 25, 50, 100, 200]
        sample_counts_ok = [row["sample_count"] for row in run_windows] == expected_samples
        partition = run_windows[:4]
        partition_sums_match = all(np.isclose(sum(row[field] for row in partition), run_windows[4][field])
                                   for field in ("ORN_left_raw", "ORN_right_raw", "PN_left", "PN_right", "DNa15_left", "DNa15_right"))
        record["window_partition_validation"] = {"expected_sample_counts": expected_samples,
                                                 "actual_sample_counts": [row["sample_count"] for row in run_windows],
                                                 "sample_counts_match": sample_counts_ok,
                                                 "first_four_windows_sum_to_0_2_s": bool(partition_sums_match)}
        results[stem] = record
    # Compare paired odor-left and odor-right runs for the same seed/profile/mode/window.
    by_key = {}
    for stem, rec in results.items():
        if not rec.get("available"):
            continue
        a = _frame_arrays(json.loads((REPORTS / rec["file"]).read_text(encoding="utf-8"))["frames"])
        layer = next(x[4] for x in TRIALS if x[0] == stem)
        if layer == "cider":
            a["orn"] = np.asarray([fr.get("activity", {}).get("ORN_DM1", [0, 0]) for fr in json.loads((REPORTS / rec["file"]).read_text(encoding="utf-8"))["frames"]], float)
        rec["window_layer_sums"] = _window_metrics(a, layer, layer == "cider", stem)
        key = (rec["cohort"], rec["mode"], layer)
        by_key.setdefault(key, {})[rec["target_side"]] = rec["window_layer_sums"]
    comparisons = []
    for key, pair in by_key.items():
        if "left" not in pair or "right" not in pair:
            continue
        for lrow, rrow in zip(pair["left"], pair["right"]):
            layer = key[2]
            # Paired odor sign, evaluated independently at each measured layer.
            layer_deltas = {}
            for name, left_key, right_key in (("ORN_DM1", "ORN_left_per_cell", "ORN_right_per_cell"),
                                               ("DM1_lPN", "PN_left", "PN_right"),
                                               ("DNa15", "DNa15_left", "DNa15_right")):
                ld0 = lrow[left_key] - lrow[right_key]
                rd0 = rrow[left_key] - rrow[right_key]
                layer_deltas[name] = {"left_odor_delta": ld0, "right_odor_delta": rd0,
                                      "expected_signs_preserved": bool(ld0 > 0 and rd0 < 0),
                                      "sign_status": "+" if ld0 > 0 and rd0 < 0 else ("0" if ld0 == 0 and rd0 == 0 else "-")}
            ld = layer_deltas["ORN_DM1"]["left_odor_delta"]
            rd = layer_deltas["ORN_DM1"]["right_odor_delta"]
            comparisons.append({"cohort": key[0], "mode": key[1], "layer": layer,
                                "window_start_s": lrow["window_start_s"], "window_end_s": lrow["window_end_s"],
                                "measured_layer_signs": layer_deltas,
                                "ORN_delta_left_odor": ld, "ORN_delta_right_odor": rd,
                                "ORN_expected_signs_preserved": bool(ld > 0 and rd < 0),
                                "ORN_sign_status": "+" if ld > 0 and rd < 0 else ("0" if ld == 0 and rd == 0 else "-"),
                                "PN_delta_left_odor": lrow["PN_left"] - lrow["PN_right"],
                                "PN_delta_right_odor": rrow["PN_left"] - rrow["PN_right"],
                                "DNa15_delta_left_odor": lrow["DNa15_left"] - lrow["DNa15_right"],
                                "DNa15_delta_right_odor": rrow["DNa15_left"] - rrow["DNa15_right"]})
    first_failures = []
    for key in sorted({(c["cohort"], c["mode"], c["layer"]) for c in comparisons}):
        for start, end in WINDOWS:
            seq = [c for c in comparisons if (c["cohort"], c["mode"], c["layer"]) == key and c["window_start_s"] == start and c["window_end_s"] == end]
            if seq:
                measures = seq[0]["measured_layer_signs"]
                failed = next((name for name in ("ORN_DM1", "DM1_lPN", "DNa15")
                               if not measures[name]["expected_signs_preserved"]), None)
                first_failures.append({"cohort": key[0], "mode": key[1], "profile": key[2],
                                       "window_start_s": start, "window_end_s": end,
                                       "first_measured_layer_where_expected_odor_sign_fails": failed,
                                       "signed_deltas_by_layer": measures,
                                       "interpretation": "A measured layer does or does not preserve expected odor sign; this does not imply total loss of location information."})
    out = {"description": "Archived lateralization analysis; no simulation was run and inputs were not modified.",
           "gap_definition": "signed_surface_gap to rounded banana_guard._banana_pts() shifted Y -0.10 m (left), +0.10 m (right); entry at gap <= 0.020 m; 10 ms frames linearly interpolated every 2 ms; ties are not success.",
           "window_definition": "Frame at t contains activity over (t-0.01,t]; spike sums use end stamps satisfying start < t <= end. Yaw net is actual unwrapped yaw(end)-yaw(start). Window sample counts should be 25,25,50,100,200; disjoint windows partition 0.01-2.00 s.",
           "runs": results, "paired_odor_comparisons": comparisons, "first_sign_failures_by_window": first_failures,
           "structural_orn_to_lpn": _structural_analysis(),
           "partial_run_count": sum(bool(v.get("available")) for v in results.values()), "expected_run_count": len(TRIALS)}
    (REPORTS / "laterality-summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    csv_path = REPORTS / "laterality-windows.csv"
    fields = ["run", "layer", "window_start_s", "window_end_s", "sample_count", "ORN_left_raw", "ORN_right_raw", "ORN_left_per_cell", "ORN_right_per_cell", "PN_left", "PN_right", "DNa15_left", "DNa15_right", "yaw_net_deg", "yaw_mean_rad"]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader(); writer.writerows(window_rows)
    print(json.dumps({"available": out["partial_run_count"], "expected": len(TRIALS), "windows": len(window_rows),
                      "structural_available": out["structural_orn_to_lpn"]["available"]}))


if __name__ == "__main__":
    main()
