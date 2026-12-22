"""Read-only anatomy audit for six ORN classes and their matched PNs.

This script inspects the archived v783 connectome and the simulator's signed
weight convention. It does not instantiate or run the neural/flight model.
"""
from __future__ import annotations

import csv
import argparse
import json
from pathlib import Path

import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "reports" / "Drosophila_brain_model-main"
OUT = ROOT / "reports" / "radial-blank" / "anatomy"
ORN_TYPES = ("ORN_DM1", "ORN_DM4", "ORN_DP1m", "ORN_DM2", "ORN_VA2", "ORN_VM2")
SIDES = ("left", "right")


def write_observed_effective_inputs(paths: list[Path], out_path: Path) -> None:
    """Compute signed, count-weighted direct ORN event-drive proxy by PN type."""
    roots = pd.read_csv(BASE / "Completeness_783.csv", index_col=0).index.astype(str)
    root_to_i = {root: i for i, root in enumerate(roots)}
    types_df = pd.read_csv(ROOT / "reports" / "codex783-types.csv.gz", dtype=str).set_index("root_id").reindex(roots)
    sides_df = pd.read_csv(ROOT / "reports" / "codex783-sides.csv.gz", dtype=str).set_index("root_id").reindex(roots)
    neuron_types = types_df["primary_type"].fillna("").to_numpy()
    neuron_sides = sides_df["side"].fillna("").to_numpy()
    conn = pd.read_parquet(BASE / "Connectivity_783.parquet", columns=[
        "Presynaptic_Index", "Postsynaptic_Index", "Excitatory x Connectivity"])
    pre = conn["Presynaptic_Index"].to_numpy(dtype=int)
    post = conn["Postsynaptic_Index"].to_numpy(dtype=int)
    signed_weight = conn["Excitatory x Connectivity"].to_numpy(dtype=float)
    output_rows = []
    for path in paths:
        doc = json.loads(path.read_text(encoding="utf-8"))
        meta = doc.get("metadata", {})
        counts = doc.get("per_type_per_side_counts_per_bin", {})
        cell_ids = meta.get("cell_ids", {})
        if not counts or not cell_ids:
            raise ValueError(f"{path}: expected metadata.cell_ids and per_type_per_side_counts_per_bin")
        # Convert every archived per-cell time series into a root_id -> total spike count.
        orn_spikes: dict[int, int] = {}
        for orn in ORN_TYPES:
            for side in SIDES:
                ids = cell_ids.get(orn, {}).get(side, [])
                matrix = counts.get(orn, {}).get(side, [])
                totals = np.asarray(matrix, dtype=int).sum(axis=0) if matrix else np.zeros(len(ids), dtype=int)
                if len(ids) != len(totals):
                    raise ValueError(f"{path}: {orn}/{side} per-bin columns do not match the recorded root IDs")
                for rid, total in zip(ids, totals):
                    idx = root_to_i.get(str(rid))
                    if idx is None:
                        raise ValueError(f"{path}: unknown ORN root_id {rid}")
                    orn_spikes[idx] = int(total)
        pn_types = meta.get("pn_types_recorded", [])
        pn_spikes: dict[int, int] = {}
        pn_type_indices: dict[str, dict[str, list[int]]] = {}
        for pn_type in pn_types:
            pn_type_indices[pn_type] = {side: [] for side in SIDES}
            for side in SIDES:
                ids = cell_ids.get(pn_type, {}).get(side, [])
                matrix = counts.get(pn_type, {}).get(side, [])
                totals = np.asarray(matrix, dtype=int).sum(axis=0) if matrix else np.zeros(len(ids), dtype=int)
                if len(ids) != len(totals):
                    raise ValueError(f"{path}: {pn_type}/{side} per-bin columns do not match the recorded root IDs")
                for rid, total in zip(ids, totals):
                    idx = root_to_i.get(str(rid))
                    if idx is None:
                        raise ValueError(f"{path}: unknown PN root_id {rid}")
                    pn_spikes[idx] = int(total)
                    pn_type_indices[pn_type][side].append(idx)
        if not orn_spikes:
            raise ValueError(f"{path}: no recorded ORN spike counts")
        active_pre = np.fromiter(orn_spikes.keys(), dtype=int)
        active_counts = np.fromiter(orn_spikes.values(), dtype=float)
        observed_counts = np.zeros(len(roots), dtype=float)
        observed_counts[active_pre] = active_counts
        for pn_type in pn_types:
            input_mean_by_side: dict[str, float] = {}
            for calc_side in SIDES:
                calc_targets = pn_type_indices[pn_type][calc_side]
                calc_mask = np.isin(post, calc_targets)
                calc_pre, calc_post = pre[calc_mask], post[calc_mask]
                calc_w = signed_weight[calc_mask]
                calc_orn = np.isin(calc_pre, active_pre)
                calc_pos = {idx: j for j, idx in enumerate(calc_targets)}
                calc_vals = np.bincount(
                    np.fromiter((calc_pos[i] for i in calc_post[calc_orn]), dtype=int),
                    weights=calc_w[calc_orn] * observed_counts[calc_pre[calc_orn]],
                    minlength=len(calc_targets)) if calc_targets else np.asarray([])
                input_mean_by_side[calc_side] = float(calc_vals.mean()) if len(calc_vals) else 0.0
            for post_side in SIDES:
                target_ids = pn_type_indices[pn_type][post_side]
                target_mask = np.isin(post, target_ids)
                edge_pre = pre[target_mask]
                edge_post = post[target_mask]
                edge_w = signed_weight[target_mask]
                is_orn = np.isin(edge_pre, active_pre)
                contributions = edge_w[is_orn] * observed_counts[edge_pre[is_orn]]
                target_contributions = np.zeros(len(target_ids), dtype=float)
                if target_ids:
                    target_position = {idx: j for j, idx in enumerate(target_ids)}
                    target_contributions = np.bincount(
                        np.fromiter((target_position[i] for i in edge_post[is_orn]), dtype=int),
                        weights=contributions, minlength=len(target_ids))
                # Per-ORN-type and per-source-side partitions explain cross-glomerular
                # and contralateral direct drive without changing source weights.
                for orn in ORN_TYPES:
                    orn_index = np.flatnonzero(neuron_types == orn)
                    for source_side in SIDES:
                        selected = is_orn & np.isin(edge_pre, orn_index) & (neuron_sides[edge_pre] == source_side)
                        part = edge_w[selected] * observed_counts[edge_pre[selected]]
                        output_rows.append({
                            "trial_id": doc.get("trial_id", path.stem), "condition": doc.get("condition", ""),
                            "pn_type": pn_type, "pn_side": post_side, "orn_type": orn,
                            "orn_side": source_side, "pn_cell_count": len(target_ids),
                            "orn_spikes_total": int(sum(orn_spikes[i] for i in orn_index if neuron_sides[i] == source_side)),
                            "weighted_spike_event_sum_all_target_cells": float(part.sum()),
                            "mean_signed_weighted_spike_events_per_pn_cell": float(part.sum() / len(target_ids)) if target_ids else 0.0,
                            "total_direct_orn_input_mean_per_pn_cell": float(target_contributions.mean()) if len(target_ids) else 0.0,
                            "observed_pn_spikes_mean_per_cell": float(np.mean([pn_spikes[i] for i in target_ids])) if target_ids else 0.0,
                            "pn_output_mean_left_minus_right": float(
                                np.mean([pn_spikes[i] for i in pn_type_indices[pn_type]["left"]]) -
                                np.mean([pn_spikes[i] for i in pn_type_indices[pn_type]["right"]])
                            ) if pn_type_indices[pn_type]["left"] and pn_type_indices[pn_type]["right"] else None,
                            "direct_input_mean_left_minus_right": (
                                input_mean_by_side["left"] - input_mean_by_side["right"]
                                if pn_type_indices[pn_type]["left"] and pn_type_indices[pn_type]["right"] else None),
                            "units": "summed signed connectivity multiplier x observed ORN spikes; event-drive proxy, not voltage",
                        })
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(output_rows[0]))
        writer.writeheader()
        writer.writerows(output_rows)
    print(f"Wrote {out_path} ({len(output_rows)} rows)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--effective-input", type=Path, action="append", default=[],
                        help="screen/trial JSON with per-cell ORN and PN bin counts; repeat per condition")
    parser.add_argument("--effective-out", type=Path, default=OUT / "observed-orn-to-pn-event-drive.csv")
    args = parser.parse_args()
    if args.effective_input:
        write_observed_effective_inputs(args.effective_input, args.effective_out)
        return
    roots = pd.read_csv(BASE / "Completeness_783.csv", index_col=0).index.astype(str)
    types_df = pd.read_csv(ROOT / "reports" / "codex783-types.csv.gz", dtype=str)
    types_df = types_df.set_index("root_id").reindex(roots)
    sides_df = pd.read_csv(ROOT / "reports" / "codex783-sides.csv.gz", dtype=str)
    sides_df = sides_df.set_index("root_id").reindex(roots)
    types = types_df["primary_type"].fillna("").to_numpy()
    sides = sides_df["side"].fillna("").to_numpy()
    super_class = sides_df["super_class"].fillna("").to_numpy()

    conn = pd.read_parquet(BASE / "Connectivity_783.parquet", columns=[
        "Presynaptic_Index", "Postsynaptic_Index", "Excitatory x Connectivity"])
    pre = conn["Presynaptic_Index"].to_numpy(dtype=int)
    post = conn["Postsynaptic_Index"].to_numpy(dtype=int)
    weight = conn["Excitatory x Connectivity"].to_numpy(dtype=float)
    edge_data = pd.DataFrame({"pre": pre, "post": post, "weight": weight})
    edge_data["pre_type"] = types[pre]
    edge_data["post_type"] = types[post]
    edge_data["pre_side"] = sides[pre]
    edge_data["post_side"] = sides[post]
    edge_data["pre_super_class"] = super_class[pre]
    edge_data["positive_sum"] = weight.clip(min=0)
    edge_data["negative_sum"] = weight.clip(max=0)
    edge_data["edge"] = 1

    # Each ORN class is paired to the PN types bearing the same glomerulus label.
    pn_types = sorted({t for t in types if t.endswith(("_adPN", "_lPN", "_vPN", "_lvPN", "_ilPN"))})
    rows = []
    for orn in ORN_TYPES:
        glomerulus = orn.removeprefix("ORN_")
        matched = [t for t in pn_types if t.startswith(glomerulus + "_")]
        src_n_by_side = {s: int(np.sum((types == orn) & (sides == s))) for s in SIDES}
        target_n_by_side = {s: int(np.sum(np.isin(types, matched) & (sides == s))) for s in SIDES}
        grouped = edge_data[(edge_data.pre_type == orn) & edge_data.post_type.isin(matched)].groupby(
            ["pre_side", "post_side"], sort=False).agg(
                edge_count=("edge", "sum"), signed_connectivity_sum=("weight", "sum"),
                positive_sum=("positive_sum", "sum"), negative_sum=("negative_sum", "sum"))
        for pre_side in SIDES:
            for post_side in SIDES:
                vals = grouped.loc[(pre_side, post_side)] if (pre_side, post_side) in grouped.index else None
                edge_count = int(vals.edge_count) if vals is not None else 0
                signed = float(vals.signed_connectivity_sum) if vals is not None else 0.0
                positive = float(vals.positive_sum) if vals is not None else 0.0
                negative = float(vals.negative_sum) if vals is not None else 0.0
                src_n, target_n = src_n_by_side[pre_side], target_n_by_side[post_side]
                rows.append({
                    "orn_type": orn, "matched_pn_types": ";".join(t for t in pn_types if t.startswith(glomerulus + "_")),
                    "pre_side": pre_side, "post_side": post_side,
                    "orn_neuron_count_source_side": src_n, "matched_pn_neuron_count_target_side": target_n,
                    "edge_count": edge_count, "signed_connectivity_sum": signed,
                    "positive_sum": positive, "negative_sum": negative,
                    "mean_signed_weight_per_source_orn": float(signed / src_n) if src_n else 0.0,
                    "mean_signed_weight_per_target_pn": float(signed / target_n) if target_n else 0.0,
                })

    OUT.mkdir(parents=True, exist_ok=True)
    direct_path = OUT / "orn-to-matched-pn.csv"
    with direct_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    # Broader incoming anatomy to the matched PN set, grouped by annotated type
    # and side/class. This remains static anatomy; signs are the model's signed
    # connectivity multiplier, not measured transmitter identity.
    broad_rows = []
    for orn in ORN_TYPES:
        glomerulus = orn.removeprefix("ORN_")
        matched = [t for t in pn_types if t.startswith(glomerulus + "_")]
        incoming = edge_data[edge_data.post_type.isin(matched)]
        grouped = incoming.groupby(["pre_type", "pre_side", "pre_super_class"], dropna=False).agg(
            edge_count=("edge", "sum"), signed_connectivity_sum=("weight", "sum"),
            positive_sum=("positive_sum", "sum"), negative_sum=("negative_sum", "sum"),
            presynaptic_neuron_count_with_edges=("pre", "nunique"))
        for (typ, side, cls), vals in grouped.iterrows():
            broad_rows.append({"matched_glomerulus": glomerulus, "presynaptic_type": typ,
                               "presynaptic_side": side, "annotated_super_class": cls,
                               "edge_count": int(vals.edge_count), "presynaptic_neuron_count_with_edges": int(vals.presynaptic_neuron_count_with_edges),
                               "signed_connectivity_sum": float(vals.signed_connectivity_sum),
                               "positive_sum": float(vals.positive_sum), "negative_sum": float(vals.negative_sum)})
    broad_path = OUT / "matched-pn-all-inputs.csv"
    with broad_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(broad_rows[0]))
        writer.writeheader()
        writer.writerows(broad_rows)

    # Compact key findings and exact implementation semantics for interpretation.
    lines = [
        "# Radial blank: PN input anatomy audit", "",
        "This is a read-only connectome analysis; it runs no neural or flight simulation and does not modify connectivity.", "",
        "## How to read the table", "",
        "`orn-to-matched-pn.csv` groups direct edges from each of six ORN classes to PN types with the same glomerulus prefix, split by presynaptic and postsynaptic side. Same-side entries are ipsilateral; opposite-side entries reveal contralateral anatomy. `mean_signed_weight_per_source_orn` divides the edge-weight sum by all source ORNs on that side (including ORNs without a detected edge); the target-normalized column similarly uses all matched PN cells on that side.", "",
        "The upstream model reads `Presynaptic_Index` as Brian `i` and `Postsynaptic_Index` as `j`; an emitted presynaptic spike applies `g_post += w`. It sets `w = (Excitatory x Connectivity) * 0.275 mV`, and the neuron equation adds `g` to membrane drive. Therefore positive entries are depolarizing in this implementation and negative entries are hyperpolarizing. This is an effective signed model weight per presynaptic spike, not a firing-rate-weighted drive estimate.", "",
        "## Limitations", "",
        "Counts and sums depend on the archived v783 cell indexing and type/side annotations. The analysis does not establish biological neurotransmitter identity, synaptic release efficacy, timing, firing rates, causal influence, or behavioral effect. `matched-pn-all-inputs.csv` is a structural inventory of all annotated presynaptic types/classes into the matched PN set; its positive/negative bins describe signed model weights, not proof that each anatomical input is excitatory/inhibitory in vivo.", "",
        "`observed-orn-to-pn-event-drive.csv` can be generated from archived screen records with `--effective-input`. It multiplies each recorded ORN cell's total spikes by each direct signed edge weight, sums over edges and averages across target PN cells. Rows partition that total by all six ORN types and both source sides, including cross-glomerular and contralateral edges. The per-PN-type left-minus-right proxy and measured PN spike-count difference are included for context; their units differ, and their association is not causal. The archived radial blank screen has no odor source but retains baseline encoder rates, so it has nonzero observed ORN spikes; it is not a zero-spike blank.", "",
        "The proxy excludes other presynaptic types, spike timing, delays, synaptic decay, membrane state and the 0.275 mV scale factor. It is a signed summed event-drive proxy, not voltage or a prediction of PN firing.", "",
        "## Highest-magnitude direct ORN to matched PN rows", "",
        "| ORN → matched PN | pre → post side | edges | signed sum | positive | negative | per source ORN |", "|---|---:|---:|---:|---:|---:|---:|",
    ]
    strongest = sorted(rows, key=lambda r: abs(r["signed_connectivity_sum"]), reverse=True)[:12]
    for r in strongest:
        lines.append(f"| {r['orn_type']} → {r['matched_pn_types']} | {r['pre_side']} → {r['post_side']} | {r['edge_count']} | {r['signed_connectivity_sum']:.6g} | {r['positive_sum']:.6g} | {r['negative_sum']:.6g} | {r['mean_signed_weight_per_source_orn']:.6g} |")
    lines += ["", f"Detailed tables: `{direct_path.name}` and `{broad_path.name}`.", ""]
    (OUT / "README.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {direct_path} ({len(rows)} rows), {broad_path} ({len(broad_rows)} rows), and {OUT / 'README.md'}")


if __name__ == "__main__":
    main()
