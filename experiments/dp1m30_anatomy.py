"""Audit v783 directed connectivity from DP1m_adPN cells to descending cells.

This is an anatomical reachability screen only; connectivity does not establish
functional modulation or causal steering. One deterministic shortest path is
retained per reachable descending cell, rather than enumerating all paths.
"""
from __future__ import annotations

import hashlib
import json
from collections import deque
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REP = ROOT / "reports"
BASE = REP / "Drosophila_brain_model-main"
OUT = REP / "dp1m30" / "screen" / "anatomy.json"
MAX_HOPS = 3


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    completeness = BASE / "Completeness_783.csv"
    conn_path = BASE / "Connectivity_783.parquet"
    types_path = REP / "codex783-types.csv.gz"
    sides_path = REP / "codex783-sides.csv.gz"
    root_ids = pd.read_csv(completeness, index_col=0).index.astype(str).tolist()
    root_index = {rid: i for i, rid in enumerate(root_ids)}

    def read_meta(path: Path, col: str) -> list[str]:
        frame = pd.read_csv(path, dtype=str)
        key = "root_id" if "root_id" in frame.columns else frame.columns[0]
        if col not in frame.columns:
            raise ValueError(f"{col!r} missing from {path}")
        aligned = frame.set_index(key).reindex(root_ids)[col].fillna("").astype(str)
        return aligned.tolist()

    types = read_meta(types_path, "primary_type")
    sides = read_meta(sides_path, "side")
    side_frame = pd.read_csv(sides_path, dtype=str)
    side_key = "root_id" if "root_id" in side_frame.columns else side_frame.columns[0]
    sc_col = next((c for c in side_frame.columns if c.lower().replace("_", "") == "superclass"), None)
    if sc_col is None:
        raise ValueError("super_class annotation missing in codex783-sides.csv.gz")
    superclasses = side_frame.set_index(side_key).reindex(root_ids)[sc_col].fillna("").astype(str).tolist()

    con = pd.read_parquet(conn_path, columns=["Presynaptic_Index", "Postsynaptic_Index", "Excitatory x Connectivity"])
    # Compact CSR-like outgoing adjacency avoids Python objects per edge (the
    # source table has >15 million nonzero rows). Preserve duplicate rows and
    # each signed weight as stored in parquet.
    import numpy as np
    pre = con["Presynaptic_Index"].to_numpy(dtype=np.int32)
    post = con["Postsynaptic_Index"].to_numpy(dtype=np.int32)
    weight = con["Excitatory x Connectivity"].to_numpy(dtype=np.float64)
    keep = weight != 0.0
    pre, post, weight = pre[keep], post[keep], weight[keep]
    if np.any(pre < 0) or np.any(post < 0) or np.any(pre >= len(root_ids)) or np.any(post >= len(root_ids)):
        raise ValueError("connectivity index outside root ID table")
    signs = {"positive": int(np.count_nonzero(weight > 0)),
             "negative": int(np.count_nonzero(weight < 0))}
    order = np.lexsort((weight, post, pre))
    pre, post, weight = pre[order], post[order], weight[order]
    del con, order, keep
    offsets = np.zeros(len(root_ids) + 1, dtype=np.int64)
    np.cumsum(np.bincount(pre, minlength=len(root_ids)), out=offsets[1:])

    sources = sorted((i for i, t in enumerate(types) if t == "DP1m_adPN"), key=lambda i: root_ids[i])
    if not sources:
        raise ValueError("no DP1m_adPN cells in aligned metadata")
    # Per source, deterministic BFS gives at most one shortest representative
    # path to each node. The queue never explores beyond three synapses.
    path_by_source: dict[int, dict[int, tuple[list[int], list[float]]]] = {}
    for source in sources:
        found: dict[int, tuple[list[int], list[float]]] = {source: ([source], [])}
        queue = deque([source])
        while queue:
            node = queue.popleft()
            nodes, weights = found[node]
            if len(weights) >= MAX_HOPS:
                continue
            for edge_i in range(int(offsets[node]), int(offsets[node + 1])):
                nxt, edge_weight = int(post[edge_i]), float(weight[edge_i])
                if nxt not in found:
                    found[nxt] = (nodes + [nxt], weights + [edge_weight])
                    queue.append(nxt)
        path_by_source[source] = found

    descending = [i for i, sc in enumerate(superclasses) if sc.strip().lower() == "descending"]
    groups: dict[str, dict[str, list[dict]]] = {}
    for target in descending:
        typ, side = types[target], sides[target].strip().lower()
        if not typ or side not in ("left", "right"):
            continue
        candidates = []
        for source in sources:
            entry = path_by_source[source].get(target)
            if entry is not None:
                nodes, weights = entry
                candidates.append((len(weights), root_ids[source], nodes, weights))
        if not candidates:
            continue
        hops, _, nodes, weights = min(candidates, key=lambda p: (p[0], p[1]))
        node_objs = [{"root_id": root_ids[i], "type": types[i], "side": sides[i]} for i in nodes]
        edge_objs = [{"from_root_id": root_ids[a], "to_root_id": root_ids[b], "signed_weight": w}
                     for a, b, w in zip(nodes, nodes[1:], weights)]
        cell = {"root_id": root_ids[target], "type": typ, "side": sides[target],
                "distance_hops": hops, "path": {"nodes": node_objs, "edges": edge_objs}}
        groups.setdefault(typ, {"left_cells": [], "right_cells": []})[f"{side}_cells"].append(cell)

    eligible = []
    for typ in sorted(groups):
        group = groups[typ]
        for key in group:
            group[key].sort(key=lambda c: c["root_id"])
        if group["left_cells"] and group["right_cells"]:
            # `paths` is the selection worker's expected path-evidence field;
            # retain all reachable cells, so selected type-wide pools remain
            # distinguishable from their anatomical subset.
            eligible.append({"type": typ, **group,
                             "paths": {"left": group["left_cells"],
                                       "right": group["right_cells"]}})

    prior_path = REP / "dp1m-trace.json"
    selected_type = None
    if prior_path.exists():
        selected_type = json.loads(prior_path.read_text(encoding="utf-8")).get("selected_type")
    selected_example = next((x for x in eligible if x["type"] == selected_type), None)
    payload = {
        "schema_version": 1,
        "status": "bilateral_anatomical_candidates_found" if eligible else "no_bilateral_anatomical_candidates",
        "analysis_kind": "anatomical_connectivity_reachability_only",
        "claim_limit": "Reachability is not evidence of functional response or causal steering.",
        "path_definition": "Directed nonzero v783 edges; at most three synapses; one deterministic shortest representative path per reachable descending cell.",
        "subset_definition": "eligible_types includes descending-superclass cells reachable from any DP1m_adPN source on both left and right. These anatomical cells are a subset; a separate functional type-wide pool must be specified explicitly and must not be inferred from this list.",
        "max_hops": MAX_HOPS,
        "edge_counts_by_sign": signs,
        "source_cells": [{"root_id": root_ids[i], "type": types[i], "side": sides[i]} for i in sources],
        "eligible_types": eligible,
        "prior_selected_type": selected_type,
        "selected_type_example": selected_example,
        "input_digests_sha256": {str(p.relative_to(ROOT)): sha256(p) for p in (completeness, conn_path, types_path, sides_path)},
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({"status": payload["status"], "eligible_types": len(eligible),
                      "left_sources": sum(sides[i].lower() == "left" for i in sources),
                      "right_sources": sum(sides[i].lower() == "right" for i in sources),
                      "edge_counts_by_sign": signs, "selected_type": selected_type,
                      "selected_type_anatomically_eligible": selected_example is not None,
                      "output": str(OUT)}, indent=2))


if __name__ == "__main__":
    main()
