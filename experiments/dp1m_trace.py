"""Trace odor-responsive DP1m antennal-lobe pathways to descending neurons.

Discovery is restricted to the stored seed-19 lateral-cider baseline and block
NPZ counts. No holdout conditions or steering polarity tuning are used.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path

ROOT = Path(__file__).resolve().parents[1]
REP = ROOT / "reports"
BASE = REP / "Drosophila_brain_model-main"
CONDITIONS = ("baseline-left", "baseline-right", "block-left", "block-right")

root_ids = pd.read_csv(BASE / "Completeness_783.csv", index_col=0).index.astype(str)
n = len(root_ids)
root_to_i = {rid: i for i, rid in enumerate(root_ids)}

def meta(filename, field):
    frame = pd.read_csv(REP / filename, dtype=str)
    key = "root_id" if "root_id" in frame.columns else frame.columns[0]
    return frame.set_index(key).reindex(root_ids)[field].fillna("").astype(str)

types = meta("codex783-types.csv.gz", "primary_type")
sides = meta("codex783-sides.csv.gz", "side")
type_frame = pd.read_csv(REP / "codex783-sides.csv.gz", dtype=str)
type_key = "root_id" if "root_id" in type_frame.columns else type_frame.columns[0]
super_col = next((c for c in type_frame.columns if c.lower().replace("_", "") == "superclass"), None)
if super_col is None:
    raise RuntimeError(f"No super_class annotation in codex783-types.csv.gz: {type_frame.columns.tolist()}")
super_class = type_frame.set_index(type_key).reindex(root_ids)[super_col].fillna("").astype(str)
conn = pd.read_parquet(BASE / "Connectivity_783.parquet", columns=[
    "Presynaptic_Index", "Postsynaptic_Index", "Excitatory x Connectivity"
])
pre = conn["Presynaptic_Index"].to_numpy(dtype=int)
post = conn["Postsynaptic_Index"].to_numpy(dtype=int)
weights = conn["Excitatory x Connectivity"].to_numpy(dtype=float)
W = csr_matrix((weights, (pre, post)), shape=(n, n))
W.eliminate_zeros()
G = W.copy()
G.data[:] = 1.0

counts = {}
for cond in CONDITIONS:
    side = cond.rsplit("-", 1)[1]
    mode = cond.split("-", 1)[0]
    path = REP / f"lateral-cider-{mode}-s19-{side}.npz"
    z = np.load(path)
    key = next((k for k in z.files if "count" in k.lower()), z.files[0])
    arr = np.asarray(z[key]).astype(float).ravel()
    if len(arr) != n:
        raise ValueError(f"{path} has {len(arr)} counts; expected {n}")
    counts[cond] = arr

def cell(i):
    return {"root_id": str(root_ids[i]), "type": str(types.iloc[i]), "side": str(sides.iloc[i])}

def strong_signals():
    """Type candidates have exactly one left and right neuron of a type."""
    eligible = []
    frame = pd.DataFrame({"type": types.to_numpy(), "side": sides.to_numpy(),
                          "super_class": super_class.to_numpy()}, index=root_ids)
    frame = frame[frame["super_class"].str.lower().eq("descending")]
    grouped = frame.groupby("type", dropna=False)
    for typ, group in grouped:
        if not typ or typ.lower() in {"nan", "unknown", "none"}:
            continue
        left = group.index[group["side"].str.lower().eq("left")].tolist()
        right = group.index[group["side"].str.lower().eq("right")].tolist()
        if len(left) != 1 or len(right) != 1:
            continue
        li, ri = root_to_i[left[0]], root_to_i[right[0]]
        bl = counts["baseline-left"]
        br = counts["baseline-right"]
        # Signed normalized margins compare each neuron across odor sides.
        lmargin = (bl[li] - bl[ri]) / max(bl[li] + bl[ri], 1.0)
        rmargin = (br[ri] - br[li]) / max(br[ri] + br[li], 1.0)
        reversal = lmargin > 0 and rmargin > 0
        eligible.append({"type": str(typ), "left_i": li, "right_i": ri,
                         "left_margin": float(lmargin), "right_margin": float(rmargin),
                         "strong_reversal": bool(reversal),
                         "left_neuron_baseline_left_odor_spikes": float(bl[li]),
                         "left_neuron_baseline_right_odor_spikes": float(br[li]),
                         "right_neuron_baseline_left_odor_spikes": float(bl[ri]),
                         "right_neuron_baseline_right_odor_spikes": float(br[ri]),
                         "left_spikes_all": {c: float(counts[c][li]) for c in CONDITIONS},
                         "right_spikes_all": {c: float(counts[c][ri]) for c in CONDITIONS}})
    return eligible

dp1m = np.flatnonzero(types.str.contains("DP1m_adPN", case=False, regex=False).to_numpy())
if len(dp1m) == 0:
    raise RuntimeError("No DP1m_adPN sources found")
candidates = strong_signals()
active_discovery = np.logical_or(counts["baseline-left"] > 0, counts["baseline-right"] > 0)
active_keep = np.flatnonzero(active_discovery)
active_pos = {int(v): k for k, v in enumerate(active_keep)}
active_graph = G[active_keep][:, active_keep]
dp_sources = [int(i) for i in dp1m if active_discovery[i]]
if dp_sources:
    path_dist, path_pred = shortest_path(active_graph, directed=True, unweighted=True,
        indices=[active_pos[i] for i in dp_sources], return_predecessors=True)
else:
    path_dist = path_pred = None

def best_path(source_side, target_i, active):
    source_candidates = dp_sources
    target_candidates = [int(target_i)] if active[target_i] else []
    if not source_candidates or not target_candidates:
        return None
    if target_i not in active_pos:
        return None
    choices = [(float(path_dist[k, active_pos[target_i]]), k) for k in range(len(source_candidates))
               if np.isfinite(path_dist[k, active_pos[target_i]])]
    if not choices:
        return None
    dist, k = min(choices, key=lambda x: (x[0],
                         str(sides.iloc[source_candidates[x[1]]]).lower() != source_side,
                         str(root_ids[source_candidates[x[1]]])))
    src, cur = source_candidates[k], active_pos[target_i]
    chain = [cur]
    while cur != active_pos[src]:
        cur = int(path_pred[k, cur])
        if cur < 0:
            return None
        chain.append(cur)
    chain = [int(active_keep[q]) for q in chain[::-1]]
    path_edges = []
    for a, b in zip(chain, chain[1:]):
        path_edges.append({"from_root_id": str(root_ids[a]), "to_root_id": str(root_ids[b]),
                           "signed_weight": float(W[a, b])})
    return {"distance_hops": int(dist), "nodes": [cell(i) for i in chain], "edges": path_edges,
            "source_root_id": str(root_ids[src]), "target_root_id": str(root_ids[target_i])}

ranked = []
for item in candidates:
    paths = {side: best_path(side, item[f"{side}_i"], active_discovery) for side in ("left", "right")}
    hops = [p["distance_hops"] for p in paths.values() if p is not None]
    item["pathways"] = paths
    item["both_paths_found"] = all(paths[s] is not None for s in ("left", "right"))
    item["max_hops"] = max(hops) if len(hops) == 2 else None
    item["min_signed_normalized_margin"] = min(item["left_margin"], item["right_margin"])
    item["qualified"] = bool(item["strong_reversal"] and item["both_paths_found"] and item["max_hops"] <= 3)
    ranked.append(item)

qualified = [x for x in ranked if x["qualified"]]
qualified.sort(key=lambda x: (x["max_hops"], -x["min_signed_normalized_margin"], x["type"]))
for x in ranked:
    x["rank"] = None
for rank, x in enumerate(qualified, 1):
    x["rank"] = rank

selected = qualified[0] if qualified else None
selection_status = "qualified_strong_reversal" if selected else "no_qualified_candidate"
if selected is None:
    fallback = [x for x in ranked if x["both_paths_found"]]
    fallback.sort(key=lambda x: (x["max_hops"] if x["max_hops"] is not None else 10**9,
                                 -x["min_signed_normalized_margin"], x["type"]))
    selected = fallback[0] if fallback else None
    if selected is not None:
        selection_status = "unqualified_fallback_control" if not selected["strong_reversal"] else "unqualified_fallback_path"

for item in ranked:
    for side, path in item["pathways"].items():
        item.setdefault("pathway_spikes", {})[side] = None if path is None else [
            {**node, "spikes": {c: float(counts[c][root_to_i[node["root_id"]]]) for c in CONDITIONS}}
            for node in path["nodes"]]

report = {
    "discovery_only": True,
    "selection_status": selection_status,
    "selected_type": selected["type"] if selected else None,
    "selected_ids": ([str(root_ids[selected["left_i"]]), str(root_ids[selected["right_i"]])] if selected else []),
    "count_inputs": {c: str(REP / f"lateral-cider-{c.split('-')[0]}-s19-{c.rsplit('-', 1)[1]}.npz") for c in CONDITIONS},
    "candidate_rankings": ranked,
    "pre_post_signs": ({"left_neuron_margin": selected["left_margin"],
                        "right_neuron_margin": selected["right_margin"],
                        "left_path_hops": selected["pathways"]["left"]["distance_hops"] if selected["pathways"]["left"] else None,
                        "right_path_hops": selected["pathways"]["right"]["distance_hops"] if selected["pathways"]["right"] else None} if selected else None),
    "baseline_pathways_and_spikes": ({"left": selected["pathway_spikes"]["left"],
                                      "right": selected["pathway_spikes"]["right"]} if selected else None),
}
(REP / "dp1m-trace.json").write_text(json.dumps(report, indent=2))
print(json.dumps({"selection_status": selection_status, "selected_type": report["selected_type"],
                  "selected_ids": report["selected_ids"], "candidate_count": len(ranked),
                  "qualified_count": len(qualified), "pre_post_signs": report["pre_post_signs"]}, indent=2))
