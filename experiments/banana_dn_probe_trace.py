from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path, breadth_first_order

root = Path(__file__).resolve().parents[1]
rep = root / "reports"
base = rep / "Drosophila_brain_model-main"
root_ids = pd.read_csv(base / "Completeness_783.csv", index_col=0).index.astype(str)
n = len(root_ids)
root_to_i = {r: i for i, r in enumerate(root_ids)}

def meta(name, field):
    df = pd.read_csv(rep / name, dtype=str)
    return df.set_index("root_id" if "root_id" in df.columns else df.columns[0]).reindex(root_ids)[field].fillna("")

types = meta("codex783-types.csv.gz", "primary_type")
sides = meta("codex783-sides.csv.gz", "side")
cdf = pd.read_parquet(base / "Connectivity_783.parquet", columns=["Presynaptic_Index", "Postsynaptic_Index", "Excitatory x Connectivity"])
pre = cdf["Presynaptic_Index"].to_numpy(dtype=int)
post = cdf["Postsynaptic_Index"].to_numpy(dtype=int)
weights = cdf["Excitatory x Connectivity"].to_numpy(dtype=float)
W = csr_matrix((weights, (pre, post)), shape=(n, n))
W.eliminate_zeros()
Wt = W.T.tocsr()
G = W.copy()
G.data[:] = 1.0

def spikes_for(cond):
    z = np.load(rep / f"banana-dn-probe-{cond}.npz")
    key = next((k for k in z.files if "count" in k.lower()), z.files[0])
    a = np.asarray(z[key])
    if a.ndim > 1:
        a = a[:, -1] if a.shape[0] == n else a[-1, :]
    return a.astype(float).ravel()

conditions = ["odor-left", "odor-right"]
counts = {c: spikes_for(c) for c in conditions}
is_dm1 = types.str.contains("DM1", case=False, na=False).to_numpy()
orn = is_dm1 & types.eq("ORN_DM1").to_numpy()
lpn = is_dm1 & types.eq("DM1_lPN").to_numpy()
pn_idx = np.flatnonzero(lpn)

def side_totals(mask, sp):
    return {s: float(sp[(sides == s).to_numpy() & mask].sum()) for s in ("left", "right")}

def node(i):
    return {"root_id": str(root_ids[i]), "type": str(types.iloc[i]), "side": str(sides.iloc[i]), "spikes": {c: float(counts[c][i]) for c in conditions}}

def dn_stats(sp):
    out = {}
    for side, rid in {"left": "720575940631759663", "right": "720575940609488942"}.items():
        i = root_to_i.get(rid)
        if i is None:
            out[side] = {"root_id": rid, "error": "not found"}
            continue
        row = Wt.getrow(i)
        active = [(int(j), float(wt)) for j, wt in zip(row.indices, row.data) if sp[j] > 0]
        active.sort(key=lambda x: (-sp[x[0]], -abs(x[1]), str(root_ids[x[0]])))
        out[side] = {"root_id": rid, "brian_index": int(i), "presynaptic_partners_total": int(row.nnz), "partners_with_spikes": len(active), "partner_spike_total": float(sum(sp[j] for j, _ in active)), "active_direct_inputs": {"excitatory": sum(1 for _, wt in active if wt > 0), "inhibitory": sum(1 for _, wt in active if wt < 0)}, "top_active_partners": [{"type": str(types.iloc[j]), "root_id": str(root_ids[j]), "spikes": float(sp[j]), "weight": wt} for j, wt in active[:5]]}
    return out

down_union = set(int(j) for i in pn_idx for j in W.getrow(i).indices)

def reach(sp):
    act = sp > 0
    src = [int(i) for i in pn_idx if act[i]]
    tgt = [int(j) for j in down_union if act[j]]
    if not src or not tgt:
        return {"active_sources": src, "active_direct_partners": tgt, "reachable": [], "all_reachable": False}
    keep = np.flatnonzero(act)
    pos = {int(v): k for k, v in enumerate(keep)}
    sub = G[keep][:, keep]
    reached = set()
    for s in src:
        order = set(int(v) for v in breadth_first_order(sub, pos[s], directed=True, return_predecessors=False))
        reached.update(t for t in tgt if pos[t] in order)
    return {"active_sources": src, "active_direct_partners": tgt, "reachable": sorted(reached), "all_reachable": len(reached) == len(tgt)}

runs = {c: {"DM1 ORN": side_totals(orn, counts[c]), "DM1_lPN": side_totals(lpn, counts[c]), "DNa15": dn_stats(counts[c]), "DM1_lPN_downstream": {"union_size": len(down_union), "active": sum(1 for j in down_union if counts[c][j] > 0)}, "reachability_to_active_direct_PN_targets": reach(counts[c])} for c in conditions}

D, P = shortest_path(G, directed=True, unweighted=True, indices=pn_idx, return_predecessors=True)

def trace(k, t):
    src, cur, out = int(pn_idx[k]), int(t), []
    while cur >= 0 and cur != src:
        out.append(cur)
        cur = int(P[k, cur])
    return [src] + out[::-1] if cur == src else []

paths = {}
for side, rid in {"left": "720575940631759663", "right": "720575940609488942"}.items():
    t = root_to_i.get(rid)
    cands = [(float(D[k, t]), k) for k in range(len(pn_idx)) if t is not None and np.isfinite(D[k, t])]
    if not cands:
        paths[side] = {"target_root_id": rid, "path": [], "distance": None, "note": "no anatomical path found"}
        continue
    dist, k = min(cands, key=lambda x: (x[0], x[1]))
    paths[side] = {"target_root_id": rid, "source_root_id": str(root_ids[pn_idx[k]]), "distance": int(dist), "path": [node(i) for i in trace(k, t)], "note": "one shortest anatomical path; other equal or longer paths may exist; activity alone is not proof of causal influence"}

(rep / "banana-dn-probe-trace.json").write_text(json.dumps({"counts_files": {c: str(rep / f"banana-dn-probe-{c}.npz") for c in conditions}, "DM1_lPN_indices": [int(i) for i in pn_idx], "runs": runs, "paths": paths}, indent=2))

