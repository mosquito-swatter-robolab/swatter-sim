"""Attach measured spike activity to frozen selected anatomical paths only."""
import hashlib
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SCREEN = ROOT / "reports" / "dp1m30" / "screen"
REPLAY_DIR = SCREEN / "replay"
OUT = SCREEN / "selected-path-activity.json"
SEEDS = (311, 313)
CONDITIONS = ("left", "right", "blank")


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    selection_path = SCREEN / "frozen-selection.json"
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    anatomy_path = SCREEN / "anatomy.json"
    anatomy = json.loads(anatomy_path.read_text(encoding="utf-8"))
    metadata = pd.read_csv(ROOT / "reports" / "codex783-sides.csv.gz", dtype=str).set_index("root_id")
    result = {"status": selection["status"], "selected_types": selection["selected_types"],
              "note": "Measured replay activity is reported only for recorded cells. Missing intermediate-cell counts mean not recorded, not inactive; connectivity is not causal evidence.",
              "paths": []}
    for typ in selection["selected_types"]:
        for side in ("left", "right"):
            ids = set(map(str, selection["selected_ids"][typ][side]))
            cells = anatomy["eligible_types"]
            group = next(x for x in cells if x["type"] == typ)
            candidates = [c for c in group[f"{side}_cells"] if c["root_id"] in ids]
            if not candidates:
                result["paths"].append({"type": typ, "side": side, "status": "selected_cell_not_anatomically_reachable_within_3_hops"})
                continue
            cell = min(candidates, key=lambda c: (c["distance_hops"], c["root_id"]))
            path = cell["path"]
            nodes = []
            for n in path["nodes"]:
                rid = str(n["root_id"])
                record = {"root_id": rid, "type": n["type"], "side": n["side"],
                          "super_class": str(metadata.loc[rid, "super_class"]) if rid in metadata.index else None,
                          "activity_by_trial": {}}
                for seed in SEEDS:
                    for cond in CONDITIONS:
                        replay = json.loads((REPLAY_DIR / f"s{seed}-{cond}.json").read_text(encoding="utf-8"))
                        if n["type"] == "DP1m_adPN":
                            counts = replay["dp1m_adPN_per_cell_spikes"][n["side"]]
                            source = "dp1m_adPN_per_cell_spikes"
                        else:
                            counts = replay["per_cell_spikes"].get(rid)
                            source = "per_cell_spikes"
                        if counts is None:
                            status = "not_recorded"
                            summary = None
                        else:
                            counts = [int(x) for x in counts]
                            status = "inactive_zero_spikes" if sum(counts) == 0 else "active_spikes_observed"
                            summary = {"source": source, "bin_count": len(counts), "total_spikes": sum(counts),
                                       "nonzero_bins": sum(v != 0 for v in counts), "counts_per_10ms_bin": counts}
                        record["activity_by_trial"][f"s{seed}-{cond}"] = {"status": status, "summary": summary}
                nodes.append(record)
            result["paths"].append({"type": typ, "side": side, "selected_root_id": cell["root_id"],
                                    "distance_hops": cell["distance_hops"], "nodes": nodes,
                                    "edges": path["edges"]})
    result["inputs_sha256"] = {"frozen-selection.json": sha(selection_path), "anatomy.json": sha(anatomy_path),
                                **{f"replay/s{seed}-{cond}.json": sha(REPLAY_DIR / f"s{seed}-{cond}.json")
                                   for seed in SEEDS for cond in CONDITIONS}}
    OUT.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({"status": result["status"], "path_count": len(result["paths"]),
                      "path_statuses": [p.get("status", "represented") for p in result["paths"]],
                      "output": str(OUT)}, indent=2))


if __name__ == "__main__":
    main()
