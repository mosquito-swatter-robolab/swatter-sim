"""Replay recorded odor rates and add real DNp03 spike counts."""

import argparse
import json
import os
import tempfile
from pathlib import Path

import brian2 as b
import numpy as np
import pandas as pd

from flywire783 import Brain

DN_IDS = ("720575940627645514", "720575940628884496")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path, help="banana-connectome JSON report to update")
    report_path = parser.parse_args().report
    root = Path(__file__).resolve().parents[1]
    report = json.loads(report_path.read_text(encoding="utf-8"))
    frames = report["frames"]
    brain = Brain(str(root), int(report["metadata"]["seed"]))

    model_dir = root / "reports" / "Drosophila_brain_model-main"
    root_ids = pd.read_csv(model_dir / "Completeness_783.csv", index_col=0).index.astype(str)
    types = pd.read_csv(root / "reports" / "codex783-types.csv.gz", dtype=str)
    types = types.set_index("root_id")["primary_type"].reindex(root_ids).fillna("")
    sides = pd.read_csv(root / "reports" / "codex783-sides.csv.gz", dtype=str)
    sides = sides.set_index("root_id")["side"].reindex(root_ids).fillna("")

    dn_indices = []
    for cell_id, expected_side in zip(DN_IDS, ("left", "right")):
        matches = np.flatnonzero(root_ids == cell_id)
        assert matches.size == 1
        index = int(matches[0])
        assert types.iloc[index] == "DNp03" and sides.iloc[index] == expected_side
        dn_indices.append(index)

    watched = np.r_[brain.pn, dn_indices]
    previous = np.asarray(brain.monitor.count)[watched].copy()
    pn_bins, dn_bins = [], []

    def record_bin():
        nonlocal previous
        current = np.asarray(brain.monitor.count)[watched].copy()
        delta = current - previous
        frame_index = len(pn_bins)
        pn_bins.append(delta[:2].tolist())
        dn_bins.append(delta[2:].tolist())
        previous = current
        if frame_index + 1 < len(frames):
            next_frame = frames[frame_index + 1]
            brain.inp.rates[:brain.nL] = float(next_frame["hz_L"]) * b.Hz
            brain.inp.rates[brain.nL:] = float(next_frame["hz_R"]) * b.Hz

    operation = b.NetworkOperation(record_bin, dt=10 * b.ms, when="start")
    brain.net.add(operation)
    duration = float(report["metadata"]["duration_s"])
    brain.net.run(duration * b.second, namespace={})

    # The operation records bins at t=0,...,duration-10 ms; collect the last bin.
    current = np.asarray(brain.monitor.count)[watched].copy()
    final_delta = current - previous
    pn_bins.append(final_delta[:2].tolist())
    dn_bins.append(final_delta[2:].tolist())
    assert len(pn_bins) == len(frames)
    assert all(
        pn_bins[index] == [int(frames[index]["pn_L"]), int(frames[index]["pn_R"])]
        for index in range(1, len(frames))
    ), "PN replay mismatch; report unchanged"

    for frame, counts in zip(frames, dn_bins):
        frame["dn_L"], frame["dn_R"] = map(int, counts)
    report["metadata"]["dn_monitor"] = {
        "cell_ids": list(DN_IDS),
        "interpretation": (
            "DNp03 descending flight-turn cells, observational only; no loom input; "
            "zero activity is possible"
        ),
    }

    handle, temp_name = tempfile.mkstemp(dir=report_path.parent, prefix="dn-readout-")
    os.close(handle)
    try:
        Path(temp_name).write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        os.replace(temp_name, report_path)
    finally:
        if os.path.exists(temp_name):
            os.unlink(temp_name)

    print(
        f"PN matches={len(frames) - 1}/{len(frames) - 1}; "
        f"DNp03 L={sum(count[0] for count in dn_bins)} "
        f"R={sum(count[1] for count in dn_bins)} frames={len(frames)}"
    )


if __name__ == "__main__":
    main()
