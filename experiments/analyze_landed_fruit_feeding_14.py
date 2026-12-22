"""Verify and summarize the 101 x 104 landed-fruit cross from raw tick logs."""
import csv
import hashlib
import itertools
import json
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
OUT = REPORTS / "landed-fruit-feeding-14"
PRIOR = REPORTS / "landed-fruit-feeding-13"
MODEL = mujoco.MjModel.from_binary_path(str(PRIOR / "model/landed_fly_apple.mjb"))


def start_gap(checkpoint):
    data = mujoco.MjData(MODEL)
    with np.load(checkpoint) as saved:
        mujoco.mj_setState(MODEL, data, saved["mj_state_integration"],
                           mujoco.mjtState.mjSTATE_INTEGRATION)
    mujoco.mj_forward(MODEL, data)
    fruit = MODEL.geom("giant_apple").id
    return min(10 * mujoco.mj_geomDistance(
        MODEL, data, MODEL.geom(f"walker/labrum_{side}_lower_collision").id,
        fruit, 1e6, None) for side in ("left", "right"))


def summarize(pose, brain, arm):
    reused = pose == brain == 104
    run = PRIOR if reused else OUT / f"p{pose}_b{brain}_{arm}"
    trial = run / f"pose{pose}/brain{brain}_env000" / arm
    checkpoint = (REPORTS / "landed-fruit-feeding-08/seed101" if pose == 101
                  else PRIOR / "pose104") / "settled_state.npz"
    settings = json.loads((trial / "settings.json").read_text())
    assert (pose, brain, 0, arm) == tuple(settings[key] for key in
        ("pose_seed", "brain_seed", "environment_rng_seed", "condition"))
    assert hashlib.sha256(checkpoint.read_bytes()).hexdigest() == settings["source_state_sha256"]
    assert settings["integrator_hash"] == json.loads((PRIOR / "integrator_manifest.json").read_text())["integrator_hash"]
    dt = settings["control_dt_s"]
    assert dt == 0.0002 and settings["duration_s"] == 2.2864
    with (trial / "mouth_diagnostics.csv").open() as stream:
        flags = [float(row["extension_command"]) > 0 and any(
            row[f"distal_{side}_compressive_contact"] == "True" for side in ("left", "right"))
            for row in csv.DictReader(stream)]
    assert len(flags) == 11432
    lengths = [sum(1 for _ in group) for active, group in itertools.groupby(flags) if active]
    total = sum(lengths) * dt
    longest = max(lengths, default=0) * dt
    summary = json.loads((trial / "summary.json").read_text())
    assert np.isclose(total, summary["distal_compressive_contact_union_s"])
    assert np.isclose(longest, summary["longest_contiguous_distal_compressive_during_extension_s"])
    return dict(pose=pose, brain=brain, arm=arm, reused=reused, initial_gap_mm=start_gap(checkpoint),
                cumulative_s=round(total, 4), longest_s=round(longest, 4), intervals=len(lengths),
                raw_path=trial.relative_to(ROOT).as_posix())


if __name__ == "__main__":
    rows = [summarize(p, b, a) for p, b, a in itertools.product(
        (101, 104), (101, 104), ("labrum_zero", "labrum_plus015"))]
    with (OUT / "comparison.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(row)
