"""Run the upstream fast FlyBody demo and save isolated telemetry/artifacts.

Use the project's ``.flybody-policy-env`` Python. The upstream simulation,
policies, and neural/behavior code are run unchanged; this launcher only adds
passive pose telemetry around ``Cuerpo.paso``.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime
import math
from pathlib import Path
import os
import runpy
import shutil
import sys


PROJECT = Path(__file__).resolve().parents[1]
UPSTREAM = PROJECT / "reports" / "upstream-odor-navigation"
SRC = UPSTREAM / "src"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()

    stamp = datetime.now().astimezone().strftime("%Y%m%d-%H%M%S-%f")
    run_dir = PROJECT / "reports" / "public-flybody-runs" / stamp
    final_dir = run_dir / "videos" / "final"
    final_dir.mkdir(parents=True, exist_ok=False)

    # The upstream brain and region modules resolve these data paths from cwd.
    # Hardlink the existing artifacts into the isolated run directory so the
    # simulation sees its expected layout without duplicating large inputs.
    run_data = run_dir / "data"
    run_data.mkdir()
    source_data = UPSTREAM / "data"
    for name in ("brain.npz", "neurons.parquet", "neuron_neuropil_out.parquet"):
        source = source_data / name
        destination = run_data / name
        try:
            destination.hardlink_to(source)
        except OSError:
            shutil.copyfile(source, destination)

    # Preserve the compatibility shim used by the original reproduction.
    # imageio is supplied by the project's existing .venv; TF/FlyBody remain
    # in .flybody-policy-env. Policy files are loaded from the upstream tree.
    sys.path.append(str(PROJECT / ".venv" / "Lib" / "site-packages"))
    sys.path.insert(0, str(SRC))
    import tensorflow.python.framework.type_spec as legacy_type_spec

    sys.modules.setdefault("tensorflow.python.framework.type_spec_registry", legacy_type_spec)

    import numpy as np
    from mundo_abierto_env import CTRL_DT, Cuerpo

    foods = np.array([[5.0, 1.5], [24.0, -5.0]])
    rows: list[tuple[float, ...]] = []
    original_step = Cuerpo.paso

    def traced_step(self, ctrl):
        result = original_step(self, ctrl)
        pos, quat = self.pose()
        yaw = float(self.heading())
        distances = np.linalg.norm(foods - pos[:2], axis=1)
        rows.append((len(rows) * CTRL_DT, *pos.tolist(), yaw, math.degrees(yaw), *distances.tolist()))
        return result

    Cuerpo.paso = traced_step
    video = final_dir / "vida_de_mosca.mp4"
    script = SRC / "vida_de_mosca.py"
    old_cwd = Path.cwd()
    try:
        os.chdir(run_dir)
        sys.argv = [str(script), "--rapido", "--out", str(video)]
        runpy.run_path(str(script), run_name="__main__")
    finally:
        os.chdir(old_cwd)
        Cuerpo.paso = original_step

    telemetry = run_dir / "trajectory.csv"
    with telemetry.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "sim_time_s", "x_cm", "y_cm", "z_cm", "heading_rad", "heading_deg",
            "distance_food1_cm", "distance_food2_cm",
        ])
        writer.writerows(rows)
    print(f"Run directory: {run_dir}", flush=True)
    print(f"Trajectory: {telemetry} ({len(rows)} control-step samples)", flush=True)


if __name__ == "__main__":
    main()
