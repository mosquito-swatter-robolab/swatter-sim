"""Replay both recorded experiment 15 trajectories with the experiment 14 camera."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "reports/landed-fruit-feeding-14"))
import render_review as replay

for brain in (101, 104):
    base = ROOT / f"reports/landed-fruit-feeding-15/brain{brain}"
    folder = base / f"pose101/brain{brain}_env000/head_pitch_plus015"
    model = replay.mujoco.MjModel.from_xml_path(str(base / "model/landed_fly_apple.xml"))
    inventory = replay.build_inventory(model, replay.jr.read_json(base / "model_inventory.json"))
    spec = dict(pose=101, brain=brain, experiment=15, key=f"brain{brain}", cond="head_pitch_plus015",
                label=f"Pose 101 / brain {brain} / head pitch +0.15 rad")
    replay.render_arm(spec, model, inventory, folder, replay.jr.read_json(folder/"settings.json"),
                      *[replay.read_csv(folder/name) for name in ("trajectory.csv","mouth_diagnostics.csv","qpos_100hz.csv")])
