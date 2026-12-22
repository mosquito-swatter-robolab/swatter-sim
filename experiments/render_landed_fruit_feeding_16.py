"""Replay one completed experiment 16 arm."""
import argparse
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"reports/landed-fruit-feeding-14"))
import render_review as replay

parser=argparse.ArgumentParser()
parser.add_argument("brain",type=int)
parser.add_argument("arm")
args=parser.parse_args()
base=ROOT/f"reports/landed-fruit-feeding-16/brain{args.brain}"/args.arm
folder=base/f"pose101/brain{args.brain}_env000"/args.arm
model=replay.mujoco.MjModel.from_xml_path(str(base/"model/landed_fly_apple.xml"))
inventory=replay.build_inventory(model,replay.jr.read_json(base/"model_inventory.json"))
settings=replay.jr.read_json(folder/"settings.json")
delta=settings["intervention"]["requested_delta_rad"]
spec=dict(pose=101,brain=args.brain,experiment=16,key=args.arm,cond=args.arm,
          label=f"Pose 101 / brain {args.brain} / head pitch {delta:+.2f} rad")
replay.render_arm(spec,model,inventory,folder,settings,*[
    replay.read_csv(folder/name) for name in ("trajectory.csv","mouth_diagnostics.csv","qpos_100hz.csv")])
