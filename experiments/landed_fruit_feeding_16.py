"""Run one small head-angle arm from the frozen pose 101 checkpoint."""
import argparse
import shutil
import sys
import landed_fruit_feeding_13 as runner

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("brain", type=int, choices=(101, 103, 104))
    parser.add_argument("condition", choices=("head_pitch_plus005","head_pitch_minus005","labrum_zero"))
    args = parser.parse_args()
    runner.OUT = runner.ROOT / "reports/landed-fruit-feeding-16" / f"brain{args.brain}" / args.condition
    pose = runner.OUT / "pose101"
    pose.mkdir(parents=True,exist_ok=True)
    for filename in ("settled_state.npz","settled_state.json"):
        shutil.copyfile(runner.ROOT/"reports/landed-fruit-feeding-08/seed101"/filename, pose/filename)
    sys.argv[1:] = ["--pose-seed","101","--brain-seed",str(args.brain),"--environment-seed","0","--condition",args.condition]
    runner.main(extra_conditions=("head_pitch_plus005","head_pitch_minus005"),
                head_delta=-0.05 if args.condition=="head_pitch_minus005" else 0.05)
