"""Run one preregistered head-angle arm on the experiment 08 pose."""
import argparse
import shutil
import sys

import landed_fruit_feeding_13 as runner


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--brain-seed", type=int, required=True, choices=(101, 104))
    brain = parser.parse_args().brain_seed
    runner.OUT = runner.ROOT / "reports" / "landed-fruit-feeding-15" / f"brain{brain}"
    pose = runner.OUT / "pose101"
    pose.mkdir(parents=True, exist_ok=True)
    source = runner.ROOT / "reports" / "landed-fruit-feeding-08" / "seed101"
    for name in ("settled_state.npz", "settled_state.json"):
        shutil.copyfile(source / name, pose / name)
    sys.argv[1:] = ["--pose-seed", "101", "--brain-seed", str(brain),
                    "--environment-seed", "0", "--condition", "head_pitch_plus015"]
    runner.main(extra_conditions=("head_pitch_plus015",))


if __name__ == "__main__":
    main()
