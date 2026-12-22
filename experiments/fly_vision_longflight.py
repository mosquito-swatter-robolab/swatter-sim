"""One-off 15 s seed-227 visual flight wrapper; original 5 s runner is preserved."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments"
sys.path.insert(0, str(EXP))
import fly_vision_flight as base
import flybody_wing

OUT = ROOT / "reports" / "fly-vision" / "longflight-15s"
base.OUT = OUT
base.DURATION_S = 15.0
flybody_wing.EPISODE_S = 15.0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--side", required=True, choices=("left", "right"))
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    import flybody_wing as wing
    log_path = OUT / f"s227-{args.side}-vision.log"
    if not log_path.exists():
        log_path.write_text(
            f"run_config duration_s={base.DURATION_S:.3f} fly_episode_s={wing.EPISODE_S:.3f} "
            "dt_s=0.010 robot=off forced_dn_spikes=false\n", encoding="utf-8")
    # Call the unchanged trial implementation; it writes periodic running JSON checkpoints.
    doc = base._run_trial(227, args.side, "vision")
    path = OUT / f"s227-{args.side}-vision.json"
    with log_path.open("a", encoding="utf-8") as stream:
        stream.write(f"verified_wrapper_duration_s={base.DURATION_S:.3f} "
                     f"fly_episode_s={wing.EPISODE_S:.3f} recorded_frames={doc['result']['recorded_frames']}\n")
    print(json.dumps({"status": doc["status"], "frames": doc["result"]["recorded_frames"],
                      "json": str(path)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

