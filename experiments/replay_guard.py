"""Replay recorded fly frames through the guarded physical scene."""

import argparse
import json
from pathlib import Path

import numpy as np

import banana_connectome as connectome


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--report", type=Path)
    parser.add_argument("--out", type=Path, help="write refreshed qualification to a distinct report")
    args = parser.parse_args()
    report_path = args.report or args.root / "reports" / "banana-connectome.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    metadata = report["metadata"]
    original_frames = report["frames"]

    frames = [
        connectome.FlyFrame(
            float(item["t"]), np.asarray(item["fly_xyz_m"]),
            np.asarray(item["fly_qpos"]), float(item["yaw"]),
            int(item["pn_L"]), int(item["pn_R"]),
            float(item["hz_L"]), float(item["hz_R"]),
        )
        for item in original_frames
    ]
    track = connectome.FlyTrack(frames)
    seed = int(metadata["seed"])
    target = float(metadata["guard_target_rad"])
    off = connectome.run_condition(track, seed, False, target)
    inside = off.get("fly_banana_initial_gap_m") is not None and off["fly_banana_initial_gap_m"] <= connectome.QUALIFICATION_GAP_M
    eligible = bool(off["valid"] and not inside and off.get("fly_banana_first_entry_t") is not None and off.get("fly_banana_initial_gap_m", float("inf")) > connectome.QUALIFICATION_GAP_M)
    on = connectome.run_condition(track, seed, True, target) if eligible else None
    experiment_status, assessment, eligible = connectome._qualification_status(off, on)

    results = report["results"]
    unwrapped_yaw = np.unwrap([frame.yaw for frame in track.frames])
    results["neural"].update({
        "spikes_L": int(sum(frame.pn_l for frame in track.frames)),
        "spikes_R": int(sum(frame.pn_r for frame in track.frames)),
        "yaw_initial_rad": float(track.frames[0].yaw),
        "yaw_final_rad": float(track.frames[-1].yaw),
        "yaw_change_rad": float(connectome._wrap_angle(track.frames[-1].yaw - track.frames[0].yaw)),
        "yaw_change_principal_rad": float(connectome._wrap_angle(track.frames[-1].yaw - track.frames[0].yaw)),
        "unwrapped_yaw_change_rad": float(unwrapped_yaw[-1] - unwrapped_yaw[0]),
    })
    results["on"] = None if on is None else connectome._public_result(on)
    results["off"] = connectome._public_result(off)
    results["assessment"] = assessment
    results["blocking_outcome"] = assessment
    results["experiment_status"] = experiment_status
    results["denominator_eligible"] = eligible
    events = results["first_events"]
    event_pairs = {
        "sensor_on_t": None if on is None else on["sensor_event_t"], "sensor_off_t": off["sensor_event_t"],
        "robot_fly_contact_on_t": None if on is None else on["robot_fly_contact_t"],
        "robot_fly_contact_off_t": off["robot_fly_contact_t"],
        "fly_banana_contact_on_t": None if on is None else on["fly_banana_contact_t"],
        "fly_banana_contact_off_t": off["fly_banana_contact_t"],
        "robot_banana_violation_on_t": None if on is None else on["robot_banana_violation_t"],
        "robot_banana_violation_off_t": off["robot_banana_violation_t"],
    }
    events.update(event_pairs)

    # Merge replay fields into each original dict so optional readouts survive.
    replayed_frames = connectome._frames_payload(track, [None] * len(track.frames) if on is None else on["q_by_frame"], off["q_by_frame"])
    for original, replayed in zip(original_frames, replayed_frames):
        original.update(replayed)
    report["frames"] = original_frames
    metadata["replay_model"] = "MuJoCo model with fixed fruit fixture"
    metadata["controller"] = "published Flybody flight policy"
    metadata["fruit_fixture"] = "banana_stem anchored to world"

    output_path = args.out or report_path.with_name(report_path.stem + "-requalified" + report_path.suffix)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = output_path.with_suffix(output_path.suffix + ".tmp")
    temp_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp_path.replace(output_path)
    print(f"replayed OFF-first qualification={assessment}; wrote {output_path}")


if __name__ == "__main__":
    main()
