"""Isolated positive controls for the upstream published odor steering rule.

One flight per process; the neural connectome is intentionally bypassed and the
same normalized bilateral readout gain/limit is applied to both sensor models.
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "published-odor-flight"
DT = 0.01
DURATION = 6.0
SPEED = 0.10  # m/s, upstream flight speed in the odor-present approach
GAIN = 200.0
LIMIT = 2.5
ANTENNA_SEP = 0.0006
LAMBDA = 0.12  # upstream airborne plume length, LAMBDA_AIRE
TARGET = np.array([0.0, 0.0, 1.4])


def wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def sensors(xyz: np.ndarray, yaw: float) -> tuple[float, float]:
    lateral = np.array([-math.sin(yaw), math.cos(yaw), 0.0])
    half = ANTENNA_SEP / 2
    left = math.exp(-float(np.linalg.norm(xyz + lateral * half - TARGET)) / LAMBDA)
    right = math.exp(-float(np.linalg.norm(xyz - lateral * half - TARGET)) / LAMBDA)
    return left, right


def run(angle_deg: float, model: str) -> dict:
    import flybody_wing

    yaw0 = math.radians(-angle_deg)  # target bearing in body frame is +angle
    start = TARGET + np.array([-0.05, 0.0, 0.0])
    fly = flybody_wing.Fly(str(ROOT), start, yaw0)
    frames = []
    first = {"3cm_descent_gate": None, "2cm": None, "0.6cm": None}
    try:
        for index in range(int(DURATION / DT) + 1):
            t = index * DT
            xyz = np.asarray(fly.pos(), dtype=float).reshape(3)
            yaw = float(fly.yaw())
            d = float(np.linalg.norm(xyz[:2] - TARGET[:2]))
            if d <= 0.03 and first["3cm_descent_gate"] is None:
                first["3cm_descent_gate"] = t
            if d <= 0.02 and first["2cm"] is None:
                first["2cm"] = t
            if d <= 0.006 and first["0.6cm"] is None:
                first["0.6cm"] = t
            if model == "published_angular":
                bearing = wrap(math.atan2(TARGET[1] - xyz[1], TARGET[0] - xyz[0]) - yaw)
                raw = 0.6 * math.sin(bearing)
                l, r = 1 + raw, 1 - raw
                source_bearing = bearing
            else:
                l, r = sensors(xyz, yaw)
                den = l + r
                raw = (l - r) / den if den > 0 else 0.0
                source_bearing = wrap(math.atan2(TARGET[1] - xyz[1], TARGET[0] - xyz[0]) - yaw)
            command = float(np.clip(GAIN * raw, -LIMIT, LIMIT))
            frames.append({"t_s": t, "xyz_m": xyz.tolist(), "yaw_rad": yaw,
                           "target_distance_m": d, "bearing_rad": source_bearing,
                           "sensor_lr": [l, r], "normalized_contrast": raw,
                           "yaw_rate_command_rad_s": command})
            if index < int(DURATION / DT) and not fly.ended:
                fly.advance(SPEED, command, DT)
        status = "completed" if len(frames) == int(DURATION / DT) + 1 else "flight_terminated"
    finally:
        env = getattr(fly, "env", None)
        if callable(getattr(env, "close", None)):
            env.close()
    return {
        "schema_version": 1, "experiment_id": "published-odor-flight-positive-controls",
        "condition": {"initial_target_bearing_deg": angle_deg, "sensor_model": model},
        "status": status,
        "metadata": {"component_attribution_only": True,
            "direct_normalized_readout_replaces_neural_ALPN_KC_circuit": True,
            "speed_m_s": SPEED, "duration_limit_s": DURATION, "dt_s": DT,
            "command_gain": GAIN, "command_limit_rad_s": LIMIT,
            "antenna_separation_m": ANTENNA_SEP, "odor_decay_length_m": LAMBDA,
            "upstream_air_settings": {"lambda_air_m": 0.12, "odor_scale_hz": 120.0,
                                      "yaw_gain": 200.0, "yaw_limit_rad_s": 2.5},
            "published_angular_contrast": "0.6*sin(target_bearing); normalized bilateral contrast; same air plume scale",
            "physical_sensor": "exp(-distance/0.12m) sampled at two antenna tips separated by 0.0006m",
            "fly": "native experiments/flybody_wing.Fly imitation controller"},
        "result": {"first_approach_time_s": first,
                   "minimum_target_distance_m": min(f["target_distance_m"] for f in frames),
                   "final_target_distance_m": frames[-1]["target_distance_m"],
                   "final_yaw_rad": frames[-1]["yaw_rad"], "recorded_frames": len(frames)},
        "frames": frames,
    }


def render() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    docs = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(OUT.glob("*.json"))]
    docs = [d for d in docs if d.get("experiment_id") == "published-odor-flight-positive-controls"
            and d.get("metadata", {}).get("odor_decay_length_m") == 0.12]
    if len(docs) != 4 or any(d.get("status") != "completed" for d in docs):
        raise RuntimeError(f"expected four complete measured traces; found {len(docs)}")
    summary = {
        "experiment_id": "published-odor-flight-positive-controls",
        "component_attribution_only": True,
        "matched_air_plume_lambda_m": 0.12,
        "release_readout_by_bearing_deg": {},
        "outcomes": [],
        "interpretation_limit": "Direct normalized sensory contrast replaces the ALPN/KC neural circuit; no claim of full upstream reproduction.",
    }
    for doc in docs:
        angle = str(doc["condition"]["initial_target_bearing_deg"])
        mode = doc["condition"]["sensor_model"]
        f0 = doc["frames"][0]
        summary["release_readout_by_bearing_deg"].setdefault(angle, {})[mode] = {
            "sensor_lr": f0["sensor_lr"], "normalized_contrast": f0["normalized_contrast"],
            "yaw_rate_command_rad_s": f0["yaw_rate_command_rad_s"]}
        summary["outcomes"].append({"bearing_deg": float(angle), "sensor_model": mode,
                                    **doc["result"]})
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    OUT.mkdir(parents=True, exist_ok=True)
    raw = OUT / "comparison-frames.rgb"
    colors = {"published_angular": "#00d9ff", "physical_antenna": "#ffb000"}
    with raw.open("wb") as stream:
        for frame_i in range(151):
            fig, axes = plt.subplots(1, 2, figsize=(12, 6), dpi=100)
            for ax, angle in zip(axes, (60, -60)):
                ax.set_facecolor("#101923")
                ax.set_xlim(-0.07, 0.07); ax.set_ylim(-0.07, 0.07); ax.set_aspect("equal")
                ax.grid(color="#344452", alpha=.7); ax.tick_params(colors="white")
                ax.set_title(f"Initial target bearing {angle:+d}°", color="white")
                ax.scatter([0], [0], marker="*", s=220, color="#7dff6b", zorder=5, label="target")
                for d in docs:
                    if d["condition"]["initial_target_bearing_deg"] != angle: continue
                    trace = d["frames"][:frame_i * 4 + 1]
                    xy = np.asarray([f["xyz_m"][:2] for f in trace])
                    model = d["condition"]["sensor_model"]
                    ax.plot(xy[:, 0], xy[:, 1], color=colors[model], lw=2.5,
                            label="Published 0.6 sin(b)" if model == "published_angular" else "Two antenna samples")
                    if len(xy): ax.scatter([xy[-1, 0]], [xy[-1, 1]], color=colors[model], s=38)
                ax.set_xlabel("x (m)", color="white"); ax.set_ylabel("y (m)", color="white")
                ax.legend(facecolor="#182530", labelcolor="white", loc="upper right", fontsize=8)
            fig.suptitle(f"Native Flybody trajectories · t={frame_i * 0.04:.2f} s · fixed speed 0.10 m/s, gain 200, limit ±2.5 rad/s",
                         color="white", fontsize=12)
            fig.tight_layout()
            fig.canvas.draw()
            image = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
            stream.write(image.tobytes())
            plt.close(fig)
    final = OUT / "published-odor-flight-comparison.mp4"
    cmd = ["ffmpeg", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "1200x600",
           "-r", "25", "-i", str(raw), "-c:v", "h264_nvenc", "-preset", "p4",
           "-pix_fmt", "yuv420p", str(final)]
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode:
        cmd[cmd.index("h264_nvenc")] = "libx264"
        p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode:
        raise RuntimeError(p.stderr[-2000:])
    raw.unlink(missing_ok=True)
    print(f"video={final} bytes={final.stat().st_size} encoder={'h264_nvenc' if 'h264_nvenc' in cmd else 'libx264'}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--angle", type=float)
    ap.add_argument("--model", choices=("published_angular", "physical_antenna"))
    ap.add_argument("--render", action="store_true")
    args = ap.parse_args()
    if args.render:
        render(); return
    if args.angle not in (60.0, -60.0) or args.model is None:
        ap.error("provide --angle ±60 and --model, or --render")
    OUT.mkdir(parents=True, exist_ok=True)
    result = run(args.angle, args.model)
    path = OUT / f"bearing-{args.angle:+.0f}-{args.model}.json"
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    summary = result["result"]
    line = (f"{args.model} bearing={args.angle:+.0f} status={result['status']} "
            f"dmin={summary['minimum_target_distance_m']:.5f}m "
            f"dend={summary['final_target_distance_m']:.5f}m entry={summary['first_approach_time_s']}\n")
    with (OUT / f"bearing-{args.angle:+.0f}-{args.model}.log").open("w", encoding="utf-8") as stream:
        stream.write(line)
    print(line, end="")


if __name__ == "__main__":
    main()
