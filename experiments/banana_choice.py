from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import banana_connectome as c
import banana_guard as g
import flybody_wing
import flywire783
from banana_choice_gap import signed_surface_gap

DT = 0.010
GAP_DT = 0.002
THRESHOLD_M = 0.020
SEED = 7
DURATION = 2.0


def _wrap_angle(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


def _interpolate(a, b, f):
    return (1.0 - f) * a + f * b


def run(condition: str, root: Path = ROOT, seed: int = SEED, steering: str = "legacy") -> dict:
    root = Path(root).resolve()
    fruit = g.FRUIT.copy()
    start = fruit + np.array([0.18, 0.0, 0.0])
    brain = flywire783.Brain(str(root), seed)
    decoder = None
    if steering in ("antenna", "orn"):
        from antenna_steering import AntennaSteering
        decoder = AntennaSteering()
    fly = flybody_wing.Fly(str(root), start, math.pi)
    base_pts = np.round(np.asarray(g._banana_pts(), dtype=float), 6)
    side_pts = {
        "left": base_pts + np.array([0.0, -0.10, 0.0]),
        "right": base_pts + np.array([0.0, 0.10, 0.0]),
    }
    sources = {"left": fruit + [0.0, -0.10, 0.0], "right": fruit + [0.0, 0.10, 0.0]}
    source = sources.get(condition)
    filtered_left = filtered_right = 0.0
    alpha = 1.0 - math.exp(-DT / c.PN_TAU_S)
    xyz = np.asarray(fly.pos(), dtype=float).reshape(3)
    yaw = float(fly.yaw())
    frames = []
    minimum = {side: signed_surface_gap(xyz, pts) for side, pts in side_pts.items()}
    entry = {side: (0.0 if minimum[side] <= THRESHOLD_M else None) for side in side_pts}

    def record(t, pos, angle, pn_l, pn_r, in_l, in_r, yaw_rate=0.0, gate=0.0, orn_rates=(0.0, 0.0)):
        frame = {"t": float(t), "xyz": [float(v) for v in pos], "yaw": float(angle),
                       "pn_l": int(pn_l), "pn_r": int(pn_r),
                       "input_l_hz": float(in_l), "input_r_hz": float(in_r),
                       "yaw_rate": float(yaw_rate), "gate": float(gate),
                       "orn_l_hz": float(orn_rates[0]), "orn_r_hz": float(orn_rates[1])}
        if steering == "orn":
            frame["fly_qpos"] = [float(v) for v in fly.data.qpos]
        frames.append(frame)

    initial_rates = (0.0, 0.0) if source is None else c._firing_rates(xyz, yaw, source, "upwind")
    record(0.0, xyz, yaw, 0, 0, *initial_rates)
    entry_time = 0.0 if any(v is not None for v in entry.values()) else None
    choice = "tie" if all(v is not None for v in entry.values()) else next((s for s, v in entry.items() if v is not None), None)
    for step in range(1, int(round(DURATION / DT)) + 1):
        rates = (0.0, 0.0) if source is None else c._firing_rates(xyz, yaw, source, "upwind")
        raw_l, raw_r = brain.step(*rates, ms=10, read_orn=(steering == "orn"))
        pn_l, pn_r = c._spike_count(raw_l), c._spike_count(raw_r)
        filtered_left += alpha * (pn_l / DT - filtered_left)
        filtered_right += alpha * (pn_r / DT - filtered_right)
        gate = float(np.clip((filtered_left + filtered_right - 15.0) / 100.0, 0.0, 1.0))
        if decoder is None:
            yaw_rate = gate * 1.2 * math.tanh(_wrap_angle(math.pi - yaw))
            yaw_rate += float(np.clip((filtered_left - filtered_right) * 0.02, -0.12, 0.12))
        elif steering == "antenna":
            yaw_rate = decoder.step([rates[0]], [rates[1]], gate, DT)
        else:
            yaw_rate = decoder.step([brain.orn_rates[0]], [brain.orn_rates[1]], gate, DT)
        fly.advance(c.SPEED_M_S * gate, float(yaw_rate), DT)
        t = step * DT
        if fly.ended:
            break
        new_xyz = np.asarray(fly.pos(), dtype=float).reshape(3)
        new_yaw = float(fly.yaw())
        prior_t, prior_xyz = frames[-1]["t"], xyz.copy()
        for sub in range(1, int(round(DT / GAP_DT)) + 1):
            f = sub / int(round(DT / GAP_DT))
            p = _interpolate(prior_xyz, new_xyz, f)
            ts = prior_t + f * DT
            for side, pts in side_pts.items():
                gap = signed_surface_gap(p, pts)
                minimum[side] = min(minimum[side], gap)
                if entry[side] is None and gap <= THRESHOLD_M:
                    entry[side] = ts
        if entry_time is None and any(v is not None for v in entry.values()):
            entry_time = min(v for v in entry.values() if v is not None)
            if all(v is not None and abs(v - entry_time) <= 1e-12 for v in entry.values()):
                choice = "tie"
            else:
                choice = next(side for side, v in entry.items() if v is not None and abs(v - entry_time) <= 1e-12)
        xyz, yaw = new_xyz, new_yaw
        record(t, xyz, yaw, pn_l, pn_r, *rates, yaw_rate, gate, brain.orn_rates)
        if step % 50 == 0:
            print(f"{condition}: progress {t:.2f}/{DURATION:.2f}s", flush=True)
        if entry_time is not None:
            break
    return {"metadata": {"seed": seed, "condition": condition, "steering": steering, "source_xyz_m": None if source is None else source.tolist(),
                         "start_xyz_m": start.tolist(), "duration_s": float(frames[-1]["t"]), "dt_s": DT,
                         "gap_dt_s": GAP_DT, "wind": "fixed +X", "banana_radius_m": 0.0085,
                         "fly_radius_m": 0.0015, "threshold_m": THRESHOLD_M, "fly_ended": bool(fly.ended)},
            "frames": frames,
            "result": {"choice": choice or "no_entry", "entry_time": entry_time,
                       "minimum_gap_m": minimum}}


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("condition", choices=("left", "right", "blank"))
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "reports")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--steering", choices=("legacy", "antenna", "orn"), default="legacy")
    args = parser.parse_args(argv)
    payload = run(args.condition, args.root, args.seed, args.steering)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_name = (f"banana-choice-{args.steering}-s{args.seed}-{args.condition}.json"
                if args.steering in ("antenna", "orn") else f"banana-choice-{args.condition}.json")
    out = args.out_dir / out_name
    tmp = out.with_suffix(out.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(tmp, out)
    print(json.dumps({"condition": args.condition, **payload["result"], "frames": len(payload["frames"]), "file": str(out)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
