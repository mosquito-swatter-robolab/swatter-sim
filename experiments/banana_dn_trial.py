import argparse
import json
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd

import banana_connectome as c
import banana_guard as g
import flybody_wing
import flywire783
from antenna_steering import AntennaSteering
from banana_choice_gap import signed_surface_gap


def dn_pair(left, right, mode):
    left = float(left)
    right = float(right)
    if mode == "swap":
        return right, left
    if mode == "equal":
        mean = 0.5 * (left + right)
        return mean, mean
    return left, right


def fly_ended(fly):
    flag = getattr(fly, "ended", False)
    return bool(flag() if callable(flag) else flag)


def read_root_indices(root):
    labels = pd.read_csv(
        root / "reports" / "Drosophila_brain_model-main" / "Completeness_783.csv",
        index_col=0,
    ).index.astype(str)
    root_ids = [
        "720575940631759663",
        "720575940609488942",
        "720575940625878160",
        "720575940630758418",
    ]
    found = labels.get_indexer(root_ids)
    assert np.all(found >= 0)
    return root_ids, np.asarray(found, dtype=int)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("scent", choices=["left", "right"])
    parser.add_argument("mode", choices=["normal", "swap", "equal"])
    args = parser.parse_args()

    seed = 7
    np.random.seed(seed)

    root = Path(__file__).resolve().parents[1]
    brain = flywire783.Brain(str(root), 7)
    fly = flybody_wing.Fly(str(root), g.FRUIT + np.array([.18, 0, 0]), math.pi)
    root_ids, indices = read_root_indices(root)

    scent_offset = -0.1 if args.scent == "left" else 0.1
    source = g.FRUIT + np.array([0.0, scent_offset, 0.0])

    banana = np.round(np.asarray(g._banana_pts(), dtype=float), 6)
    surfaces = {
        "left": banana + np.array([0.0, -0.1, 0.0]),
        "right": banana + np.array([0.0, 0.1, 0.0]),
    }

    steering = AntennaSteering()

    side_min = {"left": float("inf"), "right": float("inf")}
    side_entry = {"left": None, "right": None}

    start = np.asarray(fly.pos(), dtype=float)
    for side, points in surfaces.items():
        gap = float(signed_surface_gap(start, points))
        side_min[side] = min(side_min[side], gap)
        if gap <= 0.02:
            side_entry[side] = 0.0

    def frame(t, cmd, counts, used, pn, rates):
        return {
            "t": round(float(t), 6),
            "xyz": [float(v) for v in np.asarray(fly.pos(), dtype=float).reshape(-1)],
            "yaw": float(fly.yaw()),
            "cmd": float(cmd),
            "counts": [int(v) for v in counts],
            "used": [float(v) for v in used],
            "pn": [int(v) for v in pn],
            "rates": [float(v) for v in rates],
            "fly_qpos": [
                float(v) for v in np.asarray(fly.data.qpos, dtype=float).reshape(-1)
            ],
        }

    frames = [frame(0.0, 0.0, [0, 0, 0, 0], [0.0, 0.0], [0, 0], [0.0, 0.0])]
    previous = start
    ended = False

    for step in range(200):
        t = step * 0.01
        rates = np.asarray(
            c._firing_rates(np.asarray(fly.pos()), fly.yaw(), source, "upwind"),
            dtype=float,
        ).reshape(-1)
        before = np.asarray(brain.monitor.count)[indices].copy()
        pn = brain.step(*rates, ms=10)
        after = np.asarray(brain.monitor.count)[indices].copy()
        delta = after - before
        used_left, used_right = dn_pair(delta[0], delta[1], args.mode)
        cmd = float(
            np.asarray(
                steering.step([used_left], [used_right], 1., .01)
            ).reshape(-1)[0]
        )
        fly.advance(.14, cmd, .01)

        current = np.asarray(fly.pos(), dtype=float)
        for side, points in surfaces.items():
            for k in range(1, 6):
                fraction = k / 5.0
                point = previous + (current - previous) * fraction
                gap = float(signed_surface_gap(point, points))
                if gap < side_min[side]:
                    side_min[side] = gap
                if side_entry[side] is None and gap <= 0.02:
                    side_entry[side] = round(t + 0.01 * fraction, 6)

        counts = [int(delta[0]), int(delta[1]), int(delta[2]), int(delta[3])]
        frames.append(
            frame(
                t + 0.01,
                cmd,
                counts,
                [used_left, used_right],
                pn,
                [float(rates[0]), float(rates[1])],
            )
        )
        previous = current
        if fly_ended(fly):
            ended = True
            break

    entries = [value for value in side_entry.values() if value is not None]
    payload = {
        "seed": seed,
        "scent": args.scent,
        "mode": args.mode,
        "root_ids": root_ids,
        "frames": frames,
        "minimum_gap_m": float(min(side_min.values())),
        "entry_s": float(min(entries)) if entries else None,
        "ended": ended,
    }

    out_dir = root / "reports"
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / f"banana-dn-{args.scent}-{args.mode}.json"
    temporary = target.with_name(target.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(temporary, target)


if __name__ == "__main__":
    main()
