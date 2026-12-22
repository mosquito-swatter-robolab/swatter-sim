from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import brian2 as b

import banana_dn_trial as old


ROOT = Path(__file__).resolve().parents[1]
DT = 0.01
PROFILES = {
    "dm1": ("ORN_DM1",),
    "cider": ("ORN_DM1", "ORN_DM4", "ORN_DP1m", "ORN_DM2", "ORN_VA2", "ORN_VM2"),
}


def run(profile="dm1", mode="baseline", side="left", seed=19):
    orn_types = PROFILES[profile]
    ids, idx = old.read_root_indices(ROOT)
    np.random.seed(seed)
    brain = old.flywire783.Brain(str(ROOT), seed, orn_types=orn_types)
    fly = old.flybody_wing.Fly(str(ROOT), old.g.FRUIT + [.18, 0, 0], math.pi)
    decoder = old.AntennaSteering()
    source = old.g.FRUIT + [0, (-.10 if side == "left" else .10), 0]

    # Remove every inhibitory incoming edge to the recorded DNa15 pair.
    if mode == "block":
        syn = brain.net["default_synapses"]
        targets = np.asarray(syn.j[:], dtype=int)
        weights = np.asarray(syn.w[:] / b.mV)
        edges = np.flatnonzero(np.isin(targets, idx[:2]) & (weights < 0))
        if edges.size:
            syn.w[edges] = 0 * b.mV

    all_types = list(dict.fromkeys((*orn_types, *brain.type_indices.keys())))
    sides = brain.sides
    def type_side(name, which):
        inds = brain.type_indices.get(name, np.empty(0, dtype=int))
        return inds[sides[inds] == which]

    n_cells = {name: [int(type_side(name, "left").size), int(type_side(name, "right").size)] for name in all_types}
    activity = {name: [0, 0] for name in all_types}
    orn_l = np.concatenate([type_side(name, "left") for name in orn_types])
    orn_r = np.concatenate([type_side(name, "right") for name in orn_types])
    pn_l = type_side("DM1_lPN", "left")
    pn_r = type_side("DM1_lPN", "right")
    watched = {name: brain.type_indices.get(name, np.empty(0, dtype=int)) for name in activity}
    watched["DNa15"] = idx[:2]
    n_cells["DNa15"] = [1, 1]

    def counts_now():
        return np.asarray(brain.monitor.count, dtype=np.int64).copy()

    def frame(t, cmd, counts, pn, rates, orn):
        return {"t": float(t), "xyz": fly.pos().tolist(), "yaw": float(fly.yaw()), "cmd": float(cmd),
                "counts": [int(v) for v in counts], "rates": [float(v) for v in rates],
                "qpos": np.asarray(fly.data.qpos).tolist(), "orn": [int(v) for v in orn],
                "pn": [int(v) for v in pn], "activity": {name: val[:] for name, val in activity.items()}}

    frames = [frame(0., 0., [0]*4, [0]*2, [0.]*2, [0]*2)]
    for step in range(200):
        rates = old.c._firing_rates(fly.pos(), fly.yaw(), source, "upwind")
        before = counts_now()
        pn = brain.step(*rates, ms=10)
        after = counts_now()
        delta = after - before
        counts = delta[idx].tolist()
        orn = [int(delta[orn_l].sum()), int(delta[orn_r].sum())]
        for name, inds in watched.items():
            if not inds.size:
                continue
            activity[name] = [int(delta[inds[sides[inds] == which]].sum()) for which in ("left", "right")]
        cmd = decoder.step([counts[0]], [counts[1]], 1.0, DT)
        fly.advance(.14, cmd, DT)
        frames.append(frame((step+1)*DT, cmd, counts, pn, rates, orn))
        if fly.ended:
            break

    stem = ROOT / "reports" / f"lateral-{profile}-{mode}-s{seed}-{side}"
    stem.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(str(stem) + ".npz", counts=np.asarray(brain.monitor.count, dtype=np.int64))
    payload = {"profile": profile, "orn_types": list(orn_types), "mode": mode, "side": side, "seed": seed,
               "ended": bool(fly.ended), "root_ids": ids, "n_cells": n_cells, "frames": frames}
    stem.with_suffix(".json").write_text(json.dumps(payload), encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("profile", choices=tuple(PROFILES))
    parser.add_argument("mode", choices=("baseline", "block"))
    parser.add_argument("side", choices=("left", "right"))
    parser.add_argument("--seed", type=int, default=19)
    args = parser.parse_args(argv)
    run(args.profile, args.mode, args.side, args.seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
