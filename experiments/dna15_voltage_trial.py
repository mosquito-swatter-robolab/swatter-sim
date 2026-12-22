from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

import brian2 as b

import banana_dn_trial as old


ROOT = Path(__file__).resolve().parents[1]
SEED = 7
DT = 0.01
def run(side, mode):
    condition = 'odor-' + side
    block = mode == 'block'
    ids, idx = old.read_root_indices(ROOT)
    brain = old.flywire783.Brain(str(ROOT), 7)
    fly = old.flybody_wing.Fly(str(ROOT), old.g.FRUIT + [.18, 0, 0], math.pi)
    from dna15_recorder import Recorder
    meter = Recorder(brain, idx[:2], block)
    decoder = old.AntennaSteering()
    odor_left = condition == "odor-left"
    odor_right = condition == "odor-right"
    force_left = condition == "force-left"
    force_right = condition == "force-right"
    source = old.g.FRUIT + [0, (-.10 if odor_left else .10), 0]
    steps = 200 if (odor_left or odor_right) else 100

    def frame(t, cmd, counts, pn, rates, pulse, orn):
        return {
            "t": t,
            "xyz": fly.pos().tolist(),
            "yaw": float(fly.yaw()),
            "cmd": float(cmd),
            "counts": list(counts),
            "pn": [int(v) for v in pn],
            "rates": [float(v) for v in rates],
            "pulse": pulse,
            "qpos": np.asarray(fly.data.qpos).tolist(),
            "orn": orn,
        }

    frames = [frame(0., 0., [0]*4, [0]*2, [0.]*2, False, [0]*2)]
    for step in range(steps):
        if odor_left or odor_right:
            rates = old.c._firing_rates(fly.pos(), fly.yaw(), source, "upwind")
        else:
            rates = (0, 0)
        pulse = (force_left or force_right) and 20 <= step <= 68 and step % 2 == 0
        if pulse:
            brain.monitor.source.v[idx[0 if force_left else 1]] = 0 * b.mV
        before = np.asarray(brain.monitor.count).copy()
        pn = brain.step(*rates, ms=10)
        delta = np.asarray(brain.monitor.count) - before
        counts = delta[idx].tolist()
        orn = [int(delta[brain.orn_l].sum()), int(delta[brain.orn_r].sum())]
        cmd = decoder.step([counts[0]], [counts[1]], 1.0, DT)
        fly.advance(.14, cmd, DT)
        frames.append(frame((step+1)*DT, cmd, counts, pn, rates, pulse, orn))
        if fly.ended:
            break

    stem = str(ROOT / 'reports' / f'dna15-{mode}-{side}')
    meter.save(stem + '.npz')
    Path(stem + ".json").write_text(json.dumps(dict(mode=mode, condition=condition, seed=SEED, ended=bool(fly.ended), root_ids=ids, frames=frames)),encoding="utf-8")

def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('side', choices=('left', 'right'))
    parser.add_argument('mode', choices=('baseline', 'block'))
    args = parser.parse_args(argv)
    run(args.side, args.mode)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

