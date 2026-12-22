import json
import math
import pathlib

import numpy as np

import banana_guard as g

ORN_TAU = 0.03
PN_TAU = 0.02
ANTENNA_DX = 0.001
ODOR_LENGTH = 0.30
YAW_GAIN = 6500.0
YAW_MAX = 4.0
MOVE_SPEED = float(getattr(g, "SPEED", 0.14))
START_YAW = math.pi + 0.45


def _vec3(value, z=0.0):
    a = np.asarray(value, dtype=float).reshape(-1)
    out = np.zeros(3, dtype=float)
    out[: min(3, a.size)] = a[:3]
    if a.size < 3:
        out[2] = z
    return out


def _fruit_at(off):
    return np.asarray(g.FRUIT, dtype=float).copy()


class Brain:
    def __init__(self, ablate=False):
        self.orn = np.zeros(2, dtype=float)
        self.pn = np.zeros(2, dtype=float)
        self.ablate = bool(ablate)
        self.last_rate = 0.0

    def step(self, conc, dt):
        dt = float(dt)
        if dt <= 0.0:
            return 0.0
        c = np.maximum(np.asarray(conc, dtype=float).reshape(2), 0.0)
        a_orn = 1.0 - math.exp(-dt / ORN_TAU)
        self.orn += a_orn * (c - self.orn)
        target = np.array(
            [
                1.4 * self.orn[0] + 1.0 * self.orn[1],
                1.0 * self.orn[0] + 1.4 * self.orn[1],
            ],
            dtype=float,
        )
        a_pn = 1.0 - math.exp(-dt / PN_TAU)
        self.pn += a_pn * (target - self.pn)
        if self.ablate:
            rate = 0.0
        else:
            rate = YAW_GAIN * (self.pn[0] - self.pn[1]) / (self.pn[0] + self.pn[1] + 0.02)
            rate = float(np.clip(rate, -YAW_MAX, YAW_MAX))
        self.last_rate = rate
        return rate


_BRAIN = Brain()


def brain(conc, dt):
    return _BRAIN.step(conc, dt)


def reset_brain(ablate=False):
    global _BRAIN
    _BRAIN = Brain(ablate=ablate)
    return _BRAIN


class Pilot:
    def __init__(self, cond, ablate=False):
        self.cond = str(cond)
        self.ablate = bool(ablate)
        self.brain = reset_brain(ablate)
        self.prev_time = 0.0
        self.yaw = START_YAW
        self.pos = np.array([g.START_X, g.FRUIT[1], g.FRUIT[2]], dtype=float)
        self.off = None
        self.started = False

    def __call__(self, time, off):
        t = float(time)
        off = float(off)
        if self.off is None:
            self.off = off
            self.pos[1] = g.FRUIT[1] + off
        if not self.started:
            self.started = True
            if t <= 0.0:
                return self.pos.copy()
        if t <= self.prev_time:
            return self.pos.copy()
        dt = t - self.prev_time
        left = np.array([-math.sin(self.yaw), math.cos(self.yaw), 0.0])
        left_ant = self.pos + ANTENNA_DX * left
        right_ant = self.pos - ANTENNA_DX * left
        fruit = _fruit_at(off)
        conc = np.array(
            [
                math.exp(-np.linalg.norm(left_ant - fruit) / ODOR_LENGTH),
                math.exp(-np.linalg.norm(right_ant - fruit) / ODOR_LENGTH),
            ],
            dtype=float,
        )
        rate = self.brain.step(conc, dt)
        self.yaw += rate * dt
        self.pos[0] += MOVE_SPEED * math.cos(self.yaw) * dt
        self.pos[1] += MOVE_SPEED * math.sin(self.yaw) * dt
        self.prev_time = t
        return self.pos.copy()


def _parked_q(model, pilot):
    q = np.array(model.qpos0, dtype=float).copy()
    q[0] = 1.5
    return q


class Recorder:
    def __init__(self, model, cond, off, pilot):
        self.cond = str(cond)
        self.off = float(off)
        self.pilot = pilot
        self.brain = pilot.brain
        self.next_t = 0.02
        self.initial_q = _parked_q(model, pilot)
        self.frames = [
            self._frame(
                0.0,
                self.initial_q,
                pilot.pos,
                pilot.yaw,
                np.zeros(2),
                np.zeros(2),
            )
        ]

    def _frame(self, t, q, p, yaw, orn, pn):
        return {
            "t": float(t),
            "q": np.asarray(q, dtype=float).tolist(),
            "p": np.asarray(p, dtype=float).tolist(),
            "yaw": float(yaw),
            "orn": np.asarray(orn, dtype=float).tolist(),
            "pn": np.asarray(pn, dtype=float).tolist(),
        }

    def __call__(self, data, outcome):
        if self.off != 0.0:
            return
        t = float(getattr(data, "time", 0.0))
        q = np.array(getattr(data, "qpos", []), dtype=float, copy=True)
        if q.size == 0:
            return
        p = np.asarray(data.mocap_pos[0], dtype=float).copy()
        yaw = self.pilot.yaw
        if t + 1e-12 >= self.next_t:
            self.frames.append(self._frame(t, q, p, yaw, self.brain.orn, self.brain.pn))
            while self.next_t <= t + 1e-12:
                self.next_t += 0.02
        if outcome is not None and (
            not self.frames or abs(self.frames[-1]["t"] - t) > 1e-12
        ):
            self.frames.append(self._frame(t, q, p, yaw, self.brain.orn, self.brain.pn))


def _jsonable(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return str(obj)


def _row(result, cond, off, ablated):
    try:
        row = dict(result)
    except Exception:
        row = {"result": result}
    row["cond"] = str(cond)
    row["off"] = float(off)
    row["ablated"] = bool(ablated)
    return row


def main():
    model = g.load_model()
    trials = []
    traces = {"off": [], "on": []}
    for cond in ("off", "on"):
        for raw_off in g.OFFSETS:
            off = float(raw_off)
            pilot = Pilot(cond)
            recorder = Recorder(model, cond, off, pilot) if off == 0.0 else None
            result = g.run_trial(
                model,
                cond,
                off,
                g.SEED,
                pilot=pilot,
                observer=recorder,
            )
            trials.append(_row(result, cond, off, False))
            if recorder is not None:
                traces[cond] = recorder.frames
            if cond == "off":
                ablated_pilot = Pilot(cond, ablate=True)
                ablated_result = g.run_trial(
                    model,
                    cond,
                    off,
                    g.SEED,
                    pilot=ablated_pilot,
                    observer=None,
                )
                trials.append(_row(ablated_result, cond, off, True))
    payload = {"trials": trials, "traces": traces}
    path = pathlib.Path(__file__).resolve().parents[1] / "reports" / "banana-brain-runs.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=_jsonable), encoding="utf-8")


if __name__ == "__main__":
    main()
