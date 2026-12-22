"""Paired ON/OFF banana-guard trial with a FlyWire odor-driven fly."""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import banana_guard as g
import banana_physics as ph
import flybody_wing as flybody_bridge
import flywire783

NEURAL_DT = 0.010
ROBOT_DT = 0.002
SPEED_M_S = 0.14
ANTENNA_SEP_M = 0.0006
PLUME_SCALE_M = 0.08
CONCENTRATION_SAT = 0.55
CONTRAST_GAIN = 220.0
RATE_MIN_HZ = 20.0
RATE_MAX_HZ = 180.0
PN_TAU_S = 0.07
YAW_MAX_RAD_S = 2.5
YAW_RATE_SCALE_HZ = 18.0
GUARD_Q0_RAD = 1.5
PENETRATION_LIMIT_M = -0.0001
QUALIFICATION_GAP_M = 0.02
DIST_MAX_M = 1.0
INITIAL_YAW_RAD = math.pi + 0.45


@dataclass
class FlyFrame:
    t: float
    xyz: np.ndarray
    qpos: np.ndarray
    yaw: float
    pn_l: int
    pn_r: int
    hz_l: float
    hz_r: float


@dataclass
class FlyTrack:
    frames: list[FlyFrame]

    def __post_init__(self) -> None:
        self.times = np.asarray([frame.t for frame in self.frames], dtype=float)

    def sample(self, t: float) -> tuple[np.ndarray, float, np.ndarray]:
        times = self.times
        if t <= times[0]:
            i = j = 0
            alpha = 0.0
        elif t >= times[-1]:
            i = j = len(times) - 1
            alpha = 0.0
        else:
            j = int(np.searchsorted(times, t, side="right"))
            i = j - 1
            alpha = (t - times[i]) / (times[j] - times[i])
        first = self.frames[i]
        second = self.frames[j]
        xyz = (1.0 - alpha) * first.xyz + alpha * second.xyz
        yaw = first.yaw + alpha * _wrap_angle(second.yaw - first.yaw)
        qpos = (1.0 - alpha) * first.qpos + alpha * second.qpos
        if qpos.size >= 7:
            quat = qpos[3:7].copy()
            norm = float(np.linalg.norm(quat))
            if norm > 0.0:
                qpos[3:7] = quat / norm
        return xyz, float(yaw), qpos


def _wrap_angle(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


def _plume(point: np.ndarray, fruit: np.ndarray) -> float:
    distance = float(np.linalg.norm(point - fruit))
    return math.exp(-distance / PLUME_SCALE_M)


def _firing_rates(xyz: np.ndarray, yaw: float, fruit: np.ndarray, navigation: str = "legacy") -> tuple[float, float]:
    lateral = np.asarray([-math.sin(yaw), math.cos(yaw), 0.0], dtype=float)
    half = ANTENNA_SEP_M * 0.5
    left = _plume(xyz + lateral * half, fruit)
    right = _plume(xyz - lateral * half, fruit)
    mean = 0.5 * (left + right)
    if navigation == "upwind":
        distance = float(np.linalg.norm(xyz - fruit))
        base = float(np.clip(180.0 * math.exp(-distance / 0.25), 0.0, 180.0))
    else:
        base = RATE_MIN_HZ + (RATE_MAX_HZ - RATE_MIN_HZ) * float(np.clip(mean / CONCENTRATION_SAT, 0.0, 1.0))
    contrast = (left - right) / (left + right + 1e-12)
    drive = float(np.clip(contrast * CONTRAST_GAIN, -1.0, 1.0))
    lower = 0.0 if navigation == "upwind" else RATE_MIN_HZ
    left_hz = float(np.clip(base * (1.0 + drive), lower, RATE_MAX_HZ))
    right_hz = float(np.clip(base * (1.0 - drive), lower, RATE_MAX_HZ))
    return left_hz, right_hz


def _spike_count(value: object) -> int:
    array = np.asarray(value)
    if array.size == 0:
        return 0
    return int(np.rint(array.sum()))


def _load_physical_model():
    model, _info = ph.load_physical_model()
    model.opt.timestep = 0.002
    return model, mujoco.MjData(model)


def _fruit_center(model, data):
    return g.FRUIT.copy()


def _start_position(fruit):
    return np.array([g.START_X,fruit[1],fruit[2]],dtype=float)


def run_condition(track, seed, enabled, guard_target):
    model, data = _load_physical_model()
    dt = 0.002
    tick_s = g.b.TICK_S
    cadence = max(1, int(g.b.CAMERA_CADENCE_TICKS))
    sp = max(1, int(round(tick_s / dt)))
    delay = int(math.ceil(g.b.PHYSICAL_DEFAULT_SENSOR_DELAY_S / tick_s))
    fruit = g.FRUIT.copy()
    start = _start_position(fruit)
    mosq = model.body("mosquito").id
    swat = model.body("demo_swatter").id
    gname = lambda i: mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i)
    arm = [i for i in range(model.ngeom) if model.geom_bodyid[i] not in (0, mosq)]
    racket = [i for i in range(model.ngeom) if model.geom_bodyid[i] == swat]
    grip = set(getattr(g, "SWATTER_GRIP_GEOMS", ()))
    racket += [i for i in range(model.ngeom) if gname(i) in grip and i not in racket]
    robots = sorted(set(arm) | set(racket))
    bananas = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "banana_%d" % k) for k in range(5)]
    bananas = [b for b in bananas if b >= 0]
    fly = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "fly_body")]
    fly = [f for f in fly if f >= 0]
    mc = int(model.body_mocapid[mosq])
    srng = g.b.stream_rng(seed, "bedroom.sensor")
    drng = g.b.stream_rng(seed, "bedroom.physical_sensor_drop")
    data.qpos[0] = 1.5
    data.ctrl[0] = 1.5
    if mc >= 0:
        data.mocap_pos[mc] = np.asarray(track.frames[0].xyz, dtype=float)
    mujoco.mj_forward(model, data)
    initial_gap = float("inf")
    min_fly_banana_gap = float("inf")
    fly_entry_t = None
    for bgeom in bananas:
        for fgeom in fly:
            gap = float(mujoco.mj_geomDistance(model, data, fgeom, bgeom, 1e6, None))
            initial_gap = min(initial_gap, gap)
            min_fly_banana_gap = min(min_fly_banana_gap, gap)
            if gap <= QUALIFICATION_GAP_M and fly_entry_t is None:
                fly_entry_t = 0.0
    frames = list(track.frames)
    terminal = frames[-1].t
    q_by_frame = []
    counts = {"emitted": 0, "delivered": 0, "dropped": 0}
    ev_t, pend = [], []
    delivered, drops = 0, 0
    rb_t = rf_t = fb_t = pen_t = None
    rb_g = rf_g = fb_g = None
    clear = float("inf")
    for i in range(int(round(terminal / tick_s)) + 1):
        t = i * tick_s
        q_by_frame.append(data.qpos.tolist())
        if t >= terminal - 1e-9:
            break
        if i % cadence == 0:
            xyz, _yaw, _qp = track.sample(t)
            est = g.b._stereo_estimate(np.asarray(xyz, dtype=float), srng, model, data)
            counts["emitted"] += 1
            if est is None:
                counts["misses"] = 1 + counts.get("misses", 0)
            elif drng.random() < g.b.PHYSICAL_DEFAULT_SENSOR_DROP_PROBABILITY:
                drops += 1
                counts["dropped"] = 1 + counts.get("dropped", 0)
            else:
                pend.append([t + delay * tick_s, est])
        keep = []
        for due, est in pend:
            if t + 1e-9 < due:
                keep.append([due, est])
                continue
            delivered += 1
            counts["delivered"] += 1
            ev_t.append(t)
            e = np.asarray(est, dtype=float).ravel()
            if enabled and np.linalg.norm(e - fruit) <= g.GUARD_R:
                data.ctrl[0] = guard_target
        pend = keep
        for s in range(sp):
            mujoco.mj_step(model, data)
            ts = t + (s + 1) * dt
            xyz, _yaw, _qp = track.sample(ts)
            if mc >= 0:
                data.mocap_pos[mc] = np.asarray(xyz, dtype=float)
            mujoco.mj_forward(model, data)
            for b in bananas:
                for r in robots:
                    d = float(mujoco.mj_geomDistance(model, data, r, b, 1e6, None))
                    clear = min(clear, d)
                    if d < -1e-4 and pen_t is None:
                        pen_t = ts
                    if d <= 0.0 and rb_t is None:
                        rb_t, rb_g = ts, (gname(r), gname(b))
                for f in fly:
                    d = float(mujoco.mj_geomDistance(model, data, f, b, 1e6, None))
                    min_fly_banana_gap = min(min_fly_banana_gap, d)
                    if d <= QUALIFICATION_GAP_M and fly_entry_t is None:
                        fly_entry_t = ts
                    if d <= 0.0 and fb_t is None:
                        fb_t, fb_g = ts, (gname(f), gname(b))
            for r in racket:
                for f in fly:
                    d = float(mujoco.mj_geomDistance(model, data, r, f, 1e6, None))
                    if d <= 0.0 and rf_t is None:
                        rf_t, rf_g = ts, (gname(r), gname(f))
            if pen_t is not None or rf_t is not None or fb_t is not None:
                break
        if pen_t is not None or rf_t is not None or fb_t is not None:
            q_by_frame.append(data.qpos.tolist())
            break
    while len(q_by_frame) < len(frames):
        q_by_frame.append(None)
    cands = [(rb_t, "robot_banana", rb_g), (rf_t, "robot_fly", rf_g), (fb_t, "fly_banana", fb_g)]
    cands = [c for c in cands if c[0] is not None]
    first = None
    if cands:
        tt, ty, gg = min(cands, key=lambda c: c[0])
        first = {"type": ty, "t": float(tt), "geoms": gg}
    fl = min([x for x in (rf_t, fb_t) if x is not None], default=None)
    valid = pen_t is None or (fl is not None and pen_t > fl)
    return {
        "q_by_frame": q_by_frame,
        "guard_enabled": bool(enabled),
        "sensor_event_t": ev_t[0] if ev_t else None,
        "sensor_counts": counts,
        "delivered": delivered,
        "drops": drops,
        "first_collision": first,
        "minimum_fruit_clearance_m": None if clear == float("inf") else float(clear),
        "robot_banana_violation_t": rb_t,
        "robot_fly_contact_t": rf_t,
        "fly_banana_contact_t": fb_t,
        "final_guard_q_rad": float(data.qpos[0]),
        "valid": bool(valid),
        "fly_banana_initial_gap_m": None if initial_gap == float("inf") else initial_gap,
        "fly_banana_first_entry_t": fly_entry_t,
        "fly_banana_minimum_surface_gap_m": None if min_fly_banana_gap == float("inf") else min_fly_banana_gap,
    }


def simulate_fly(root: Path, seed: int, start: np.ndarray, fruit: np.ndarray, duration: float, navigation: str = "legacy") -> FlyTrack:
    brain = flywire783.Brain(str(root), int(seed))
    fly = flybody_bridge.Fly(str(root), np.asarray(start, dtype=float), INITIAL_YAW_RAD)
    steps = max(1, int(round(duration / NEURAL_DT)))
    xyz = np.asarray(fly.pos(), dtype=float).reshape(3)
    yaw = float(fly.yaw())
    left_hz, right_hz = _firing_rates(xyz, yaw, fruit, navigation)
    frames = [
        FlyFrame(
            0.0,
            xyz.copy(),
            np.asarray(fly.data.qpos, dtype=float).copy(),
            yaw,
            0,
            0,
            left_hz,
            right_hz,
        )
    ]
    filtered_left = 0.0
    filtered_right = 0.0
    alpha = 1.0 - math.exp(-NEURAL_DT / PN_TAU_S)
    for step in range(1, steps + 1):
        left_hz, right_hz = _firing_rates(xyz, yaw, fruit, navigation)
        raw_left, raw_right = brain.step(left_hz, right_hz, ms=10)
        pn_left = _spike_count(raw_left)
        pn_right = _spike_count(raw_right)
        filtered_left += alpha * (pn_left / NEURAL_DT - filtered_left)
        filtered_right += alpha * (pn_right / NEURAL_DT - filtered_right)
        if navigation == "upwind":
            gate = float(np.clip((filtered_left + filtered_right - 15.0) / 100.0, 0.0, 1.0))
            yaw_rate = gate * 1.2 * math.tanh(_wrap_angle(math.pi - yaw))
            yaw_rate += float(np.clip((filtered_left - filtered_right) * 0.02, -0.12, 0.12))
            speed = SPEED_M_S * gate
        else:
            yaw_rate = YAW_MAX_RAD_S * math.tanh((filtered_left - filtered_right) / YAW_RATE_SCALE_HZ)
            speed = SPEED_M_S
        fly.advance(speed, float(yaw_rate), NEURAL_DT)
        if fly.ended:
            raise RuntimeError(f"flight ended at simulation time {fly._physics.data.time}")
        xyz = np.asarray(fly.pos(), dtype=float).reshape(3)
        yaw = float(fly.yaw())
        frames.append(
            FlyFrame(
                step * NEURAL_DT,
                xyz.copy(),
                np.asarray(fly.data.qpos, dtype=float).copy(),
                yaw,
                pn_left,
                pn_right,
                left_hz,
                right_hz,
            )
        )
    return FlyTrack(frames)


def _frames_payload(track: FlyTrack, on_q: list[float | None], off_q: list[float | None]) -> list[dict]:
    frames = []
    for index, frame in enumerate(track.frames):
        frames.append(
            {
                "t": float(frame.t),
                "fly_xyz_m": [float(value) for value in frame.xyz],
                "fly_qpos": [float(value) for value in frame.qpos],
                "yaw": float(frame.yaw),
                "pn_L": int(frame.pn_l),
                "pn_R": int(frame.pn_r),
                "hz_L": float(frame.hz_l),
                "hz_R": float(frame.hz_r),
                "robot_q_on": on_q[index],
                "robot_q_off": off_q[index],
            }
        )
    return frames


def _public_result(result: dict) -> dict:
    return {key: value for key, value in result.items() if key != "q_by_frame"}


def _qualification_status(off: dict, on: dict | None) -> tuple[str, str, bool]:
    if off.get("fly_banana_initial_gap_m") is not None and off["fly_banana_initial_gap_m"] <= QUALIFICATION_GAP_M:
        return "invalid_start_inside", "not_evaluated", False
    if not off.get("valid", False):
        return "invalid_physics", "not_evaluated", False
    if off.get("fly_banana_first_entry_t") is None:
        return "invalid_no_baseline_approach", "not_evaluated", False
    if on is None:
        return "invalid_physics", "not_evaluated", False
    if not on.get("valid", False):
        return "invalid_physics", "not_evaluated", False
    if on.get("fly_banana_first_entry_t") is not None:
        return "valid", "failure", True
    if on.get("robot_fly_contact_t") is not None and on["robot_fly_contact_t"] < off["fly_banana_first_entry_t"]:
        return "valid", "blocked", True
    return "valid", "inconclusive", True


def _format_time(value: float | None) -> str:
    return "none" if value is None else f"{value:.3f}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--duration", type=float, default=4.0)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--guard-target", type=float, default=1.2)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--navigation", choices=("legacy", "upwind"), default="legacy")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    if args.out is None:
        args.out = ROOT / "reports" / ("banana-upwind-qualification.json" if args.navigation == "upwind" else "banana-connectome.json")

    probe_model, probe_data = _load_physical_model()
    mujoco.mj_forward(probe_model, probe_data)
    fruit = _fruit_center(probe_model, probe_data)
    start = _start_position(fruit)
    track = simulate_fly(args.root, args.seed, start, fruit, args.duration, args.navigation)
    checkpoint = args.out.with_name(args.out.stem + "-fly-track-checkpoint.json")
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    checkpoint.write_text(json.dumps({
        "metadata": {"seed": int(args.seed), "duration_s": float(track.frames[-1].t), "navigation": args.navigation,
                     "fruit_xyz_m": [float(value) for value in fruit], "start_xyz_m": [float(value) for value in start]},
        "frames": [{"t": float(f.t), "fly_xyz_m": f.xyz.tolist(), "fly_qpos": f.qpos.tolist(), "yaw": f.yaw,
                    "pn_L": f.pn_l, "pn_R": f.pn_r, "hz_L": f.hz_l, "hz_R": f.hz_r} for f in track.frames],
    }, indent=2, allow_nan=False), encoding="utf-8")
    off = run_condition(track, args.seed, False, args.guard_target)
    inside = off.get("fly_banana_initial_gap_m") is not None and off["fly_banana_initial_gap_m"] <= QUALIFICATION_GAP_M
    eligible = bool(off["valid"] and not inside and off.get("fly_banana_first_entry_t") is not None and off.get("fly_banana_initial_gap_m", float("inf")) > QUALIFICATION_GAP_M)
    on = run_condition(track, args.seed, True, args.guard_target) if eligible else None
    experiment_status, assessment, eligible = _qualification_status(off, on)

    spikes_left = sum(frame.pn_l for frame in track.frames)
    spikes_right = sum(frame.pn_r for frame in track.frames)
    yaw_initial = track.frames[0].yaw
    yaw_final = track.frames[-1].yaw
    yaw_change = _wrap_angle(yaw_final - yaw_initial)
    unwrapped_yaw_change = float(np.unwrap([frame.yaw for frame in track.frames])[-1] - np.unwrap([frame.yaw for frame in track.frames])[0])

    payload = {
        "metadata": {
            "experiment": "banana-connectome",
            "limitation": (
                "FlyWire neural dynamics receive synthetic bilateral odor-driven ORN rates. The robot "
                "is a separate MuJoCo world driven one-way through the ph "
                "fly_body proxy. Camera estimates use bedroom g.b._stereo_estimate at "
                "g.b.CAMERA_CADENCE_TICKS with g.b.stream_rng(seed). Contacts are first terminal "
                "events from mj_geomDistance audited at 2 ms; each condition is truncated independently. "
                + ("In upwind mode an external steering rule reads filtered PN sum and measured body heading to gate forward speed and steer toward assumed -X, with bounded PN differential yaw correction; wind is assumed constant +X. "
                   if args.navigation == "upwind" else "Legacy mode uses bilateral PN difference with a fixed cross-wiring sign for yaw. ")
                + "The odor field and wind are synthetic/assumed; there is no robot arm feedback or fruit-bearing oracle. No outcome is manipulated."
            ),
            "seed": int(args.seed),
            "duration_s": float(track.frames[-1].t),
            "speed_m_s": SPEED_M_S,
            "antenna_separation_m": ANTENNA_SEP_M,
            "guard_q0_rad": GUARD_Q0_RAD,
            "guard_target_rad": float(args.guard_target),
            "initial_yaw_rad": INITIAL_YAW_RAD,
            "fruit_xyz_m": [float(value) for value in fruit],
            "start_xyz_m": [float(value) for value in start],
            "camera_cadence_ticks": int(g.b.CAMERA_CADENCE_TICKS),
            "neural_dt_s": NEURAL_DT,
            "robot_dt_s": ROBOT_DT,
            "navigation": args.navigation,
            "speed_policy": "upwind mode uses 0.14 m/s times PN-sum odor gate; legacy uses constant 0.14 m/s",
            "assumed_wind": "constant +X; upwind direction is -X",
            "odor_model": "synthetic isotropic concentration 180*exp(-distance/0.25m) Hz, bounded bilateral contrast",
            "qualification": {"fly_banana_surface_gap_threshold_m": QUALIFICATION_GAP_M},
        },
        "results": {
            "neural": {
                "spikes_L": int(spikes_left),
                "spikes_R": int(spikes_right),
                "yaw_initial_rad": float(yaw_initial),
                "yaw_final_rad": float(yaw_final),
                "yaw_change_rad": float(yaw_change),
                "yaw_change_principal_rad": float(yaw_change),
                "unwrapped_yaw_change_rad": unwrapped_yaw_change,
            },
            "first_events": {
                "sensor_on_t": None if on is None else on["sensor_event_t"],
                "sensor_off_t": off["sensor_event_t"],
                "robot_fly_contact_on_t": None if on is None else on["robot_fly_contact_t"],
                "robot_fly_contact_off_t": off["robot_fly_contact_t"],
                "fly_banana_contact_on_t": None if on is None else on["fly_banana_contact_t"],
                "fly_banana_contact_off_t": off["fly_banana_contact_t"],
                "robot_banana_violation_on_t": None if on is None else on["robot_banana_violation_t"],
                "robot_banana_violation_off_t": off["robot_banana_violation_t"],
            },
            "on": None if on is None else _public_result(on),
            "off": _public_result(off),
            "assessment": assessment,
            "blocking_outcome": assessment,
            "experiment_status": experiment_status,
            "denominator_eligible": eligible,
        },
        "frames": _frames_payload(track, [None] * len(track.frames) if on is None else on["q_by_frame"], off["q_by_frame"]),
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, allow_nan=False)

    print("banana-connectome")
    print(
        f"  duration={track.frames[-1].t:.3f}s seed={args.seed} "
        f"fruit=({fruit[0]:.3f},{fruit[1]:.3f},{fruit[2]:.3f})"
    )
    print(
        f"  spikes L={spikes_left} R={spikes_right} "
        f"yaw {yaw_initial:+.3f}->{yaw_final:+.3f} ({yaw_change:+.3f} rad)"
    )
    for label, result in (("ON", on), ("OFF", off)):
        if result is None:
            print("  ON: not evaluated (OFF qualification failed)")
            continue
        collision = result["first_collision"]
        collision_type = "none" if collision is None else collision["type"]
        clearance = result["minimum_fruit_clearance_m"]
        clearance_text = "none" if clearance is None else f"{clearance:.4f}m"
        print(
            f"  {label}: sensor={_format_time(result['sensor_event_t'])} "
            f"detections={result['sensor_counts']} collision={collision_type} "
            f"clearance={clearance_text} valid={result['valid']}"
        )
    print(f"  wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
