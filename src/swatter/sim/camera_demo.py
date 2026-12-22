import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np

from swatter.constants import MYCOBOT_SWATTER_HALF_EXTENTS_M, SWATTER_HALF_EXTENTS_M, TICK_S
from swatter.contracts import (
    AimCommand,
    CameraCalibration,
    Components,
    Mat3,
    MicEvent,
    MosquitoState,
    PixelDetection,
    SwatterPose,
    TargetEstimate,
    Vec3,
)
from swatter.eval.compare import Comparison, compare
from swatter.eval.runner import Report, evaluate
from swatter.eval.seeds import stream_rng
from swatter.sim.bindings import (
    MjData,
    MjSpec,
    Renderer,
    mj_comPos,
    mj_forward,
    mj_jacSite,
    mj_kinematics,
    mj_resetData,
    mj_resetDataKeyframe,
    mj_step,
    mjtGeom,
    mju_mat2Quat,
)
from swatter.stubs import NullAim, SilentMic, StraightMosquito

HALF_EXTENTS = SWATTER_HALF_EXTENTS_M
CADENCE_TICKS = 10
MAX_DEMO_TICKS = 600


class ManeuveringMosquito:
    def __init__(self, start_world_m: Vec3, velocity_world_mps: Vec3) -> None:
        self._start = np.asarray(start_world_m, dtype=float)
        self._initial_velocity = np.asarray(velocity_world_mps, dtype=float)
        self._tick = 0
        self._state = MosquitoState(0, cast(Vec3, tuple(self._start)), cast(Vec3, tuple(self._initial_velocity)))
        self._origin = self._start.copy()
        self._exit_velocity = self._initial_velocity.copy()

    def reset(self, seed: int) -> MosquitoState:
        start_offset = stream_rng(seed, "mosquito.start").uniform(-0.028, 0.028, size=3)
        rng = stream_rng(seed, "mosquito.camera_maneuver")
        lateral = float(rng.choice((-1.0, 1.0))) * float(rng.uniform(0.14, 0.23))
        vertical = float(rng.choice((-1.0, 1.0))) * float(rng.uniform(0.10, 0.18))
        longitudinal = -float(rng.uniform(0.15, 0.30))
        self._origin = self._start + start_offset
        self._exit_velocity = self._initial_velocity + np.array((lateral, longitudinal, vertical))
        self._tick = 0
        self._state = MosquitoState(
            0,
            cast(Vec3, tuple(float(value) for value in self._origin)),
            cast(Vec3, tuple(float(value) for value in self._initial_velocity)),
        )
        return self._state

    def step(self) -> MosquitoState:
        self._tick += 1
        tick = self._tick
        delay = 0.08
        duration = 0.34
        elapsed = tick * TICK_S
        maneuver_elapsed = max(elapsed - delay, 0.0)
        u = min(maneuver_elapsed / duration, 1.0)
        blend = u * u * (3.0 - 2.0 * u)
        integrated_blend = duration * (u**3 - 0.5 * u**4)
        delta = self._exit_velocity - self._initial_velocity
        if maneuver_elapsed > duration:
            integrated_blend += maneuver_elapsed - duration
        position = self._origin + self._initial_velocity * elapsed + delta * integrated_blend
        velocity = self._initial_velocity + delta * blend
        self._state = MosquitoState(
            tick,
            cast(Vec3, tuple(float(value) for value in position)),
            cast(Vec3, tuple(float(value) for value in velocity)),
        )
        return self._state


def _look_at(position: np.ndarray, target: np.ndarray) -> np.ndarray:
    forward = target - position
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, np.array((0.0, 0.0, 1.0)))
    right /= np.linalg.norm(right)
    up = np.cross(-forward, right)
    matrix = np.stack((right, up, -forward), axis=1)
    quat = np.zeros(4)
    mju_mat2Quat(quat, matrix.reshape(-1))
    return quat


def _scene(model_path: str, width: int, height: int) -> tuple[Any, Any, Any, int]:
    spec = MjSpec.from_file(model_path)
    mycobot = spec.body("joint1") is not None
    hit_half_extents = MYCOBOT_SWATTER_HALF_EXTENTS_M if mycobot else SWATTER_HALF_EXTENTS_M
    spec.option.timestep = TICK_S
    red = spec.add_material(name="demo_target_red", rgba=[1.0, 0.02, 0.015, 1.0])
    red.emission = 1.0
    green = spec.add_material(name="demo_target_green", rgba=[0.02, 1.0, 0.03, 1.0])
    green.emission = 1.0
    spec.add_material(name="demo_floor", rgba=[0.13, 0.15, 0.18, 1.0])
    spec.worldbody.add_geom(
        name="demo_floor",
        type=mjtGeom.mjGEOM_PLANE,
        size=[2.0, 2.0, 0.1],
        pos=[0.0, 0.3, 0.0],
        material="demo_floor",
        contype=0,
        conaffinity=0,
    )
    spec.worldbody.add_light(name="demo_key", pos=[0.4, -0.6, 1.6], dir=[-0.2, 0.4, -1.0])
    if not mycobot:
        wrist = spec.body("wrist_3_link")
        swatter = wrist.add_body(name="demo_swatter", pos=[0.0, 0.1, 0.0])
        swatter.add_geom(
            name="demo_swatter_face",
            type=mjtGeom.mjGEOM_BOX,
            size=list(hit_half_extents),
            rgba=[0.9, 0.75, 0.1, 1.0],
            contype=0,
            conaffinity=0,
        )
        swatter.add_site(name="demo_swatter_site", size=[0.005, 0.005, 0.005])
    target_start = [0.18, 0.20, 0.521] if mycobot else [-0.134, 0.80, 0.70]
    target = spec.worldbody.add_body(name="demo_target", pos=target_start, mocap=True)
    target.add_geom(
        name="demo_target_geom",
        type=mjtGeom.mjGEOM_SPHERE,
        size=[0.0015, 0.0, 0.0],
        material="demo_target_green" if mycobot else "demo_target_red",
        contype=0,
        conaffinity=0,
    )
    center = np.array([0.12, -0.02, 0.48]) if mycobot else np.array([-0.134, 0.50, 0.66])
    camera_positions = (
        (np.array([0.44, 0.18, 0.78]), np.array([-0.34, 0.18, 0.78]))
        if mycobot
        else (np.array([0.30, 0.28, 0.92]), np.array([-0.62, 0.28, 0.92]))
    )
    for index, position in enumerate(camera_positions):
        camera = spec.worldbody.add_camera(name=f"demo_cam{index}", pos=position.tolist(), fovy=45.0)
        camera.quat = _look_at(position, center)
    model = spec.compile()
    model.vis.global_.offwidth = width
    model.vis.global_.offheight = height
    data = MjData(model)
    mj_resetDataKeyframe(model, data, 0)
    mj_forward(model, data)
    renderer = Renderer(model, height=height, width=width)
    return model, data, renderer, model.body("demo_target").mocapid[0]


class CameraWorld:
    def __init__(self, model_path: str, width: int, height: int) -> None:
        self.model, self.data, self.renderer, self.mocap_id = _scene(model_path, width, height)
        try:
            self.model.body("joint1")
            self.mycobot = True
        except KeyError:
            self.mycobot = False
        self.hit_half_extents = MYCOBOT_SWATTER_HALF_EXTENTS_M if self.mycobot else SWATTER_HALF_EXTENTS_M
        self.width = width
        self.height = height
        self.render_calls = 0
        self.tick = 0
        self.start = np.array([0.18, 0.20, 0.521]) if self.mycobot else np.array([-0.134, 0.80, 0.70])
        self.velocity = np.array([0.0, -0.5, 0.0]) if self.mycobot else np.array([0.0, -0.75, 0.0])
        self.mosquito = (
            ManeuveringMosquito(tuple(self.start), tuple(self.velocity))
            if self.mycobot
            else StraightMosquito(tuple(self.start), tuple(self.velocity))
        )
        self.site_id = self.model.site("demo_swatter_site").id
        self.home_q = (
            np.zeros(6)
            if self.mycobot
            else np.array([-1.5708, -1.5708, 1.5708, -1.5708, -1.5708, 0.0])
        )
        self.strike_y = -0.0646 if self.mycobot else 0.45
        self.previous_detection: tuple[int, np.ndarray] | None = None
        self.lock_tick: int | None = None
        self._last_q = self.home_q.copy()
        self._camera_calibrations = self._calibrations()

    def _calibrations(self) -> tuple[CameraCalibration, ...]:
        values = []
        focal = (self.height / 2.0) / math.tan(math.radians(45.0) / 2.0)
        for index in range(2):
            camera_id = self.model.camera(f"demo_cam{index}").id
            position = cast(Vec3, tuple(float(x) for x in self.data.cam_xpos[camera_id]))
            rotation = cast(
                Mat3, tuple(tuple(float(x) for x in row) for row in self.data.cam_xmat[camera_id].reshape(3, 3))
            )
            values.append(
                CameraCalibration(
                    camera_id,
                    position,
                    rotation,
                    (focal, focal),
                    (self.width / 2.0, self.height / 2.0),
                    self.width,
                    self.height,
                )
            )
        return tuple(values)

    def reset(self, seed: int) -> MosquitoState:
        self.start = np.array([0.18, 0.20, 0.521]) if self.mycobot else np.array([-0.134, 0.80, 0.70])
        self.velocity = np.array([0.0, -0.5, 0.0]) if self.mycobot else np.array([0.0, -0.75, 0.0])
        self.tick = 0
        self.previous_detection = None
        self.lock_tick = None
        mj_resetDataKeyframe(self.model, self.data, 0)
        state = self.mosquito.reset(seed)
        self.start = np.asarray(state.pos_world_m)
        self.data.mocap_pos[self.mocap_id] = self.start
        mj_forward(self.model, self.data)
        self._last_q = self.home_q.copy()
        return state

    def step_target(self) -> MosquitoState:
        self.tick += 1
        state = self.mosquito.step()
        self.data.mocap_pos[self.mocap_id] = state.pos_world_m
        mj_forward(self.model, self.data)
        return state

    def arm_reset(self) -> SwatterPose:
        self.data.qpos[:6] = self.home_q
        self.data.ctrl[:6] = self.home_q
        self.data.qvel[:] = 0.0
        mj_forward(self.model, self.data)
        return self.pose(0)

    def pose(self, tick: int) -> SwatterPose:
        position = cast(Vec3, tuple(float(x) for x in self.data.site_xpos[self.site_id]))
        rotation = cast(
            Mat3, tuple(tuple(float(x) for x in row) for row in self.data.site_xmat[self.site_id].reshape(3, 3))
        )
        return SwatterPose(
            tick,
            position,
            rotation,
        )

    def aim_update(self, tick: int, detections: tuple[PixelDetection, ...]) -> TargetEstimate | None:
        if len(detections) < 2:
            return None
        point = self._triangulate(detections)
        if self.previous_detection is None:
            self.previous_detection = (tick, point)
            return None
        prev_tick, prev_point = self.previous_detection
        velocity = (point - prev_point) / ((tick - prev_tick) * TICK_S)
        self.previous_detection = (tick, point)
        if self.lock_tick is None:
            self.lock_tick = tick
        covariance = tuple(tuple(0.0 for _ in range(6)) for _ in range(6))
        estimate_position = cast(Vec3, tuple(float(x) for x in point))
        estimate_velocity = cast(Vec3, tuple(float(x) for x in velocity))
        return TargetEstimate(tick, estimate_position, estimate_velocity, covariance)

    def _detect(self, image: np.ndarray) -> tuple[float, float] | None:
        red, green, blue = (image[:, :, channel].astype(float) for channel in range(3))
        if self.mycobot:
            mask = (green > 90.0) & (green > red * 1.5) & (green > blue * 1.3)
            weights = green[mask] - np.maximum(red[mask], blue[mask])
        else:
            mask = (red > 90.0) & (green < 70.0) & (blue < 70.0)
            weights = red[mask] - np.maximum(green[mask], blue[mask])
        ys, xs = np.nonzero(mask)
        if len(xs) == 0:
            return None
        total = float(weights.sum())
        if total <= 0.0:
            return None
        return (float((xs * weights).sum() / total + 0.5), float((ys * weights).sum() / total + 0.5))

    def observe(self, truth: MosquitoState) -> tuple[PixelDetection, ...]:
        if truth.tick % CADENCE_TICKS:
            return ()
        found = []
        for calibration in self._camera_calibrations:
            self.renderer.update_scene(self.data, camera=calibration.camera_id)
            pixel = self._detect(self.renderer.render())
            self.render_calls += 1
            if pixel is not None:
                found.append(PixelDetection(calibration.camera_id, truth.tick, truth.tick, pixel[0], pixel[1]))
        return tuple(found)

    def _triangulate(self, detections: tuple[PixelDetection, ...]) -> Any:
        rays = []
        for detection in detections[:2]:
            calib = next(c for c in self._camera_calibrations if c.camera_id == detection.camera_id)
            rotation = np.asarray(calib.rot_world_from_camera)
            fx, fy = calib.focal_length_px
            cx, cy = calib.principal_point_px
            direction = rotation @ np.array([(detection.u_px - cx) / fx, -(detection.v_px - cy) / fy, -1.0])
            direction /= np.linalg.norm(direction)
            rays.append((np.asarray(calib.pos_world_m), direction))
        c0, d0 = rays[0]
        c1, d1 = rays[1]
        dot = float(d0 @ d1)
        matrix = np.array([[1.0, -dot], [-dot, 1.0]])
        rhs = np.array([d0 @ (c1 - c0), -d1 @ (c1 - c0)])
        t0, t1 = np.linalg.solve(matrix, rhs)
        return 0.5 * ((c0 + t0 * d0) + (c1 + t1 * d1))

    def drive(self, command: AimCommand | None) -> None:
        if command is not None:
            goal = np.asarray(command.strike_point_world_m)
            self._last_q = self._ik(goal)
        self.data.ctrl[:6] = self._last_q
        mj_step(self.model, self.data)
        mj_forward(self.model, self.data)

    def _ik(self, target: np.ndarray) -> Any:
        initial = self.data.qpos.copy()
        q = self._ik_on_data(target, self.data, self.data.qpos[:6].copy())
        self.data.qpos[:] = initial
        mj_kinematics(self.model, self.data)
        return q

    def _adaptive_aim(self, estimate: TargetEstimate) -> AimCommand | None:
        position = np.asarray(estimate.pos_world_m, dtype=float)
        velocity = np.asarray(estimate.vel_world_mps, dtype=float)
        fixed_dt = (self.strike_y - position[1]) / velocity[1] if velocity[1] < -1e-3 else math.inf
        candidates = {round(ticks * TICK_S, 6) for ticks in range(20, 321, 10)}
        if math.isfinite(fixed_dt) and 0.04 <= fixed_dt <= 0.64:
            candidates.add(round(fixed_dt, 6))
        live_q = self.data.qpos[:6].copy()
        live_v = self.data.qvel[:6].copy()
        live_ctrl = self.data.ctrl[:6].copy()
        scratch = MjData(self.model)
        half_extents = np.asarray(self.hit_half_extents)
        for dt in sorted(candidates):
            ticks = max(1, round(dt / TICK_S))
            point = position + velocity * (ticks * TICK_S)
            mj_resetData(self.model, scratch)
            scratch.qpos[:6] = live_q
            scratch.qvel[:6] = live_v
            scratch.ctrl[:6] = live_ctrl
            mj_forward(self.model, scratch)
            goal_q = self._ik_on_data(point, scratch, live_q)
            scratch.qpos[:6] = live_q
            scratch.qvel[:6] = live_v
            scratch.ctrl[:6] = live_ctrl
            mj_forward(self.model, scratch)
            scratch.ctrl[:6] = goal_q
            contact_ticks: int | None = None
            horizon = min(320, ticks + 80)
            for elapsed_ticks in range(1, horizon + 1):
                mj_step(self.model, scratch)
                mj_forward(self.model, scratch)
                future_point = position + velocity * (elapsed_ticks * TICK_S)
                offset_world = future_point - scratch.site_xpos[self.site_id]
                rotation = scratch.site_xmat[self.site_id].reshape(3, 3)
                offset_local = rotation.T @ offset_world
                if np.all(np.abs(offset_local) <= half_extents):
                    contact_ticks = elapsed_ticks
                    break
            if contact_ticks is not None:
                return AimCommand(
                    estimate.tick,
                    cast(Vec3, tuple(float(value) for value in point)),
                    estimate.tick + contact_ticks,
                )
        return None

    def _existing_aim_valid(self, estimate: TargetEstimate) -> bool:
        if not self.mycobot:
            return False
        position = np.asarray(estimate.pos_world_m, dtype=float)
        velocity = np.asarray(estimate.vel_world_mps, dtype=float)
        if not np.all(np.isfinite(position)) or not np.all(np.isfinite(velocity)):
            return False
        scratch = MjData(self.model)
        mj_resetData(self.model, scratch)
        scratch.qpos[:6] = self.data.qpos[:6]
        scratch.qvel[:] = self.data.qvel
        scratch.ctrl[:] = self.data.ctrl
        mj_forward(self.model, scratch)
        scratch.ctrl[:6] = self._last_q
        half_extents = np.asarray(self.hit_half_extents)
        for elapsed_ticks in range(1, 321):
            mj_step(self.model, scratch)
            mj_forward(self.model, scratch)
            future_target = position + velocity * (elapsed_ticks * TICK_S)
            offset_world = future_target - scratch.site_xpos[self.site_id]
            rotation = scratch.site_xmat[self.site_id].reshape(3, 3)
            offset_local = rotation.T @ offset_world
            if np.all(np.abs(offset_local) <= half_extents):
                return True
        return False

    def _ik_on_data(self, target: np.ndarray, data: Any, seed: np.ndarray) -> np.ndarray:
        q = seed.copy()
        jacp = np.zeros((3, self.model.nv))
        jacr = np.zeros((3, self.model.nv))
        for _ in range(45):
            data.qpos[:6] = q
            mj_kinematics(self.model, data)
            if self.mycobot:
                mj_comPos(self.model, data)
            error = target - data.site_xpos[self.site_id]
            if np.linalg.norm(error) < 0.004:
                break
            mj_jacSite(self.model, data, jacp, jacr, self.site_id)
            jac = jacp[:, :6]
            q += jac.T @ np.linalg.solve(jac @ jac.T + 1e-3 * np.eye(3), error)
            q = np.clip(q, self.model.jnt_range[:6, 0], self.model.jnt_range[:6, 1])
        return q

    def close(self) -> None:
        self.renderer.close()


@dataclass(frozen=True)
class DemoOutcome:
    tracking: Report
    baseline: Report
    tracking_render_calls: int
    baseline_render_calls: int
    comparison: Comparison


class _Mosquito:
    def __init__(self, world: CameraWorld) -> None:
        self.world = world

    def reset(self, seed: int) -> MosquitoState:
        return self.world.reset(seed)

    def step(self) -> MosquitoState:
        return self.world.step_target()


class _Rig:
    def __init__(self, world: CameraWorld) -> None:
        self.world = world

    def camera_ids(self) -> tuple[int, ...]:
        return tuple(item.camera_id for item in self.world._camera_calibrations)

    def calibrations(self) -> tuple[CameraCalibration, ...]:
        return self.world._camera_calibrations

    def set_active(self, camera_ids: tuple[int, ...]) -> None:
        return None

    def active(self) -> tuple[int, ...]:
        return self.camera_ids()

    def observe(self, truth: MosquitoState) -> tuple[PixelDetection, ...]:
        return self.world.observe(truth)


class _Selector:
    def __init__(self, rig: _Rig) -> None:
        self.rig = rig

    def select(self, event: MicEvent) -> tuple[int, ...]:
        return self.rig.camera_ids()


class _Estimator:
    def __init__(self, world: CameraWorld) -> None:
        self.world = world

    def update(self, tick: int, detections: tuple[PixelDetection, ...]) -> TargetEstimate | None:
        return self.world.aim_update(tick, detections)


class _Arm:
    def __init__(self, world: CameraWorld) -> None:
        self.world = world
        self.tick = 0

    def reset(self) -> SwatterPose:
        self.tick = 0
        return self.world.arm_reset()

    def step(self, command: AimCommand | None) -> SwatterPose:
        self.tick += 1
        self.world.drive(command)
        return self.world.pose(self.tick)


class _CameraAim:
    def __init__(self, world: CameraWorld) -> None:
        self.world = world
        self.strike_y = world.strike_y
        self._last_direction: np.ndarray | None = None
        self._last_estimate_tick: int | None = None
        self._recovering = False

    def aim(self, estimate: TargetEstimate, swatter: SwatterPose) -> AimCommand | None:
        if self.world.mycobot:
            if self._last_estimate_tick is not None and estimate.tick <= self._last_estimate_tick:
                self._last_direction = None
                self._recovering = False
            velocity = np.asarray(estimate.vel_world_mps, dtype=float)
            speed = float(np.linalg.norm(velocity))
            direction = velocity / speed if speed > 1e-8 else None
            turned = False
            if direction is not None and self._last_direction is not None:
                cosine = float(np.clip(np.dot(self._last_direction, direction), -1.0, 1.0))
                turned = cosine < math.cos(math.radians(15.0))
            if turned:
                if self.world._existing_aim_valid(estimate):
                    self._recovering = False
                    self._last_direction = direction
                    self._last_estimate_tick = estimate.tick
                    return None
                self.world._last_q = self.world.data.qpos[:6].copy()
                self._recovering = True
            self._last_direction = direction
            self._last_estimate_tick = estimate.tick
            command = self.world._adaptive_aim(estimate)
            if command is not None:
                self._recovering = False
                return command
            if self._recovering and direction is not None:
                displacement = velocity * 0.04
                distance = float(np.linalg.norm(displacement))
                if distance > 0.025:
                    displacement *= 0.025 / distance
                pursuit_point = np.asarray(estimate.pos_world_m, dtype=float) + displacement
                return AimCommand(
                    estimate.tick,
                    cast(Vec3, tuple(float(value) for value in pursuit_point)),
                    estimate.tick + max(1, round(0.04 / TICK_S)),
                )
            return None
        vx, vy, vz = estimate.vel_world_mps
        if vy >= -1e-3:
            return None
        dt = (self.strike_y - estimate.pos_world_m[1]) / vy
        if dt <= 0.0:
            return None
        point = (
            estimate.pos_world_m[0] + vx * dt,
            self.strike_y,
            estimate.pos_world_m[2] + vz * dt,
        )
        strike_tick = estimate.tick + max(1, round(dt / TICK_S))
        return AimCommand(estimate.tick, point, strike_tick)


def _components(world: CameraWorld, tracking: bool) -> Components:
    rig = _Rig(world)
    return Components(
        mosquito=_Mosquito(world),
        mic=SilentMic(),
        selector=_Selector(rig),
        rig=rig,
        estimator=_Estimator(world),
        aim=_CameraAim(world) if tracking else NullAim(),
        arm=_Arm(world),
    )


def run_camera_demo(
    model_path: Path,
    seeds: tuple[int, ...],
    *,
    width_px: int = 1920,
    height_px: int = 1080,
    max_ticks: int = MAX_DEMO_TICKS,
) -> DemoOutcome:
    if width_px < 16 or height_px < 16:
        raise ValueError("render dimensions must be at least 16 pixels")
    if max_ticks < 1:
        raise ValueError("max_ticks must be at least 1")
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("seeds must be nonempty and unique")
    tracking_world = CameraWorld(str(model_path), width_px, height_px)
    baseline_world = None
    try:
        tracking = evaluate(
            lambda: _components(tracking_world, True),
            seeds,
            max_ticks=max_ticks,
            half_extents_m=tracking_world.hit_half_extents,
        )
        tracking_calls = tracking_world.render_calls
        baseline_world = CameraWorld(str(model_path), width_px, height_px)
        baseline = evaluate(
            lambda: _components(baseline_world, False),
            seeds,
            max_ticks=max_ticks,
            half_extents_m=baseline_world.hit_half_extents,
        )
        baseline_calls = baseline_world.render_calls
    finally:
        tracking_world.close()
        if baseline_world is not None:
            baseline_world.close()
    return DemoOutcome(tracking, baseline, tracking_calls, baseline_calls, compare(tracking, baseline))
