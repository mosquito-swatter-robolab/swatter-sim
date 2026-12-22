import math
from collections.abc import Sequence
from fractions import Fraction

from swatter.constants import TICK_S
from swatter.contracts import (
    AimCommand,
    Arm,
    CameraCalibration,
    Mat3,
    MicEvent,
    MosquitoState,
    PixelDetection,
    SwatterPose,
    TargetEstimate,
    Vec3,
)
from swatter.eval.seeds import stream_rng

IDENTITY: Mat3 = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
ORIGIN: Vec3 = (0.0, 0.0, 0.0)
UP: Vec3 = (0.0, 0.0, 1.0)
X_AXIS: Vec3 = (1.0, 0.0, 0.0)
START_LIMIT_M: float = 100.0
VELOCITY_LIMIT_MPS: float = 10000.0
ESTIMATE_LIMIT_M: float = 1e6


def _vec(values: Sequence[float]) -> Vec3:
    return (float(values[0]), float(values[1]), float(values[2]))


def _within(values: Sequence[float], limit: float) -> bool:
    return all(math.isfinite(value) and abs(value) <= limit for value in values)


def _calibration(camera_id: int, index: int, count: int) -> CameraCalibration:
    angle = 2.0 * math.pi * index / count
    cos_a = math.cos(angle)
    sin_a = math.sin(angle)
    position: Vec3 = (1.5 * cos_a, 1.5 * sin_a, 0.0)
    rotation: Mat3 = ((-sin_a, 0.0, -cos_a), (cos_a, 0.0, -sin_a), (0.0, -1.0, 0.0))
    return CameraCalibration(camera_id, position, rotation, (800.0, 800.0), (320.0, 240.0), 640, 480)


class StraightMosquito:
    def __init__(self, start_world_m: Vec3, velocity_world_mps: Vec3) -> None:
        if not _within(start_world_m, START_LIMIT_M):
            raise ValueError("mosquito start must be finite with every coordinate within 100.0 m")
        if not _within(velocity_world_mps, VELOCITY_LIMIT_MPS):
            raise ValueError("mosquito velocity must be finite with every component within 10000.0 m/s")
        self._start: Vec3 = _vec(start_world_m)
        self._velocity: Vec3 = _vec(velocity_world_mps)
        self._origin: Vec3 = self._start
        self._tick = 0
        self._state = MosquitoState(0, self._start, self._velocity)

    @property
    def state(self) -> MosquitoState:
        return self._state

    def reset(self, seed: int) -> MosquitoState:
        offset = stream_rng(seed, "mosquito.start").uniform(-0.028, 0.028, size=3)
        start = self._start
        self._origin = _vec((start[0] + float(offset[0]), start[1] + float(offset[1]), start[2] + float(offset[2])))
        self._tick = 0
        self._state = MosquitoState(0, self._origin, self._velocity)
        return self._state

    def step(self) -> MosquitoState:
        self._tick += 1
        origin = self._origin
        velocity = self._velocity
        tick = self._tick
        position = _vec(
            (
                origin[0] + velocity[0] * TICK_S * tick,
                origin[1] + velocity[1] * TICK_S * tick,
                origin[2] + velocity[2] * TICK_S * tick,
            )
        )
        self._state = MosquitoState(tick, position, velocity)
        return self._state


class ScriptedMosquito:
    def __init__(self, positions_world_m: Sequence[Vec3]) -> None:
        self._positions: tuple[Vec3, ...] = tuple(_vec(position) for position in positions_world_m)
        self._tick = 0
        self._state = MosquitoState(0, self._positions[0], ORIGIN)

    @property
    def state(self) -> MosquitoState:
        return self._state

    def _at(self, tick: int) -> Vec3:
        return self._positions[min(tick, len(self._positions) - 1)]

    def reset(self, seed: int) -> MosquitoState:
        self._tick = 0
        self._state = MosquitoState(0, self._at(0), ORIGIN)
        return self._state

    def step(self) -> MosquitoState:
        self._tick += 1
        self._state = MosquitoState(self._tick, self._at(self._tick), ORIGIN)
        return self._state


class PerfectMic:
    def __init__(self, range_m: float) -> None:
        self._range_m = range_m

    def sense(self, truth: MosquitoState) -> MicEvent | None:
        x, y, z = truth.pos_world_m
        if sum(Fraction(value) ** 2 for value in truth.pos_world_m) >= Fraction(self._range_m) ** 2:
            return None
        if x == 0.0 and y == 0.0 and z == 0.0:
            bearing = UP
        else:
            largest = max(abs(x), abs(y), abs(z))
            sx = x / largest
            sy = y / largest
            sz = z / largest
            norm = math.hypot(sx, sy, sz)
            bearing = _vec((sx / norm, sy / norm, sz / norm))
        return MicEvent(truth.tick, truth.tick, bearing, 0.0)


class SilentMic:
    def sense(self, truth: MosquitoState) -> MicEvent | None:
        return None


class AlwaysFalseMic:
    def __init__(self, period_ticks: int) -> None:
        self._period_ticks = period_ticks
        self._calls = 0

    def sense(self, truth: MosquitoState) -> MicEvent | None:
        self._calls += 1
        if (self._calls - 1) % self._period_ticks != 0:
            return None
        return MicEvent(truth.tick, truth.tick, X_AXIS, 0.0)


class AllCamerasSelector:
    def __init__(self, camera_ids: tuple[int, ...]) -> None:
        self._camera_ids = tuple(camera_ids)

    def select(self, event: MicEvent) -> tuple[int, ...]:
        return self._camera_ids


class FixedRig:
    def __init__(self, camera_ids: tuple[int, ...]) -> None:
        self._camera_ids = tuple(camera_ids)
        self._active: tuple[int, ...] = ()

    def camera_ids(self) -> tuple[int, ...]:
        return self._camera_ids

    def calibrations(self) -> tuple[CameraCalibration, ...]:
        count = len(self._camera_ids)
        return tuple(_calibration(camera_id, index, count) for index, camera_id in enumerate(self._camera_ids))

    def set_active(self, camera_ids: tuple[int, ...]) -> None:
        for camera_id in camera_ids:
            if camera_id not in self._camera_ids:
                raise ValueError(f"camera {camera_id} is not in this rig")
        self._active = tuple(camera_ids)

    def active(self) -> tuple[int, ...]:
        return self._active

    def observe(self, truth: MosquitoState) -> tuple[PixelDetection, ...]:
        return tuple(PixelDetection(camera_id, truth.tick, truth.tick, 0.0, 0.0) for camera_id in self._active)


class AlwaysOnRig(FixedRig):
    def __init__(self, camera_ids: tuple[int, ...]) -> None:
        super().__init__(camera_ids)
        self._active = self._camera_ids

    def set_active(self, camera_ids: tuple[int, ...]) -> None:
        pass


class TruthEstimator:
    def __init__(self, mosquito: StraightMosquito | ScriptedMosquito) -> None:
        self._mosquito = mosquito

    def update(self, tick: int, detections: tuple[PixelDetection, ...]) -> TargetEstimate | None:
        if len(detections) < 2:
            return None
        state = self._mosquito.state
        covariance = tuple(tuple(0.0 for _ in range(6)) for _ in range(6))
        return TargetEstimate(tick, state.pos_world_m, state.vel_world_mps, covariance)


class LeadAim:
    def __init__(self, lead_ticks: int = 10) -> None:
        self._lead_ticks = lead_ticks

    def aim(self, estimate: TargetEstimate, swatter: SwatterPose) -> AimCommand | None:
        if not _within(estimate.pos_world_m, ESTIMATE_LIMIT_M) or not _within(estimate.vel_world_mps, VELOCITY_LIMIT_MPS):
            raise ValueError("estimate position must be finite within 1e6 m and velocity finite within 10000.0 m/s")
        position = estimate.pos_world_m
        velocity = estimate.vel_world_mps
        lead = self._lead_ticks
        strike = _vec(
            (
                position[0] + velocity[0] * TICK_S * lead,
                position[1] + velocity[1] * TICK_S * lead,
                position[2] + velocity[2] * TICK_S * lead,
            )
        )
        return AimCommand(estimate.tick, strike, estimate.tick + lead)


class NullAim:
    def aim(self, estimate: TargetEstimate, swatter: SwatterPose) -> AimCommand | None:
        return None


class TeleportArm:
    def __init__(self, start_pose: SwatterPose) -> None:
        self._start = start_pose
        self._centre: Vec3 = start_pose.center_world_m
        self._held: AimCommand | None = None
        self._tick = 0

    def _pose(self) -> SwatterPose:
        return SwatterPose(self._tick, self._centre, self._start.rot_world_from_swatter)

    def reset(self) -> SwatterPose:
        self._tick = 0
        self._centre = self._start.center_world_m
        self._held = None
        return self._pose()

    def step(self, command: AimCommand | None) -> SwatterPose:
        self._tick += 1
        tick = self._tick
        if self._held is None and command is not None and command.strike_tick >= tick:
            self._held = command
        if self._held is not None and self._held.strike_tick == tick:
            self._centre = self._held.strike_point_world_m
            self._held = None
        return self._pose()


class ScriptedArm:
    def __init__(self, centers_world_m: Sequence[Vec3]) -> None:
        self._centers: tuple[Vec3, ...] = tuple(_vec(center) for center in centers_world_m)
        self._tick = 0

    def _pose(self) -> SwatterPose:
        return SwatterPose(self._tick, self._centers[min(self._tick, len(self._centers) - 1)], IDENTITY)

    def reset(self) -> SwatterPose:
        self._tick = 0
        return self._pose()

    def step(self, command: AimCommand | None) -> SwatterPose:
        self._tick += 1
        return self._pose()


class RecordingArm:
    def __init__(self, inner: Arm) -> None:
        self._inner = inner
        self.commands: list[AimCommand | None] = []

    def reset(self) -> SwatterPose:
        self.commands.clear()
        return self._inner.reset()

    def step(self, command: AimCommand | None) -> SwatterPose:
        self.commands.append(command)
        return self._inner.step(command)
