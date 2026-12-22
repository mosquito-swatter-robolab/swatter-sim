from dataclasses import dataclass
from typing import Protocol

Vec3 = tuple[float, float, float]
Mat3 = tuple[Vec3, Vec3, Vec3]


@dataclass(frozen=True)
class MosquitoState:
    tick: int
    pos_world_m: Vec3
    vel_world_mps: Vec3


@dataclass(frozen=True)
class MicEvent:
    tick_acquired: int
    tick_arrived: int
    bearing_world_unit: Vec3
    bearing_sigma_rad: float


@dataclass(frozen=True)
class PixelDetection:
    camera_id: int
    tick_acquired: int
    tick_arrived: int
    u_px: float
    v_px: float


@dataclass(frozen=True)
class CameraCalibration:
    camera_id: int
    pos_world_m: Vec3
    rot_world_from_camera: Mat3
    focal_length_px: tuple[float, float]
    principal_point_px: tuple[float, float]
    width_px: int
    height_px: int


@dataclass(frozen=True)
class TargetEstimate:
    tick: int
    pos_world_m: Vec3
    vel_world_mps: Vec3
    cov_6x6: tuple[tuple[float, ...], ...]


@dataclass(frozen=True)
class SwatterPose:
    tick: int
    center_world_m: Vec3
    rot_world_from_swatter: Mat3


@dataclass(frozen=True)
class AimCommand:
    tick: int
    strike_point_world_m: Vec3
    strike_tick: int


class MosquitoModel(Protocol):
    def reset(self, seed: int) -> MosquitoState: ...
    def step(self) -> MosquitoState: ...


class MicArray(Protocol):
    def sense(self, truth: MosquitoState) -> MicEvent | None: ...


class CameraSelector(Protocol):
    def select(self, event: MicEvent) -> tuple[int, ...]: ...


class CameraRig(Protocol):
    def camera_ids(self) -> tuple[int, ...]: ...
    def calibrations(self) -> tuple[CameraCalibration, ...]: ...
    def set_active(self, camera_ids: tuple[int, ...]) -> None: ...
    def active(self) -> tuple[int, ...]: ...
    def observe(self, truth: MosquitoState) -> tuple[PixelDetection, ...]: ...


class Estimator(Protocol):
    def update(self, tick: int, detections: tuple[PixelDetection, ...]) -> TargetEstimate | None: ...


class AimSource(Protocol):
    def aim(self, estimate: TargetEstimate, swatter: SwatterPose) -> AimCommand | None: ...


class Arm(Protocol):
    def reset(self) -> SwatterPose: ...
    def step(self, command: AimCommand | None) -> SwatterPose: ...


@dataclass(frozen=True)
class Components:
    mosquito: MosquitoModel
    mic: MicArray
    selector: CameraSelector
    rig: CameraRig
    estimator: Estimator
    aim: AimSource
    arm: Arm
