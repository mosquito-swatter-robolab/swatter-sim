from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from numpy.random import Generator

from swatter.eval.seeds import stream_rng
from swatter.sim.bindings import MjData, MjSpec, mj_forward, mj_jacSite, mj_step, mjtGeom, mujoco

ASSET_DIR = Path(__file__).resolve().parents[1] / "assets" / "menagerie_ur10e"
UR10E_XML = ASSET_DIR / "ur10e.xml"
ROOM_SIZE_M = (4.0, 4.0, 2.7)
BED_CENTER_XYZ_M = (0.0, -0.25, 0.30)
BED_SIZE_M = (1.35, 1.90, 0.30)
PILLOW_CENTER_XYZ_M = (0.0, -0.86, 0.62)
PROTECTED_CENTER_XYZ_M = (0.0, -0.31, 0.79)
PROTECTED_HALF_SIZE_M = (0.58, 0.93, 0.45)
TRAP_CENTER_XYZ_M = (0.0, 1.30, 1.0)
TRAP_CAPTURE_RADIUS_M = 0.22
TARGET_RADIUS_M = 0.0015
RACKET_FACE_RADIUS_M = 0.09
RACKET_FACE_THICKNESS_M = 0.002
RACKET_HANDLE_LENGTH_M = 0.20
RACKET_RIM_RADIUS_M = RACKET_FACE_RADIUS_M + 0.014
RACKET_FACE_OFFSET_Y_M = RACKET_HANDLE_LENGTH_M + RACKET_RIM_RADIUS_M - 0.004
AMBIENT_LUX = 0.08
TRAP_LAMP_CANDELA = 2.5
LURE_STRENGTH = {"no_device": 0.0, "robot": 0.0, "trap_weak": 0.15, "trap_medium": 0.35, "trap_strong": 0.65}
NIR_LED_WAVELENGTH_NM = 850
CAMERA_POSITIONS_XYZ_M = ((-1.8, -2.0, 2.15), (1.8, -2.0, 2.15))
CAMERA_CADENCE_TICKS = 5
CAMERA_FOVY_DEG = 120.0
ARM_BASE_Z_M = 0.65
DEFAULT_MAX_TICKS = 500
TICK_S = 0.01
MENAGERIE_COMMIT = "370c43965323c0944b433b202aac5058b5f907a9"
HOME_Q = np.array((-math.pi / 2, -math.pi / 2, math.pi / 2, -math.pi / 2, -math.pi / 2, 0.0))
JOINT_NAMES = ("shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint", "wrist_1_joint", "wrist_2_joint", "wrist_3_joint")
UR10E_JOINT_SPEED_LIMIT_RAD_S = np.deg2rad(np.array((120.0, 120.0, 180.0, 180.0, 180.0, 180.0)))
PHYSICAL_DEFAULT_ACCELERATION_LIMIT_DEG_S2 = 360.0
PHYSICAL_DEFAULT_SENSOR_DELAY_S = 0.05
PHYSICAL_DEFAULT_SENSOR_DROP_PROBABILITY = 0.10
PHYSICAL_DEFAULT_FACE_SPEED_LIMIT_M_S = 1.0
PHYSICAL_MAX_ARRIVAL_TIME_S = 0.8
PHYSICAL_APPROACH_ARRIVAL_MAX_TIME_S = 1.3
WEST_INTERCEPT_CLEARANCE_M = 0.16
PHYSICAL_CHASE_LOOKAHEAD_S = 0.12
PHYSICAL_LIMIT_TOLERANCE = 1e-5
PHYSICAL_PLANNING_POSITION_TOLERANCE_M = 0.08
PHYSICAL_FACE_REFERENCE_SPEED_M_S = 0.70
ARM_PREFIXES_2 = ("left_", "right_")
ARM_PREFIXES_4 = ("left_", "right_", "pillow_", "overhead_")
FOUR_ARM_MOUNTS = {"pillow_": (0.0, -1.70, ARM_BASE_Z_M), "overhead_": (0.95, -0.30, 1.65)}
REVISED_PILLOW_MOUNT = (0.80, -1.67, ARM_BASE_Z_M)
REVISED_PILLOW_YAW = math.pi / 2
REVISED_PILLOW_HOME_Q = np.array((-2.05802, -1.60263, 1.59390, -1.57288, -1.56366, 1.08148))
STAGED_WEST_MOUNT = (-1.42, -0.45, ARM_BASE_Z_M)
STAGED_WEST_HOME_Q = np.array((0.65654, -1.98331, 2.19131, -0.83317, -1.01398, -1.20568))
PILLOW_CLEARANCE_MARGIN_M = 0.05
PILLOW_GATE_Y_M = PROTECTED_CENTER_XYZ_M[1] - PROTECTED_HALF_SIZE_M[1] - 0.12
PILLOW_LOOKAHEAD_S = 1.3


def _look_at(position: tuple[float, float, float] | np.ndarray, target: tuple[float, float, float] | np.ndarray) -> np.ndarray:
    eye = np.asarray(position, dtype=float)
    forward = np.asarray(target, dtype=float) - eye
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, np.array((0.0, 0.0, 1.0)))
    right /= np.linalg.norm(right)
    up = np.cross(-forward, right)
    rotation = np.stack((right, up, -forward), axis=1)
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, rotation.reshape(-1))
    return quat


def _arm_root(spec: Any, prefix: str, x: float, y: float, yaw: float, base_z: float = ARM_BASE_Z_M) -> None:
    frame = spec.worldbody.add_frame(name=f"{prefix}mount", pos=[x, y, base_z], quat=[math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)])
    arm = MjSpec.from_file(str(UR10E_XML))
    spec.attach(arm, prefix=prefix, frame=frame)


def build_bedroom_scene(arm_count: int = 2, pillow_layout: str = "original", west_layout: str = "original") -> tuple[Any, Any]:
    if arm_count not in (2, 4):
        raise ValueError("arm_count must be 2 or 4")
    if pillow_layout not in ("original", "revised", "clearance"):
        raise ValueError("pillow_layout must be 'original', 'revised', or 'clearance'")
    if west_layout not in ("original", "staged"):
        raise ValueError("west_layout must be 'original' or 'staged'")
    if west_layout == "staged" and arm_count != 4:
        raise ValueError("west_layout='staged' requires arm_count=4")
    if pillow_layout in ("revised", "clearance") and arm_count != 4:
        raise ValueError(f"pillow_layout={pillow_layout!r} requires arm_count=4")
    arm_prefixes = ARM_PREFIXES_2 if arm_count == 2 else ARM_PREFIXES_4
    spec = MjSpec()
    spec.option.timestep = TICK_S
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.add_material(name="bedroom_floor_mat", rgba=[0.10, 0.10, 0.13, 1.0])
    spec.add_material(name="bedroom_bed_mat", rgba=[0.18, 0.22, 0.30, 1.0])
    spec.add_material(name="bedroom_pillow_mat", rgba=[0.46, 0.49, 0.53, 1.0])
    spec.add_material(name="protected_zone_mat", rgba=[0.9, 0.1, 0.1, 0.16])
    spec.add_material(name="uv_trap_mat", rgba=[0.55, 0.18, 0.9, 1.0])
    spec.add_material(name="racket_handle_mat", rgba=[0.22, 0.25, 0.28, 1.0])
    spec.add_material(name="racket_rim_mat", rgba=[0.82, 0.78, 0.52, 1.0])
    spec.add_material(name="racket_mesh_mat", rgba=[0.35, 0.78, 0.86, 0.62])
    target_mat = spec.add_material(name="bedroom_target_mat", rgba=[0.30, 0.95, 0.62, 1.0])
    target_mat.emission = 0.0
    spec.worldbody.add_geom(name="room_floor", type=mjtGeom.mjGEOM_PLANE, size=[2.0, 2.0, 0.1], pos=[0.0, 0.0, 0.0], material="bedroom_floor_mat")
    spec.worldbody.add_geom(name="bed", type=mjtGeom.mjGEOM_BOX, size=[BED_SIZE_M[0] / 2, BED_SIZE_M[1] / 2, BED_SIZE_M[2] / 2], pos=BED_CENTER_XYZ_M, material="bedroom_bed_mat")
    spec.worldbody.add_geom(name="pillow", type=mjtGeom.mjGEOM_BOX, size=[0.42, 0.24, 0.12], pos=PILLOW_CENTER_XYZ_M, material="bedroom_pillow_mat")
    spec.worldbody.add_geom(name="human_surrogate", type=mjtGeom.mjGEOM_ELLIPSOID, size=[0.30, 0.62, 0.25], pos=[0.0, -0.15, 0.80], rgba=[0.44, 0.38, 0.34, 1.0])
    spec.worldbody.add_geom(name="protected_zone", type=mjtGeom.mjGEOM_BOX, size=list(PROTECTED_HALF_SIZE_M), pos=PROTECTED_CENTER_XYZ_M, material="protected_zone_mat", contype=1, conaffinity=1, group=4)
    spec.worldbody.add_geom(name="uv_trap_housing", type=mjtGeom.mjGEOM_CYLINDER, size=[0.12, 0.28, 0.0], pos=TRAP_CENTER_XYZ_M, material="uv_trap_mat", contype=0, conaffinity=0)
    spec.worldbody.add_geom(name="uv_trap_funnel", type=mjtGeom.mjGEOM_CYLINDER, size=[TRAP_CAPTURE_RADIUS_M, 0.045, 0.0], pos=[0.0, 1.30, 0.68], rgba=[0.63, 0.35, 0.9, 0.35], contype=0, conaffinity=0)
    left_mount = STAGED_WEST_MOUNT if west_layout == "staged" else (-0.88, -1.75, ARM_BASE_Z_M)
    for prefix, x, y in (("left", left_mount[0], left_mount[1]), ("right", 0.88, 1.75)):
        spec.worldbody.add_geom(name=f"{prefix}_arm_pedestal", type=mjtGeom.mjGEOM_CYLINDER, size=[0.17, ARM_BASE_Z_M / 2, 0.0], pos=[x, y, ARM_BASE_Z_M / 2], rgba=[0.12, 0.12, 0.14, 1.0])
    _arm_root(spec, "left_", left_mount[0], left_mount[1], math.pi / 2)
    _arm_root(spec, "right_", 0.88, 1.75, -math.pi / 2)
    if arm_count == 4:
        for prefix, (x, y, base_z) in FOUR_ARM_MOUNTS.items():
            if prefix == "pillow_" and pillow_layout in ("revised", "clearance"):
                x, y, base_z = REVISED_PILLOW_MOUNT
            spec.worldbody.add_geom(name=f"{prefix.rstrip('_')}_arm_pedestal", type=mjtGeom.mjGEOM_CYLINDER, size=[0.17, base_z / 2, 0.0], pos=[x, y, base_z / 2], rgba=[0.12, 0.12, 0.14, 1.0])
            yaw = REVISED_PILLOW_YAW if prefix == "pillow_" and pillow_layout in ("revised", "clearance") else math.pi / 2
            _arm_root(spec, prefix, x, y, yaw, base_z)
    for prefix in arm_prefixes:
        wrist = spec.body(f"{prefix}wrist_3_link")
        racket = wrist.add_body(name=f"{prefix}racket", pos=[0.0, 0.10, 0.0])
        racket.add_geom(name=f"{prefix}racket_handle_geom", type=mjtGeom.mjGEOM_CAPSULE, fromto=[0.0, 0.0, 0.0, 0.0, RACKET_HANDLE_LENGTH_M, 0.0], size=[0.012, 0.0, 0.0], rgba=[0.22, 0.25, 0.28, 1.0], contype=1, conaffinity=1)
        face = racket.add_body(name=f"{prefix}racket_face", pos=[0.0, RACKET_FACE_OFFSET_Y_M, 0.0])
        face.add_geom(name=f"{prefix}racket_face_geom", type=mjtGeom.mjGEOM_CYLINDER, size=[RACKET_FACE_RADIUS_M, RACKET_FACE_THICKNESS_M / 2, 0.0], material="racket_mesh_mat", contype=1, conaffinity=1, group=1)
        face.add_site(name=f"{prefix}racket_face_site", size=[0.006, 0.0, 0.0], group=1)
        face.add_site(name=f"{prefix}tool_site", size=[0.006, 0.0, 0.0], group=1)
        rim_segments = 48
        for index in range(rim_segments):
            angle0 = math.tau * index / rim_segments
            angle1 = math.tau * (index + 1) / rim_segments
            fromto = [
                RACKET_RIM_RADIUS_M * math.cos(angle0),
                RACKET_RIM_RADIUS_M * math.sin(angle0),
                0.0,
                RACKET_RIM_RADIUS_M * math.cos(angle1),
                RACKET_RIM_RADIUS_M * math.sin(angle1),
                0.0,
            ]
            face.add_geom(name=f"{prefix}racket_rim_{index}", type=mjtGeom.mjGEOM_CAPSULE, fromto=fromto, size=[0.006, 0.0, 0.0], material="racket_rim_mat", contype=1, conaffinity=1, group=1)
        grid_radius = RACKET_FACE_RADIUS_M * 0.97
        for index in range(8):
            angle = math.tau * index / 8
            wire = [
                -grid_radius * math.cos(angle),
                -grid_radius * math.sin(angle),
                RACKET_FACE_THICKNESS_M / 2,
                grid_radius * math.cos(angle),
                grid_radius * math.sin(angle),
                RACKET_FACE_THICKNESS_M / 2,
            ]
            face.add_geom(name=f"{prefix}racket_mesh_spoke_{index}", type=mjtGeom.mjGEOM_CAPSULE, fromto=wire, size=[0.0012, 0.0, 0.0], material="racket_mesh_mat", contype=1, conaffinity=1, group=1)
        for circle_index, circle_radius in enumerate((0.03, 0.06)):
            for index in range(rim_segments):
                angle0 = math.tau * index / rim_segments
                angle1 = math.tau * (index + 1) / rim_segments
                wire = [
                    circle_radius * math.cos(angle0),
                    circle_radius * math.sin(angle0),
                    RACKET_FACE_THICKNESS_M / 2,
                    circle_radius * math.cos(angle1),
                    circle_radius * math.sin(angle1),
                    RACKET_FACE_THICKNESS_M / 2,
                ]
                face.add_geom(name=f"{prefix}racket_mesh_ring_{circle_index}_{index}", type=mjtGeom.mjGEOM_CAPSULE, fromto=wire, size=[0.0012, 0.0, 0.0], material="racket_mesh_mat", contype=1, conaffinity=1, group=1)
    target = spec.worldbody.add_body(name="mosquito", pos=[0.0, 1.55, 1.20], mocap=True)
    target.add_geom(name="mosquito_geom", type=mjtGeom.mjGEOM_SPHERE, size=[TARGET_RADIUS_M, 0.0, 0.0], material="bedroom_target_mat", contype=0, conaffinity=0)
    for index, position in enumerate(CAMERA_POSITIONS_XYZ_M):
        camera = spec.worldbody.add_camera(name=f"nir_camera_{index}", pos=list(position), fovy=CAMERA_FOVY_DEG)
        camera.quat = _look_at(position, (0.0, 0.1, 0.95))
        spec.worldbody.add_site(name=f"diffuse_nir_led_{index}", pos=list(position), size=[0.035, 0.0, 0.0], rgba=[0.0, 0.0, 0.0, 0.0], group=4)
    model = spec.compile()
    model.vis.global_.offwidth = 640
    model.vis.global_.offheight = 480
    data = mujoco.MjData(model)
    for prefix in arm_prefixes:
        for index, joint_name in enumerate(JOINT_NAMES):
            qvalue = STAGED_WEST_HOME_Q[index] if prefix == "left_" and west_layout == "staged" else REVISED_PILLOW_HOME_Q[index] if prefix == "pillow_" and pillow_layout in ("revised", "clearance") else HOME_Q[index]
            data.joint(f"{prefix}{joint_name}").qpos[0] = qvalue
            data.actuator(f"{prefix}{joint_name.removesuffix('_joint')}").ctrl[0] = qvalue
    mj_forward(model, data)
    return model, data


def _unit(value: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(value))
    return value / norm if norm > 1e-12 else value


def _stereo_estimate(position: np.ndarray, rng: Generator, model: Any | None = None, data: Any | None = None) -> np.ndarray | None:
    origins = [np.asarray(value, dtype=float) for value in CAMERA_POSITIONS_XYZ_M]
    rays = []
    for origin in origins:
        rotation = np.zeros((3, 3))
        quat = _look_at(origin, (0.0, 0.1, 0.95))
        mujoco.mju_quat2Mat(rotation.reshape(-1), quat)
        local = rotation.T @ (position - origin)
        depth = -float(local[2])
        if depth <= 0.01:
            return None
        focal = 240.0 / math.tan(math.radians(CAMERA_FOVY_DEG) / 2)
        pixel_x = focal * local[0] / -local[2] + rng.normal(0.0, 0.45)
        pixel_y = focal * local[1] / -local[2] + rng.normal(0.0, 0.45)
        half_fov = math.tan(math.radians(CAMERA_FOVY_DEG) / 2)
        if abs(pixel_x / focal) > half_fov or abs(pixel_y / focal) > half_fov:
            return None
        if model is not None and data is not None:
            target_ray = _unit(position - origin)
            nearest_geom = np.zeros(1, dtype=np.int32)
            visible_geom_groups = np.ones(6, dtype=np.uint8)
            visible_geom_groups[4] = 0
            target_distance = float(np.linalg.norm(position - origin))
            obstruction = mujoco.mj_ray(model, data, origin, target_ray, visible_geom_groups, True, model.body("mosquito").id, nearest_geom)
            if 0.0 <= obstruction < target_distance - TARGET_RADIUS_M:
                return None
        ray = _unit(rotation @ _unit(np.array((pixel_x / focal, pixel_y / focal, -1.0))))
        rays.append(ray)
    identity = np.eye(3)
    matrix = sum(identity - np.outer(ray, ray) for ray in rays)
    vector = sum((identity - np.outer(ray, ray)) @ origin for ray, origin in zip(rays, origins, strict=True))
    try:
        return np.linalg.solve(matrix, vector)
    except np.linalg.LinAlgError:
        return None


def _intrusion_geom_ids(model: Any, prefix: str) -> set[int]:
    base_id = model.body(f"{prefix}base").id
    result = set()
    for geom_id in range(model.ngeom):
        body_id = int(model.geom_bodyid[geom_id])
        current = body_id
        while current > 0:
            if current == base_id:
                result.add(geom_id)
                break
            current = int(model.body_parentid[current])
    return result


def _in_contact(data: Any, arm_geom_ids: set[int], protected_geom_id: int) -> bool:
    for index in range(data.ncon):
        contact = data.contact[index]
        if protected_geom_id in (contact.geom1, contact.geom2) and ({contact.geom1, contact.geom2} & arm_geom_ids):
            return True
    return False


def _inter_arm_contact(data: Any, arm_geom_by_prefix: dict[str, set[int]]) -> bool:
    geom_owner = {geom_id: prefix for prefix, geom_ids in arm_geom_by_prefix.items() for geom_id in geom_ids}
    for index in range(data.ncon):
        contact = data.contact[index]
        owner1 = geom_owner.get(int(contact.geom1))
        owner2 = geom_owner.get(int(contact.geom2))
        if owner1 is not None and owner2 is not None and owner1 != owner2:
            return True
    return False


def _arm_self_contact(data: Any, arm_geom_by_prefix: dict[str, set[int]]) -> bool:
    geom_owner = {geom_id: prefix for prefix, geom_ids in arm_geom_by_prefix.items() for geom_id in geom_ids}
    for index in range(data.ncon):
        contact = data.contact[index]
        owner1 = geom_owner.get(int(contact.geom1))
        owner2 = geom_owner.get(int(contact.geom2))
        if owner1 is not None and owner1 == owner2 and contact.geom1 != contact.geom2:
            return True
    return False


def _arm_joint_path_self_contact_free(
    model: Any,
    data: Any,
    prefix: str,
    goal_q: np.ndarray,
    arm_geom_by_prefix: dict[str, set[int]],
    current_qvel: np.ndarray,
    acceleration_limit: np.ndarray,
    dt: float,
) -> bool:
    prediction = MjData(model)
    mujoco.mj_copyData(prediction, model, data)
    qadr = [int(model.jnt_qposadr[model.joint(f"{prefix}{name}").id]) for name in JOINT_NAMES]
    ranges = np.asarray([model.jnt_range[model.joint(f"{prefix}{name}").id] for name in JOINT_NAMES])
    limited = np.asarray([model.jnt_limited[model.joint(f"{prefix}{name}").id] for name in JOINT_NAMES], dtype=bool)
    q = prediction.qpos[qadr].copy()
    qvel = current_qvel.copy()
    for _ in range(max(1, math.ceil(5.0 / dt))):
        next_q = _joint_reference_step(
            q,
            qvel,
            goal_q,
            UR10E_JOINT_SPEED_LIMIT_RAD_S,
            acceleration_limit,
            dt,
            ranges,
            limited,
        )
        qvel = (next_q - q) / dt
        q = next_q
        prediction.qpos[qadr] = q
        mj_forward(model, prediction)
        if _arm_self_contact(prediction, arm_geom_by_prefix):
            return False
        if np.all(np.abs(goal_q - q) <= 1e-4) and np.all(np.abs(qvel) <= 1e-3):
            break
    return True


def _command_keeps_arms_clear(model: Any, data: Any, arm_geom_ids: set[int], protected_geom_id: int, horizon_ticks: int = 8) -> bool:
    prediction = MjData(model)
    mujoco.mj_copyData(prediction, model, data)
    for _ in range(horizon_ticks):
        mj_step(model, prediction)
        if _in_contact(prediction, arm_geom_ids, protected_geom_id):
            return False
    return True


def _command_keeps_arm_set_safe(
    model: Any,
    data: Any,
    arm_geom_ids: set[int],
    protected_geom_id: int,
    arm_geom_by_prefix: dict[str, set[int]],
    horizon_ticks: int = 8,
) -> bool:
    prediction = MjData(model)
    mujoco.mj_copyData(prediction, model, data)
    for _ in range(horizon_ticks):
        mj_step(model, prediction)
        if _in_contact(prediction, arm_geom_ids, protected_geom_id) or _inter_arm_contact(prediction, arm_geom_by_prefix):
            return False
    return True


def _minimum_protected_clearance_m(model: Any, data: Any, arm_geom_ids: set[int], protected_geom_id: int) -> float:
    witness = np.empty(6, dtype=float)
    return min(
        (float(mujoco.mj_geomDistance(model, data, geom_id, protected_geom_id, 10.0, witness)) for geom_id in arm_geom_ids),
        default=math.inf,
    )


def _command_keeps_clearance(
    model: Any,
    data: Any,
    arm_geom_ids: set[int],
    clearance_geom_ids: set[int],
    protected_geom_id: int,
    arm_geom_by_prefix: dict[str, set[int]],
    clearance_margin_m: float,
    horizon_ticks: int,
) -> tuple[bool, float]:
    prediction = MjData(model)
    mujoco.mj_copyData(prediction, model, data)
    minimum = math.inf
    for _ in range(horizon_ticks):
        mj_step(model, prediction)
        minimum = min(minimum, _minimum_protected_clearance_m(model, prediction, clearance_geom_ids, protected_geom_id))
        if minimum < clearance_margin_m or _in_contact(prediction, arm_geom_ids, protected_geom_id) or _inter_arm_contact(prediction, arm_geom_by_prefix):
            return False, minimum
    return True, minimum


def _pillow_gate_goal(position: np.ndarray, velocity: np.ndarray, forecast_s: float) -> np.ndarray:
    predicted = position + velocity * forecast_s
    minimum = np.asarray(PROTECTED_CENTER_XYZ_M) - np.asarray(PROTECTED_HALF_SIZE_M)
    maximum = np.asarray(PROTECTED_CENTER_XYZ_M) + np.asarray(PROTECTED_HALF_SIZE_M)
    return np.array((
        float(np.clip(predicted[0], minimum[0] - 0.30, maximum[0] + 0.30)),
        PILLOW_GATE_Y_M,
        float(np.clip(predicted[2], TARGET_RADIUS_M, ROOM_SIZE_M[2] - TARGET_RADIUS_M)),
    ))


def _choose_pillow_gate_candidate(
    model: Any,
    data: Any,
    owners: Sequence[str],
    position: np.ndarray,
    velocity: np.ndarray,
    max_arrival_s: float,
    forecast_s: float,
    arm_geom_ids: set[int],
    clearance_geom_ids: set[int],
    protected_geom_id: int,
    arm_geom_by_prefix: dict[str, set[int]],
    acceleration_limit_rad_s2: float,
) -> tuple[str, np.ndarray, np.ndarray, float] | None:
    target_goal = _pillow_gate_goal(position, velocity, forecast_s)
    candidates: list[tuple[float, int, str, np.ndarray]] = []
    for preference, prefix in enumerate(owners):
        joint_ids = [model.joint(f"{prefix}{name}").id for name in JOINT_NAMES]
        qadr = [int(model.jnt_qposadr[joint_id]) for joint_id in joint_ids]
        dofadr = [int(model.jnt_dofadr[joint_id]) for joint_id in joint_ids]
        current_q = data.qpos[qadr].copy()
        current_qvel = data.qvel[dofadr].copy()
        goal_q = _solve_arm_joint_goal(model, data, prefix, target_goal)
        data.qpos[qadr] = goal_q
        mj_forward(model, data)
        face = data.site(model.site(f"{prefix}racket_face_site").id).xpos.copy()
        endpoint_safe = (
            float(np.linalg.norm(face - target_goal)) <= PHYSICAL_PLANNING_POSITION_TOLERANCE_M
            and _minimum_protected_clearance_m(model, data, clearance_geom_ids, protected_geom_id) >= PILLOW_CLEARANCE_MARGIN_M
            and not _in_contact(data, arm_geom_ids, protected_geom_id)
            and not _inter_arm_contact(data, arm_geom_by_prefix)
        )
        data.qpos[qadr] = current_q
        mj_forward(model, data)
        if not endpoint_safe:
            continue
        required_s = _joint_travel_time_s(
            current_q,
            current_qvel,
            goal_q,
            UR10E_JOINT_SPEED_LIMIT_RAD_S,
            np.full(6, acceleration_limit_rad_s2),
        )
        if required_s <= max_arrival_s:
            candidates.append((required_s, preference, prefix, goal_q))
    if not candidates:
        return None
    required_s, _, prefix, goal_q = min(candidates, key=lambda candidate: (candidate[0], candidate[1]))
    return prefix, goal_q, target_goal, required_s


def _hold_arm_commands(model: Any, data: Any) -> None:
    for prefix in ("left_", "right_"):
        for joint_name in JOINT_NAMES:
            joint_id = model.joint(f"{prefix}{joint_name}").id
            qpos = int(model.jnt_qposadr[joint_id])
            actuator = model.actuator(f"{prefix}{joint_name.removesuffix('_joint')}").id
            data.ctrl[actuator] = data.qpos[qpos]


def _segment_distance(a0: np.ndarray, a1: np.ndarray, b0: np.ndarray, b1: np.ndarray) -> float:
    relative_start = a0 - b0
    relative_step = (a1 - a0) - (b1 - b0)
    denominator = float(relative_step @ relative_step)
    fraction = 0.0 if denominator < 1e-12 else min(1.0, max(0.0, -float(relative_start @ relative_step) / denominator))
    return float(np.linalg.norm(relative_start + fraction * relative_step))


def _solve_arm_joint_goal(model: Any, data: Any, prefix: str, goal: np.ndarray) -> np.ndarray:
    site = model.site(f"{prefix}racket_face_site")
    joint_ids = [model.joint(f"{prefix}{joint_name}").id for joint_name in JOINT_NAMES]
    qadr = [int(model.jnt_qposadr[joint_id]) for joint_id in joint_ids]
    dofadr = [int(model.jnt_dofadr[joint_id]) for joint_id in joint_ids]
    original = data.qpos[qadr].copy()
    solution = original.copy()
    for _ in range(18):
        data.qpos[qadr] = solution
        mj_forward(model, data)
        error = goal - data.site(site.id).xpos.copy()
        if float(np.linalg.norm(error)) < 0.025:
            break
        jacobian_position = np.zeros((3, model.nv))
        jacobian_rotation = np.zeros((3, model.nv))
        mj_jacSite(model, data, jacobian_position, jacobian_rotation, site.id)
        jac = jacobian_position[:, dofadr]
        delta = jac.T @ np.linalg.solve(jac @ jac.T + 0.025**2 * np.eye(3), error)
        base_error = float(np.linalg.norm(error))
        best = solution
        best_error = base_error
        for scale in (1.0, 0.5, 0.25, 0.125):
            candidate = solution + np.clip(delta * scale, -0.35, 0.35)
            for index, joint_id in enumerate(joint_ids):
                if model.jnt_limited[joint_id]:
                    candidate[index] = np.clip(candidate[index], model.jnt_range[joint_id, 0], model.jnt_range[joint_id, 1])
            data.qpos[qadr] = candidate
            mj_forward(model, data)
            candidate_error = float(np.linalg.norm(goal - data.site(site.id).xpos))
            if candidate_error < best_error:
                best = candidate.copy()
                best_error = candidate_error
                break
        solution = best
        if best_error >= base_error:
            break
    data.qpos[qadr] = original
    mj_forward(model, data)
    return np.asarray(solution)


def _joint_travel_time_s(
    current_q: np.ndarray,
    current_qvel: np.ndarray,
    goal_q: np.ndarray,
    speed_limit: np.ndarray,
    acceleration_limit: np.ndarray,
) -> float:
    times = []
    for index, distance_signed in enumerate(goal_q - current_q):
        distance = abs(float(distance_signed))
        speed = float(speed_limit[index])
        acceleration = float(acceleration_limit[index])
        if distance <= 1e-9:
            times.append(abs(float(current_qvel[index])) / acceleration)
            continue
        direction = 1.0 if distance_signed >= 0.0 else -1.0
        velocity_toward_goal = direction * float(current_qvel[index])
        extra_time = 0.0
        if velocity_toward_goal < 0.0:
            away_speed = -velocity_toward_goal
            extra_time = away_speed / acceleration
            distance += away_speed**2 / (2.0 * acceleration)
            velocity_toward_goal = 0.0
        elif velocity_toward_goal > 0.0 and distance < velocity_toward_goal**2 / (2.0 * acceleration):
            overshoot = velocity_toward_goal**2 / (2.0 * acceleration) - distance
            stop_time = velocity_toward_goal / acceleration
            return_time = 2.0 * math.sqrt(overshoot / acceleration)
            times.append(extra_time + stop_time + return_time)
            continue
        initial_speed = min(velocity_toward_goal, speed)
        accel_distance = max(0.0, (speed**2 - initial_speed**2) / (2.0 * acceleration))
        decel_distance = speed**2 / (2.0 * acceleration)
        if distance >= accel_distance + decel_distance:
            time_to_speed = max(0.0, speed - initial_speed) / acceleration
            cruise_time = (distance - accel_distance - decel_distance) / speed
            decel_time = speed / acceleration
            times.append(extra_time + time_to_speed + cruise_time + decel_time)
        else:
            peak_speed = math.sqrt(max(0.0, acceleration * distance + initial_speed**2 / 2.0))
            time_up = max(0.0, peak_speed - initial_speed) / acceleration
            time_down = peak_speed / acceleration
            times.append(extra_time + time_up + time_down)
    return max(times, default=0.0)


def _joint_reference_step(
    qpos: np.ndarray,
    qvel: np.ndarray,
    goal: np.ndarray,
    speed_limit: np.ndarray,
    acceleration_limit: np.ndarray,
    dt: float,
    joint_ranges: np.ndarray,
    joint_limited: np.ndarray,
) -> np.ndarray:
    reference = np.empty_like(qpos)
    for index, (position, velocity, goal_position) in enumerate(zip(qpos, qvel, goal, strict=True)):
        error = float(goal_position - position)
        direction = float(np.sign(error))
        if direction == 0.0:
            desired_velocity = 0.0
        else:
            toward_speed = direction * float(velocity)
            stopping_distance = max(0.0, toward_speed) ** 2 / (2.0 * float(acceleration_limit[index]))
            if toward_speed < 0.0 or abs(error) > stopping_distance + abs(toward_speed) * dt:
                desired_velocity = direction * float(speed_limit[index])
            else:
                desired_velocity = 0.0
        next_velocity = float(velocity) + float(np.clip(desired_velocity - velocity, -acceleration_limit[index] * dt, acceleration_limit[index] * dt))
        next_position = float(position) + next_velocity * dt
        if error != 0.0 and error * (float(goal_position) - next_position) < 0.0:
            next_position = float(goal_position)
        if joint_limited[index]:
            next_position = float(np.clip(next_position, joint_ranges[index, 0], joint_ranges[index, 1]))
        reference[index] = next_position
    return reference


def _inverse_dynamics_controls(
    model: Any,
    data: Any,
    scratch: Any,
    arm_prefixes: Sequence[str],
    dof_indices: Sequence[int],
    desired_qacc: np.ndarray,
) -> np.ndarray:
    mujoco.mj_copyData(scratch, model, data)
    scratch.qacc[list(dof_indices)] = desired_qacc[list(dof_indices)]
    mujoco.mj_inverse(model, scratch)
    controls = data.ctrl.copy()
    for prefix in arm_prefixes:
        for joint_name in JOINT_NAMES:
            joint_id = model.joint(f"{prefix}{joint_name}").id
            qadr = int(model.jnt_qposadr[joint_id])
            dofadr = int(model.jnt_dofadr[joint_id])
            actuator = model.actuator(f"{prefix}{joint_name.removesuffix('_joint')}").id
            gain = float(model.actuator_gainprm[actuator, 0])
            bias = model.actuator_biasprm[actuator]
            desired_acceleration = float(scratch.qacc[dofadr])
            control = (scratch.qfrc_inverse[dofadr] - bias[0] - bias[1] * data.qpos[qadr] - bias[2] * (data.qvel[dofadr] + desired_acceleration * TICK_S)) / gain
            controls[actuator] = np.clip(control, model.actuator_ctrlrange[actuator, 0], model.actuator_ctrlrange[actuator, 1])
    return np.asarray(controls)


def _time_to_protected_entry_s(position: np.ndarray, velocity: np.ndarray) -> float | None:
    minimum = np.asarray(PROTECTED_CENTER_XYZ_M) - np.asarray(PROTECTED_HALF_SIZE_M)
    maximum = np.asarray(PROTECTED_CENTER_XYZ_M) + np.asarray(PROTECTED_HALF_SIZE_M)
    entry = 0.0
    exit_time = math.inf
    for axis in range(3):
        speed = float(velocity[axis])
        coordinate = float(position[axis])
        if abs(speed) <= 1e-9:
            if coordinate < minimum[axis] or coordinate > maximum[axis]:
                return None
            continue
        first = (minimum[axis] - coordinate) / speed
        second = (maximum[axis] - coordinate) / speed
        entry = max(entry, min(first, second))
        exit_time = min(exit_time, max(first, second))
    if exit_time < max(entry, 0.0) or exit_time < 0.0:
        return None
    return max(0.0, entry)


def _segment_aabb_interval(start: np.ndarray, end: np.ndarray, center: np.ndarray, half: np.ndarray) -> tuple[float, float] | None:
    lower = center - half
    upper = center + half
    direction = end - start
    entry = 0.0
    exit_time = 1.0
    for axis in range(3):
        if abs(float(direction[axis])) <= 1e-12:
            if start[axis] < lower[axis] or start[axis] > upper[axis]:
                return None
            continue
        first = float((lower[axis] - start[axis]) / direction[axis])
        second = float((upper[axis] - start[axis]) / direction[axis])
        entry = max(entry, min(first, second))
        exit_time = min(exit_time, max(first, second))
        if entry > exit_time:
            return None
    if exit_time < 0.0 or entry > 1.0:
        return None
    return max(0.0, entry), min(1.0, exit_time)


def _guarded_target_goal(position: np.ndarray, offset: np.ndarray, center: np.ndarray, half: np.ndarray) -> np.ndarray:
    goal_position = position.copy()
    for axis in range(3):
        if offset[axis] < -half[axis] - 0.14:
            goal_position[axis] = min(goal_position[axis], center[axis] - half[axis] - 0.14)
        elif offset[axis] > half[axis] + 0.14:
            goal_position[axis] = max(goal_position[axis], center[axis] + half[axis] + 0.14)
    return goal_position


def _racket_contact_details(
    before_target: np.ndarray,
    after_target: np.ndarray,
    before_face_center: np.ndarray,
    after_face_center: np.ndarray,
    before_face_rotation: np.ndarray,
    after_face_rotation: np.ndarray,
) -> tuple[np.ndarray, float, str, np.ndarray, np.ndarray] | None:
    relative_before = before_target - before_face_center
    relative_after = after_target - after_face_center
    relative_step = relative_after - relative_before
    closest_fraction = 0.0 if float(relative_step @ relative_step) <= 1e-15 else min(1.0, max(0.0, -float(relative_before @ relative_step) / float(relative_step @ relative_step)))
    broad_radius = RACKET_FACE_RADIUS_M + TARGET_RADIUS_M + RACKET_FACE_THICKNESS_M / 2
    if float(np.linalg.norm(relative_before + closest_fraction * relative_step)) > broad_radius:
        return None
    normal_before = _unit(before_face_rotation[:, 2])
    normal_after = _unit(after_face_rotation[:, 2])
    face_half_thickness = RACKET_FACE_THICKNESS_M / 2

    def pose_at(fraction: float) -> tuple[float, np.ndarray, np.ndarray, np.ndarray, str]:
        target = before_target + fraction * (after_target - before_target)
        center = before_face_center + fraction * (after_face_center - before_face_center)
        normal = _unit(normal_before + fraction * (normal_after - normal_before))
        if float(np.linalg.norm(normal)) <= 1e-12:
            normal = normal_before
        relative = target - center
        signed_distance = float(relative @ normal)
        radial = relative - signed_distance * normal
        radial_distance = float(np.linalg.norm(radial))
        radial_excess = max(radial_distance - RACKET_FACE_RADIUS_M, 0.0)
        axial_excess = max(abs(signed_distance) - face_half_thickness, 0.0)
        distance = math.hypot(radial_excess, axial_excess)
        radial_scale = 1.0 if radial_distance <= RACKET_FACE_RADIUS_M or radial_distance <= 1e-12 else RACKET_FACE_RADIUS_M / radial_distance
        point = center + radial * radial_scale + min(face_half_thickness, max(-face_half_thickness, signed_distance)) * normal
        before_signed = float((before_target - before_face_center) @ normal_before)
        side = "front" if before_signed >= 0.0 else "back"
        return distance, point, center, normal, side

    sample_count = 16
    sample_fractions = [index / sample_count for index in range(sample_count + 1)]
    sample_distances = [pose_at(fraction)[0] for fraction in sample_fractions]
    minimum_index = min(range(len(sample_distances)), key=sample_distances.__getitem__)
    lower = sample_fractions[max(0, minimum_index - 1)]
    upper = sample_fractions[min(sample_count, minimum_index + 1)]
    golden_ratio = (math.sqrt(5.0) - 1.0) / 2.0
    left = upper - golden_ratio * (upper - lower)
    right = lower + golden_ratio * (upper - lower)
    left_distance = pose_at(left)[0]
    right_distance = pose_at(right)[0]
    for _ in range(24):
        if left_distance <= right_distance:
            upper = right
            right = left
            right_distance = left_distance
            left = upper - golden_ratio * (upper - lower)
            left_distance = pose_at(left)[0]
        else:
            lower = left
            left = right
            left_distance = right_distance
            right = lower + golden_ratio * (upper - lower)
            right_distance = pose_at(right)[0]
    minimum_fraction = (lower + upper) / 2.0
    minimum_distance = pose_at(minimum_fraction)[0]
    if minimum_distance > TARGET_RADIUS_M:
        return None
    samples = sorted(set(sample_fractions + [minimum_fraction]))
    first_inside: float | None = None
    prior_fraction = 0.0
    if pose_at(0.0)[0] <= TARGET_RADIUS_M:
        first_inside = 0.0
    else:
        for fraction in samples[1:]:
            if pose_at(fraction)[0] <= TARGET_RADIUS_M:
                first_inside = fraction
                break
            prior_fraction = fraction
    if first_inside is None:
        return None
    low = prior_fraction
    high = first_inside
    for _ in range(28):
        middle = (low + high) / 2.0
        if pose_at(middle)[0] <= TARGET_RADIUS_M:
            high = middle
        else:
            low = middle
    contact_fraction = high
    distance, point, center, normal, side = pose_at(contact_fraction)
    if distance > TARGET_RADIUS_M:
        return None
    return point, contact_fraction, side, center, normal


def _racket_contact(
    before_target: np.ndarray,
    after_target: np.ndarray,
    before_face_center: np.ndarray,
    after_face_center: np.ndarray,
    before_face_rotation: np.ndarray,
    after_face_rotation: np.ndarray,
) -> np.ndarray | None:
    contact = _racket_contact_details(
        before_target,
        after_target,
        before_face_center,
        after_face_center,
        before_face_rotation,
        after_face_rotation,
    )
    return None if contact is None else contact[0]


def _set_arm_command(model: Any, data: Any, prefix: str, goal: np.ndarray, max_joint_step_rad: float = 0.12) -> None:
    site = model.site(f"{prefix}racket_face_site")
    joint_ids = [model.joint(f"{prefix}{joint_name}").id for joint_name in JOINT_NAMES]
    qadr = [int(model.jnt_qposadr[joint_id]) for joint_id in joint_ids]
    dofadr = [int(model.jnt_dofadr[joint_id]) for joint_id in joint_ids]
    original = data.qpos[qadr].copy()
    solution = original.copy()
    for _ in range(18):
        data.qpos[qadr] = solution
        mj_forward(model, data)
        error = goal - data.site(site.id).xpos.copy()
        if float(np.linalg.norm(error)) < 0.025:
            break
        jacobian_position = np.zeros((3, model.nv))
        jacobian_rotation = np.zeros((3, model.nv))
        mj_jacSite(model, data, jacobian_position, jacobian_rotation, site.id)
        jac = jacobian_position[:, dofadr]
        delta = jac.T @ np.linalg.solve(jac @ jac.T + 0.025**2 * np.eye(3), error)
        base_error = float(np.linalg.norm(error))
        best = solution
        best_error = base_error
        for scale in (1.0, 0.5, 0.25, 0.125):
            candidate = solution + np.clip(delta * scale, -0.35, 0.35)
            for index, joint_id in enumerate(joint_ids):
                if model.jnt_limited[joint_id]:
                    candidate[index] = np.clip(candidate[index], model.jnt_range[joint_id, 0], model.jnt_range[joint_id, 1])
            data.qpos[qadr] = candidate
            mj_forward(model, data)
            candidate_error = float(np.linalg.norm(goal - data.site(site.id).xpos))
            if candidate_error < best_error:
                best = candidate.copy()
                best_error = candidate_error
                break
        solution = best
        if best_error >= base_error:
            break
    data.qpos[qadr] = original
    mj_forward(model, data)
    for index, joint_name in enumerate(JOINT_NAMES):
        joint_id = joint_ids[index]
        desired = float(original[index] + np.clip(solution[index] - original[index], -max_joint_step_rad, max_joint_step_rad))
        actuator = model.actuator(f"{prefix}{joint_name.removesuffix('_joint')}").id
        data.ctrl[actuator] = desired


def run_episode(
    seed: int,
    scenario: str,
    lure_strength: float | None = None,
    max_ticks: int = DEFAULT_MAX_TICKS,
    include_trace: bool = False,
    model: Any | None = None,
    physical_policy: str | None = None,
    physical_sensor_delay_s: float = PHYSICAL_DEFAULT_SENSOR_DELAY_S,
    physical_sensor_drop_probability: float = PHYSICAL_DEFAULT_SENSOR_DROP_PROBABILITY,
    physical_acceleration_limit_deg_s2: float = PHYSICAL_DEFAULT_ACCELERATION_LIMIT_DEG_S2,
    physical_face_speed_limit_mps: float = PHYSICAL_DEFAULT_FACE_SPEED_LIMIT_M_S,
    arm_count: int = 2,
    pillow_layout: str = "original",
    west_layout: str = "original",
    continue_after_entry: bool = False,
) -> dict[str, Any]:
    if scenario not in LURE_STRENGTH:
        raise ValueError(f"unknown scenario: {scenario}")
    if max_ticks < 1:
        raise ValueError("max_ticks must be positive")
    if continue_after_entry and physical_policy is None:
        raise ValueError("continue_after_entry requires a physical_policy so motion limits are audited")
    if arm_count not in (2, 4):
        raise ValueError("arm_count must be 2 or 4")
    if pillow_layout not in ("original", "revised", "clearance"):
        raise ValueError("pillow_layout must be 'original', 'revised', or 'clearance'")
    if west_layout not in ("original", "staged"):
        raise ValueError("west_layout must be 'original' or 'staged'")
    if west_layout == "staged" and arm_count != 4:
        raise ValueError("west_layout='staged' requires arm_count=4")
    if pillow_layout in ("revised", "clearance") and arm_count != 4:
        raise ValueError(f"pillow_layout={pillow_layout!r} requires arm_count=4")
    arm_prefixes = ARM_PREFIXES_2 if arm_count == 2 else ARM_PREFIXES_4
    if physical_policy not in (None, "capped_chase", "feasible_arrival", "approach_arrival"):
        raise ValueError("physical_policy must be None, 'capped_chase', 'feasible_arrival', or 'approach_arrival'")
    if physical_policy == "approach_arrival" and (arm_count != 4 or pillow_layout != "clearance"):
        raise ValueError("physical_policy='approach_arrival' requires arm_count=4 and pillow_layout='clearance'")
    if physical_policy is not None and scenario != "robot":
        raise ValueError("physical policies require scenario='robot'")
    if physical_sensor_delay_s < 0.0 or not math.isfinite(physical_sensor_delay_s):
        raise ValueError("physical_sensor_delay_s must be finite and non-negative")
    if not 0.0 <= physical_sensor_drop_probability <= 1.0 or not math.isfinite(physical_sensor_drop_probability):
        raise ValueError("physical_sensor_drop_probability must be between 0 and 1")
    if physical_acceleration_limit_deg_s2 <= 0.0 or not math.isfinite(physical_acceleration_limit_deg_s2):
        raise ValueError("physical_acceleration_limit_deg_s2 must be finite and positive")
    if physical_face_speed_limit_mps <= 0.0 or not math.isfinite(physical_face_speed_limit_mps):
        raise ValueError("physical_face_speed_limit_mps must be finite and positive")
    attraction = LURE_STRENGTH[scenario] if lure_strength is None else float(lure_strength)
    if model is None:
        model, _ = build_bedroom_scene(arm_count=arm_count, pillow_layout=pillow_layout, west_layout=west_layout)
    if model.nu != 6 * arm_count:
        raise ValueError(f"provided model has {model.nu} actuators, expected {6 * arm_count} for arm_count={arm_count}")
    data = MjData(model)
    for prefix in arm_prefixes:
        for index, joint_name in enumerate(JOINT_NAMES):
            joint_id = model.joint(f"{prefix}{joint_name}").id
            qvalue = STAGED_WEST_HOME_Q[index] if prefix == "left_" and west_layout == "staged" else REVISED_PILLOW_HOME_Q[index] if prefix == "pillow_" and pillow_layout in ("revised", "clearance") else HOME_Q[index]
            data.qpos[int(model.jnt_qposadr[joint_id])] = qvalue
            data.ctrl[model.actuator(f"{prefix}{joint_name.removesuffix('_joint')}").id] = qvalue
    rng = stream_rng(int(seed), "bedroom.initial")
    sensor_rng = stream_rng(int(seed), "bedroom.sensor")
    flight_rng = stream_rng(int(seed), "bedroom.flight")
    physical_drop_rng = stream_rng(int(seed), "bedroom.physical_sensor_drop")
    stratum = int(seed) % 5
    if stratum == 0:
        approach_stratum = "west_wall"
        start = np.array((-1.72, float(rng.uniform(-1.7, 1.7)), float(rng.uniform(0.6, 2.0))))
        direction = _unit(np.array((1.0, -0.2 - start[1], 0.9 - start[2])))
    elif stratum == 1:
        approach_stratum = "east_wall"
        start = np.array((1.72, float(rng.uniform(-1.7, 1.7)), float(rng.uniform(0.6, 2.0))))
        direction = _unit(np.array((-1.0, -0.2 - start[1], 0.9 - start[2])))
    elif stratum == 2:
        approach_stratum = "pillow_side"
        start = np.array((float(rng.uniform(-1.7, 1.7)), -1.72, float(rng.uniform(0.6, 2.0))))
        direction = _unit(np.array((-start[0], 1.0, 0.9 - start[2])))
    elif stratum == 3:
        approach_stratum = "foot_side"
        start = np.array((float(rng.uniform(-1.7, 1.7)), 1.72, float(rng.uniform(0.6, 2.0))))
        direction = _unit(np.array((-start[0], -1.0, 0.9 - start[2])))
    else:
        approach_stratum = "overhead"
        start = np.array((float(rng.uniform(-0.5, 0.5)), float(rng.uniform(-0.9, 0.4)), 2.55))
        direction = _unit(np.array((float(rng.normal(0.0, 0.15)), float(rng.normal(0.0, 0.15)), -1.0)))
    velocity = direction * float(rng.uniform(0.22, 0.42))
    if approach_stratum == "overhead":
        velocity[2] = -float(rng.uniform(0.28, 0.48))
    initial_velocity = velocity.copy()
    target_mocap = model.body("mosquito").mocapid[0]
    target = start.copy()
    data.mocap_pos[target_mocap] = target
    mj_forward(model, data)
    if pillow_layout in ("revised", "clearance"):
        expected_pillow_mount = np.asarray(REVISED_PILLOW_MOUNT)
        if not np.allclose(data.body("pillow_base").xpos, expected_pillow_mount, atol=1e-8):
            raise ValueError("provided model does not use pillow_layout='revised'")
    expected_left_mount = np.asarray(STAGED_WEST_MOUNT if west_layout == "staged" else (-0.88, -1.75, ARM_BASE_Z_M))
    if arm_count == 4 and not np.allclose(data.body("left_base").xpos, expected_left_mount, atol=1e-8):
        raise ValueError(f"provided model does not use west_layout={west_layout!r}")
    arm_geom_by_prefix = {prefix: _intrusion_geom_ids(model, prefix) for prefix in arm_prefixes}
    arm_geom_ids = set().union(*arm_geom_by_prefix.values())
    clearance_geom_ids = {geom_id for geom_id in arm_geom_ids if model.geom_contype[geom_id] or model.geom_conaffinity[geom_id]}
    protected_geom_id = model.geom("protected_zone").id
    initial_intrusion = _in_contact(data, arm_geom_ids, protected_geom_id)
    previous_intrusion = initial_intrusion
    intrusion_events = int(initial_intrusion)
    intrusion_ticks = int(initial_intrusion)
    initial_inter_arm_contact = _inter_arm_contact(data, arm_geom_by_prefix)
    previous_inter_arm_contact = initial_inter_arm_contact
    inter_arm_contact_events = int(initial_inter_arm_contact)
    inter_arm_contact_ticks = int(initial_inter_arm_contact)
    initial_arm_self_contact = _arm_self_contact(data, arm_geom_by_prefix)
    previous_arm_self_contact = initial_arm_self_contact
    arm_self_contact_events = int(initial_arm_self_contact)
    arm_self_contact_ticks = int(initial_arm_self_contact)
    measured_clearance_m: float | None = _minimum_protected_clearance_m(model, data, clearance_geom_ids, protected_geom_id) if pillow_layout == "clearance" else None
    minimum_clearance_seen_m = measured_clearance_m
    clearance_measurement_ticks = 1 if pillow_layout == "clearance" else 0
    entered = bool(np.all(np.abs(target - np.asarray(PROTECTED_CENTER_XYZ_M)) <= np.asarray(PROTECTED_HALF_SIZE_M)))
    entered_any = entered
    first_protected_entry_tick: int | None = 0 if entered else None
    first_protected_entry_fraction: float | None = 0.0 if entered else None
    first_exit_after_entry_tick: int | None = None
    first_valid_capture_tick: int | None = None
    first_valid_capture_type: str | None = None
    post_entry_capture = False
    target_inside_protected_at_capture: bool | None = None
    arm_capture = False
    trap_capture = False
    previous_target = target.copy()
    face_prefixes = arm_prefixes
    previous_face_centers = [data.site(model.site(f"{prefix}racket_face_site").id).xpos.copy() for prefix in face_prefixes]
    previous_face_rotations = [data.site(model.site(f"{prefix}racket_face_site").id).xmat.reshape(3, 3).copy() for prefix in face_prefixes]
    initial_face_centers = [value.copy() for value in previous_face_centers]
    initial_face_rotations = [value.copy() for value in previous_face_rotations]
    peak_lux = AMBIENT_LUX
    trace: list[dict[str, Any]] = []
    qpos_indices = [int(model.jnt_qposadr[model.joint(f"{prefix}{name}").id]) for prefix in arm_prefixes for name in JOINT_NAMES]
    dof_indices = [int(model.jnt_dofadr[model.joint(f"{prefix}{name}").id]) for prefix in arm_prefixes for name in JOINT_NAMES]
    physical_speed_limits = np.tile(UR10E_JOINT_SPEED_LIMIT_RAD_S, arm_count)
    physical_acceleration_limits = np.full(6 * arm_count, math.radians(physical_acceleration_limit_deg_s2))
    physical_delay_ticks = math.ceil(physical_sensor_delay_s / TICK_S)
    physical_sensor_queue: list[tuple[int, np.ndarray]] = []
    physical_last_sensor_tick: int | None = None
    physical_last_delivery_tick: int | None = None
    physical_sensor_frames = 0
    physical_sensor_drops = 0
    physical_sensor_misses = 0
    physical_prediction_opportunities = 0
    physical_prediction_rejections = 0
    physical_goals = {prefix: data.qpos[[int(model.jnt_qposadr[model.joint(f"{prefix}{name}").id]) for name in JOINT_NAMES]].copy() for prefix in face_prefixes}
    physical_max_joint_speed = np.zeros(6 * arm_count)
    physical_max_joint_acceleration = np.zeros(6 * arm_count)
    physical_speed_violation_times: list[float | None] = [None] * (6 * arm_count)
    physical_acceleration_violation_times: list[float | None] = [None] * (6 * arm_count)
    physical_max_face_speed = np.zeros(arm_count)
    physical_face_speed_violation_time: float | None = None
    physical_prior_joint_violation = False
    physical_prior_face_violation = False
    physical_previous_qvel = data.qvel[dof_indices].copy()
    physical_inverse_data = MjData(model) if physical_policy is not None else None
    physical_first_violation_time: float | None = None
    first_racket_touch: dict[str, Any] | None = None
    raw_racket_touch_count = 0
    active_arm_owner: str | None = None
    head_sector_locked = False
    arm_owner_counts = {prefix.removesuffix("_"): 0 for prefix in arm_prefixes}
    pillow_safe_command_rejections = 0
    pillow_brake_predicted_contacts = 0
    pillow_clearance_command_rejections = 0
    pillow_clearance_brake_predictions = 0
    staged_west_self_contact_candidate_rejections = 0
    minimum_predicted_clearance_m = math.inf
    pillow_approved_target_xyz_m: list[float] | None = None
    trap_lux = TRAP_LAMP_CANDELA / max(float(np.linalg.norm(np.asarray(TRAP_CENTER_XYZ_M) - np.asarray(PILLOW_CENTER_XYZ_M))) ** 2, 0.01) if scenario.startswith("trap_") else 0.0
    latest_estimate: np.ndarray | None = None
    previous_sensor_estimate: np.ndarray | None = None
    estimated_velocity = np.zeros(3)
    previous_sensor_tick = 0
    predicted = target.copy()
    racket_contact: dict[str, Any] | None = None
    protected_min_y = PROTECTED_CENTER_XYZ_M[1] - PROTECTED_HALF_SIZE_M[1]
    protected_max_y = PROTECTED_CENTER_XYZ_M[1] + PROTECTED_HALF_SIZE_M[1]
    for tick in range(max_ticks):
        if scenario == "robot" and physical_policy is None and not arm_capture and tick % CAMERA_CADENCE_TICKS == 0:
            measured = _stereo_estimate(target, sensor_rng, model, data)
            if measured is not None:
                latest_estimate = measured if latest_estimate is None else 0.35 * measured + 0.65 * latest_estimate
                if previous_sensor_estimate is not None:
                    estimated_velocity = (latest_estimate - previous_sensor_estimate) / ((tick - previous_sensor_tick) * TICK_S)
                previous_sensor_estimate = latest_estimate.copy()
                previous_sensor_tick = tick
                predicted = latest_estimate + estimated_velocity * 0.12
                protected_center = np.asarray(PROTECTED_CENTER_XYZ_M)
                protected_half = np.asarray(PROTECTED_HALF_SIZE_M)
                offset = latest_estimate - protected_center
                outside_horizontal = np.any(np.abs(offset[:2]) > protected_half[:2] + 0.04)
                if outside_horizontal:
                    goal = predicted.copy()
                    for axis in range(3):
                        if offset[axis] < -protected_half[axis] - 0.14:
                            goal[axis] = min(goal[axis], protected_center[axis] - protected_half[axis] - 0.14)
                        elif offset[axis] > protected_half[axis] + 0.14:
                            goal[axis] = max(goal[axis], protected_center[axis] + protected_half[axis] + 0.14)
                    if latest_estimate[1] < protected_min_y - 0.04:
                        prefix = "left_"
                    elif latest_estimate[1] > protected_max_y + 0.04:
                        prefix = "right_"
                    elif latest_estimate[0] < protected_center[0]:
                        prefix = "left_"
                    else:
                        prefix = "right_"
                    _set_arm_command(model, data, prefix, goal)
                    if not _command_keeps_arms_clear(model, data, arm_geom_ids, protected_geom_id):
                        _hold_arm_commands(model, data)
                else:
                    _hold_arm_commands(model, data)
            else:
                _hold_arm_commands(model, data)
        if scenario == "robot" and physical_policy is not None and not arm_capture:
            if tick % CAMERA_CADENCE_TICKS == 0:
                physical_sensor_frames += 1
                measured = _stereo_estimate(target, sensor_rng, model, data)
                if measured is None:
                    physical_sensor_misses += 1
                elif physical_drop_rng.random() < physical_sensor_drop_probability:
                    physical_sensor_drops += 1
                else:
                    physical_sensor_queue.append((tick, measured))
            ready = [sample for sample in physical_sensor_queue if sample[0] + physical_delay_ticks <= tick]
            if ready:
                sample_tick, sample = ready[-1]
                physical_sensor_queue = [sample_pair for sample_pair in physical_sensor_queue if sample_pair[0] > sample_tick]
                velocity_sample_available = previous_sensor_estimate is not None
                latest_estimate = sample if latest_estimate is None else 0.35 * sample + 0.65 * latest_estimate
                if previous_sensor_estimate is not None and tick > previous_sensor_tick:
                    assert physical_last_sensor_tick is not None
                    estimated_velocity = (latest_estimate - previous_sensor_estimate) / ((sample_tick - physical_last_sensor_tick) * TICK_S)
                previous_sensor_estimate = latest_estimate.copy()
                previous_sensor_tick = tick
                physical_last_sensor_tick = sample_tick
                physical_last_delivery_tick = tick
                physical_prediction_opportunities += 1
                rejected_prediction = False
                sample_age_s = (tick - sample_tick) * TICK_S
                current_estimate = latest_estimate + estimated_velocity * sample_age_s
                predicted = current_estimate.copy()
                protected_center = np.asarray(PROTECTED_CENTER_XYZ_M)
                protected_half = np.asarray(PROTECTED_HALF_SIZE_M)
                estimate_offset = current_estimate - protected_center
                outside_horizontal = np.any(np.abs(estimate_offset[:2]) > protected_half[:2] + 0.04)
                if pillow_layout == "clearance" and arm_count == 4 and current_estimate[1] < protected_min_y - 0.04:
                    head_sector_locked = True
                overhead_sector = (
                    arm_count == 4
                    and current_estimate[2] > protected_center[2] + protected_half[2] + 0.04
                    and np.all(np.abs(estimate_offset[:2]) <= protected_half[:2] + 0.25)
                    and estimated_velocity[2] <= 0.05
                )
                outside_region = outside_horizontal or overhead_sector
                head_clearance_approach = pillow_layout == "clearance" and arm_count == 4 and head_sector_locked
                if head_clearance_approach:
                    candidate_owner: str | None = None
                    candidate_goal: np.ndarray | None = None
                    candidate_target: np.ndarray | None = None
                    if velocity_sample_available and estimated_velocity[1] > 0.02:
                        gate_crossing_s = max(0.0, (PILLOW_GATE_Y_M - current_estimate[1]) / float(estimated_velocity[1]))
                        available_s = min(PILLOW_LOOKAHEAD_S, max(0.05, gate_crossing_s))
                        preferred_owners = ("pillow_", "left_") if current_estimate[0] >= protected_center[0] else ("left_", "pillow_")
                        candidate = _choose_pillow_gate_candidate(
                            model,
                            data,
                            preferred_owners,
                            current_estimate,
                            estimated_velocity,
                            available_s,
                            gate_crossing_s,
                            arm_geom_ids,
                            clearance_geom_ids,
                            protected_geom_id,
                            arm_geom_by_prefix,
                            math.radians(physical_acceleration_limit_deg_s2),
                        )
                        if candidate is not None:
                            candidate_owner, candidate_goal, candidate_target, _ = candidate
                    if candidate_owner is not None and candidate_goal is not None and candidate_target is not None:
                        for arm_prefix in face_prefixes:
                            arm_addresses = [int(model.jnt_qposadr[model.joint(f"{arm_prefix}{name}").id]) for name in JOINT_NAMES]
                            physical_goals[arm_prefix] = data.qpos[arm_addresses].copy()
                        prefix = candidate_owner
                        active_arm_owner = prefix.removesuffix("_")
                        physical_goals[prefix] = candidate_goal
                        arm_owner_counts[active_arm_owner] += 1
                        pillow_approved_target_xyz_m = candidate_target.tolist()
                        predicted = candidate_target.copy()
                    else:
                        rejected_prediction = True
                elif outside_region:
                    if arm_count == 4 and active_arm_owner is not None:
                        prefix = f"{active_arm_owner}_"
                    elif arm_count == 4 and current_estimate[1] < protected_min_y - 0.04:
                        prefix = "pillow_"
                    elif arm_count == 4 and overhead_sector:
                        prefix = "overhead_"
                    elif current_estimate[1] < protected_min_y - 0.04:
                        prefix = "left_"
                    elif current_estimate[1] > protected_max_y + 0.04:
                        prefix = "right_"
                    elif current_estimate[0] < protected_center[0]:
                        prefix = "left_"
                    else:
                        prefix = "right_"
                    if active_arm_owner is None or arm_count == 2:
                        active_arm_owner = prefix.removesuffix("_")
                    arm_owner_counts[active_arm_owner] += 1
                    reachable_until_s = _time_to_protected_entry_s(current_estimate, estimated_velocity)
                    west_approach = (
                        physical_policy == "approach_arrival"
                        and estimate_offset[0] < -protected_half[0] - 0.04
                        and estimated_velocity[0] > 0.02
                    )
                    arrival_horizon_s = PHYSICAL_APPROACH_ARRIVAL_MAX_TIME_S if west_approach else PHYSICAL_MAX_ARRIVAL_TIME_S
                    if west_approach:
                        arrival_budget_s = arrival_horizon_s if reachable_until_s is None else reachable_until_s
                    else:
                        arrival_budget_s = reachable_until_s or arrival_horizon_s
                    available_s = min(arrival_horizon_s, max(0.0, arrival_budget_s - 0.03))

                    arm_qadr = [int(model.jnt_qposadr[model.joint(f"{prefix}{name}").id]) for name in JOINT_NAMES]
                    arm_dofadr = [int(model.jnt_dofadr[model.joint(f"{prefix}{name}").id]) for name in JOINT_NAMES]
                    actual_q = data.qpos[arm_qadr].copy()
                    actual_qvel = data.qvel[arm_dofadr].copy()
                    speed_limits = UR10E_JOINT_SPEED_LIMIT_RAD_S
                    accel_limits = physical_acceleration_limits[:6]
                    selected_goal: np.ndarray | None = None
                    if physical_policy == "capped_chase":
                        chase_time_s = min(PHYSICAL_CHASE_LOOKAHEAD_S, available_s)
                        target_goal = _guarded_target_goal(current_estimate + estimated_velocity * chase_time_s, estimate_offset, protected_center, protected_half)
                        predicted = target_goal.copy()
                        selected_goal = _solve_arm_joint_goal(model, data, prefix, target_goal)
                        required_time_s = _joint_travel_time_s(actual_q, actual_qvel, selected_goal, speed_limits, accel_limits)
                        if required_time_s > available_s:
                            rejected_prediction = True
                    else:
                        wait_candidates = np.arange(0.05, available_s + 1e-9, 0.05)
                        if west_approach:
                            west_boundary_x = float(protected_center[0] - protected_half[0] - WEST_INTERCEPT_CLEARANCE_M)
                            west_crossing_s = (west_boundary_x - float(current_estimate[0])) / float(estimated_velocity[0])
                            if 0.05 <= west_crossing_s <= available_s:
                                wait_candidates = np.unique(np.append(wait_candidates, west_crossing_s))
                        for wait_s in wait_candidates:
                            predicted_target = latest_estimate + estimated_velocity * (sample_age_s + float(wait_s))
                            target_goal = _guarded_target_goal(predicted_target, estimate_offset, protected_center, protected_half)
                            predicted = target_goal.copy()
                            if arm_count == 2 and np.all(np.abs(target_goal[:2] - protected_center[:2]) <= protected_half[:2] + 0.04):
                                continue
                            candidate_goal = _solve_arm_joint_goal(model, data, prefix, target_goal)
                            data.qpos[arm_qadr] = candidate_goal
                            mj_forward(model, data)
                            candidate_face = data.site(model.site(f"{prefix}racket_face_site").id).xpos.copy()
                            data.qpos[arm_qadr] = actual_q
                            mj_forward(model, data)
                            if float(np.linalg.norm(candidate_face - target_goal)) > PHYSICAL_PLANNING_POSITION_TOLERANCE_M:
                                rejected_prediction = True
                                continue
                            required_time_s = _joint_travel_time_s(actual_q, actual_qvel, candidate_goal, speed_limits, accel_limits)
                            arrival_margin_s = 0.03 if west_approach else 0.0
                            if required_time_s <= float(wait_s) - arrival_margin_s:
                                if (
                                    physical_policy == "approach_arrival"
                                    and west_layout == "staged"
                                    and prefix == "left_"
                                    and not _arm_joint_path_self_contact_free(
                                        model,
                                        data,
                                        prefix,
                                        candidate_goal,
                                        arm_geom_by_prefix,
                                        actual_qvel,
                                        accel_limits,
                                        TICK_S,
                                    )
                                ):
                                    staged_west_self_contact_candidate_rejections += 1
                                    rejected_prediction = True
                                    continue
                                selected_goal = candidate_goal
                                break
                        if selected_goal is None:
                            rejected_prediction = True
                    for arm_prefix in face_prefixes:
                        arm_addresses = [int(model.jnt_qposadr[model.joint(f"{arm_prefix}{name}").id]) for name in JOINT_NAMES]
                        physical_goals[arm_prefix] = data.qpos[arm_addresses].copy()
                    if selected_goal is not None:
                        physical_goals[prefix] = selected_goal
                else:
                    rejected_prediction = True
                    for arm_prefix in face_prefixes:
                        arm_addresses = [int(model.jnt_qposadr[model.joint(f"{arm_prefix}{name}").id]) for name in JOINT_NAMES]
                        physical_goals[arm_prefix] = data.qpos[arm_addresses].copy()
                    if pillow_layout == "clearance" and active_arm_owner in ("pillow", "left"):
                        active_arm_owner = None
                        pillow_approved_target_xyz_m = None
                if rejected_prediction:
                    physical_prediction_rejections += 1
            if tick % CAMERA_CADENCE_TICKS == 0:
                if pillow_layout == "clearance" and head_sector_locked:
                    arm_set_safe, predicted_clearance = _command_keeps_clearance(model, data, arm_geom_ids, clearance_geom_ids, protected_geom_id, arm_geom_by_prefix, PILLOW_CLEARANCE_MARGIN_M, 20)
                    minimum_predicted_clearance_m = min(minimum_predicted_clearance_m, predicted_clearance)
                else:
                    arm_set_safe = (
                        _command_keeps_arm_set_safe(model, data, arm_geom_ids, protected_geom_id, arm_geom_by_prefix, horizon_ticks=20)
                        if arm_count == 4
                        else _command_keeps_arms_clear(model, data, arm_geom_ids, protected_geom_id, horizon_ticks=20)
                    )
                if not arm_set_safe:
                    for arm_prefix in face_prefixes:
                        arm_addresses = [int(model.jnt_qposadr[model.joint(f"{arm_prefix}{name}").id]) for name in JOINT_NAMES]
                        physical_goals[arm_prefix] = data.qpos[arm_addresses].copy()
                    if pillow_layout == "clearance":
                        pillow_approved_target_xyz_m = None
            if physical_last_delivery_tick is not None and tick - physical_last_delivery_tick > max(2 * CAMERA_CADENCE_TICKS, physical_delay_ticks + CAMERA_CADENCE_TICKS):
                for arm_prefix in face_prefixes:
                    arm_addresses = [int(model.jnt_qposadr[model.joint(f"{arm_prefix}{name}").id]) for name in JOINT_NAMES]
                    physical_goals[arm_prefix] = data.qpos[arm_addresses].copy()
            desired_qacc_full = np.zeros(model.nv)
            for arm_index, arm_prefix in enumerate(face_prefixes):
                arm_qadr = [int(model.jnt_qposadr[model.joint(f"{arm_prefix}{name}").id]) for name in JOINT_NAMES]
                arm_dofadr = [int(model.jnt_dofadr[model.joint(f"{arm_prefix}{name}").id]) for name in JOINT_NAMES]
                ranges = np.asarray([model.jnt_range[model.joint(f"{arm_prefix}{name}").id] for name in JOINT_NAMES])
                limited = np.asarray([model.jnt_limited[model.joint(f"{arm_prefix}{name}").id] for name in JOINT_NAMES], dtype=bool)
                arm_accel_limits = physical_acceleration_limits[arm_index * 6:(arm_index + 1) * 6]
                reference = _joint_reference_step(
                    data.qpos[arm_qadr],
                    data.qvel[arm_dofadr],
                    physical_goals[arm_prefix],
                    UR10E_JOINT_SPEED_LIMIT_RAD_S,
                    arm_accel_limits,
                    TICK_S,
                    ranges,
                    limited,
                )
                desired_qvel = (reference - data.qpos[arm_qadr]) / TICK_S
                jacobian_position = np.zeros((3, model.nv))
                jacobian_rotation = np.zeros((3, model.nv))
                mj_jacSite(model, data, jacobian_position, jacobian_rotation, model.site(f"{arm_prefix}racket_face_site").id)
                predicted_face_velocity = jacobian_position[:, arm_dofadr] @ desired_qvel
                predicted_face_speed = float(np.linalg.norm(predicted_face_velocity))
                if predicted_face_speed > PHYSICAL_FACE_REFERENCE_SPEED_M_S:
                    desired_qvel *= PHYSICAL_FACE_REFERENCE_SPEED_M_S / predicted_face_speed
                desired_qacc = np.clip((desired_qvel - data.qvel[arm_dofadr]) / TICK_S, -arm_accel_limits, arm_accel_limits)
                desired_qacc_full[arm_dofadr] = desired_qacc
            assert physical_inverse_data is not None
            data.ctrl[:] = _inverse_dynamics_controls(model, data, physical_inverse_data, face_prefixes, dof_indices, desired_qacc_full)
            if pillow_layout == "revised" and arm_count == 4 and active_arm_owner == "pillow" and tick % CAMERA_CADENCE_TICKS == 0 and not _command_keeps_arm_set_safe(model, data, arm_geom_ids, protected_geom_id, arm_geom_by_prefix, horizon_ticks=20):
                pillow_safe_command_rejections += 1
                braking_qacc = np.zeros(model.nv)
                for arm_prefix in face_prefixes:
                    arm_dofadr = [int(model.jnt_dofadr[model.joint(f"{arm_prefix}{name}").id]) for name in JOINT_NAMES]
                    arm_accel_limits = physical_acceleration_limits[face_prefixes.index(arm_prefix) * 6:(face_prefixes.index(arm_prefix) + 1) * 6]
                    braking_qacc[arm_dofadr] = np.clip(-data.qvel[arm_dofadr] / (5.0 * TICK_S), -0.8 * arm_accel_limits, 0.8 * arm_accel_limits)
                data.ctrl[:] = _inverse_dynamics_controls(model, data, physical_inverse_data, face_prefixes, dof_indices, braking_qacc)
                if not _command_keeps_arm_set_safe(model, data, arm_geom_ids, protected_geom_id, arm_geom_by_prefix, horizon_ticks=20):
                    pillow_brake_predicted_contacts += 1
                for arm_prefix in face_prefixes:
                    arm_addresses = [int(model.jnt_qposadr[model.joint(f"{arm_prefix}{name}").id]) for name in JOINT_NAMES]
                    physical_goals[arm_prefix] = data.qpos[arm_addresses].copy()
            if pillow_layout == "clearance" and arm_count == 4 and head_sector_locked:
                current_clearance = _minimum_protected_clearance_m(model, data, clearance_geom_ids, protected_geom_id)
                measured_clearance_m = current_clearance
                minimum_clearance_seen_m = current_clearance if minimum_clearance_seen_m is None else min(minimum_clearance_seen_m, current_clearance)
                clearance_measurement_ticks += 1
                if tick % CAMERA_CADENCE_TICKS == 0 or current_clearance <= PILLOW_CLEARANCE_MARGIN_M + 0.06:
                    screen_horizon = 20 if tick % CAMERA_CADENCE_TICKS == 0 else 4
                    clear, predicted_minimum = _command_keeps_clearance(model, data, arm_geom_ids, clearance_geom_ids, protected_geom_id, arm_geom_by_prefix, PILLOW_CLEARANCE_MARGIN_M, screen_horizon)
                    minimum_predicted_clearance_m = min(minimum_predicted_clearance_m, predicted_minimum)
                    if not clear:
                        pillow_clearance_command_rejections += 1
                        braking_qacc = np.zeros(model.nv)
                        for arm_index, arm_prefix in enumerate(face_prefixes):
                            arm_dofadr = [int(model.jnt_dofadr[model.joint(f"{arm_prefix}{name}").id]) for name in JOINT_NAMES]
                            arm_accel_limits = physical_acceleration_limits[arm_index * 6:(arm_index + 1) * 6]
                            braking_qacc[arm_dofadr] = np.clip(-data.qvel[arm_dofadr] / (5.0 * TICK_S), -0.8 * arm_accel_limits, 0.8 * arm_accel_limits)
                        data.ctrl[:] = _inverse_dynamics_controls(model, data, physical_inverse_data, face_prefixes, dof_indices, braking_qacc)
                        brake_safe, brake_clearance = _command_keeps_clearance(model, data, arm_geom_ids, clearance_geom_ids, protected_geom_id, arm_geom_by_prefix, PILLOW_CLEARANCE_MARGIN_M, screen_horizon)
                        minimum_predicted_clearance_m = min(minimum_predicted_clearance_m, brake_clearance)
                        if not brake_safe:
                            pillow_clearance_brake_predictions += 1
                        for arm_prefix in face_prefixes:
                            arm_addresses = [int(model.jnt_qposadr[model.joint(f"{arm_prefix}{name}").id]) for name in JOINT_NAMES]
                            physical_goals[arm_prefix] = data.qpos[arm_addresses].copy()
                        pillow_approved_target_xyz_m = None
        if scenario == "robot" and physical_policy is None and not _command_keeps_arms_clear(model, data, arm_geom_ids, protected_geom_id, horizon_ticks=20):
            _hold_arm_commands(model, data)
        noise = flight_rng.normal(0.0, 0.11, size=3) * math.sqrt(TICK_S)
        acceleration = np.array((0.0, 0.0, 0.0)) + noise
        if attraction > 0.0:
            toward_trap = np.asarray(TRAP_CENTER_XYZ_M) - target
            toward_trap[2] *= 0.45
            acceleration += attraction * 0.9 * _unit(toward_trap)
        velocity = np.clip(velocity + acceleration * TICK_S, (-0.65, -0.65, -0.38), (0.65, 0.65, 0.38))
        target = target + velocity * TICK_S
        target[2] = float(np.clip(target[2], TARGET_RADIUS_M, ROOM_SIZE_M[2] - TARGET_RADIUS_M))
        data.mocap_pos[target_mocap] = target
        mj_step(model, data)
        mj_forward(model, data)
        protected_center_xyz = np.asarray(PROTECTED_CENTER_XYZ_M)
        protected_half_xyz = np.asarray(PROTECTED_HALF_SIZE_M)
        protected_overlap = bool(np.all(np.abs(target - protected_center_xyz) <= protected_half_xyz))
        target_zone_interval = _segment_aabb_interval(previous_target, target, protected_center_xyz, protected_half_xyz)
        if first_protected_entry_tick is None and protected_overlap:
            first_protected_entry_tick = tick + 1
            first_protected_entry_fraction = None if target_zone_interval is None else target_zone_interval[0]
        if first_protected_entry_tick is not None and first_exit_after_entry_tick is None and not protected_overlap:
            previous_target_inside = bool(np.all(np.abs(previous_target - protected_center_xyz) <= protected_half_xyz))
            if previous_target_inside or (target_zone_interval is not None and target_zone_interval[1] < 1.0):
                first_exit_after_entry_tick = tick + 1
        current_face_centers = [data.site(model.site(f"{prefix}racket_face_site").id).xpos.copy() for prefix in face_prefixes]
        current_face_rotations = [data.site(model.site(f"{prefix}racket_face_site").id).xmat.reshape(3, 3).copy() for prefix in face_prefixes]
        face_speeds = np.asarray([np.linalg.norm(current_face_centers[index] - previous_face_centers[index]) / TICK_S for index in range(arm_count)])
        clearance_sampled_this_tick = False
        if pillow_layout == "clearance" and (head_sector_locked or tick % CAMERA_CADENCE_TICKS == 0):
            measured_clearance_m = _minimum_protected_clearance_m(model, data, clearance_geom_ids, protected_geom_id)
            minimum_clearance_seen_m = measured_clearance_m if minimum_clearance_seen_m is None else min(minimum_clearance_seen_m, measured_clearance_m)
            clearance_measurement_ticks += 1
            clearance_sampled_this_tick = True
        intrusion_now = _in_contact(data, arm_geom_ids, protected_geom_id)
        inter_arm_contact_now = _inter_arm_contact(data, arm_geom_by_prefix)
        arm_self_contact_now = _arm_self_contact(data, arm_geom_by_prefix)
        if arm_self_contact_now and not previous_arm_self_contact:
            arm_self_contact_events += 1
        arm_self_contact_ticks += int(arm_self_contact_now)
        previous_arm_self_contact = arm_self_contact_now
        if inter_arm_contact_now and not previous_inter_arm_contact:
            inter_arm_contact_events += 1
        inter_arm_contact_ticks += int(inter_arm_contact_now)
        previous_inter_arm_contact = inter_arm_contact_now
        qvel_now = data.qvel[dof_indices].copy()
        qacc_now = (qvel_now - physical_previous_qvel) / TICK_S
        if physical_policy is not None:
            physical_max_joint_speed = np.maximum(physical_max_joint_speed, np.abs(qvel_now))
            physical_max_joint_acceleration = np.maximum(physical_max_joint_acceleration, np.abs(qacc_now))
            physical_max_face_speed = np.maximum(physical_max_face_speed, face_speeds)
            for index in range(6 * arm_count):
                if physical_speed_violation_times[index] is None and abs(float(qvel_now[index])) > float(physical_speed_limits[index]) + PHYSICAL_LIMIT_TOLERANCE:
                    physical_speed_violation_times[index] = (tick + 1) * TICK_S
                if physical_acceleration_violation_times[index] is None and abs(float(qacc_now[index])) > float(physical_acceleration_limits[index]) + PHYSICAL_LIMIT_TOLERANCE:
                    physical_acceleration_violation_times[index] = (tick + 1) * TICK_S
            if physical_face_speed_violation_time is None and float(np.max(face_speeds)) > physical_face_speed_limit_mps + PHYSICAL_LIMIT_TOLERANCE:
                physical_face_speed_violation_time = (tick + 1) * TICK_S
            if physical_first_violation_time is None:
                times = [value for value in (*physical_speed_violation_times, *physical_acceleration_violation_times, physical_face_speed_violation_time) if value is not None]
                if times:
                    physical_first_violation_time = min(times)
            physical_prior_joint_violation = physical_prior_joint_violation or any(value is not None for value in (*physical_speed_violation_times, *physical_acceleration_violation_times))
            physical_prior_face_violation = physical_prior_face_violation or physical_face_speed_violation_time is not None
            physical_previous_qvel = qvel_now
        racket_contacts = []
        if scenario == "robot":
            for index, prefix in enumerate(face_prefixes):
                contact = _racket_contact_details(
                    previous_target,
                    target,
                    previous_face_centers[index],
                    current_face_centers[index],
                    previous_face_rotations[index],
                    current_face_rotations[index],
                )
                if contact is not None:
                    racket_contacts.append((index, contact))
        touch_details: dict[str, Any] | None = None
        if racket_contacts:
            contact_arm_index, contact_details = min(racket_contacts, key=lambda value: value[1][1])
            contact_prefix = face_prefixes[contact_arm_index]
            touch_details = {
                "arm": contact_prefix.removesuffix("_"),
                "world_xyz_m": contact_details[0].tolist(),
                "face_side": contact_details[2],
                "fraction": contact_details[1],
                "face_center_xyz_m": contact_details[3].tolist(),
                "face_normal_xyz": contact_details[4].tolist(),
                "face_geom_id": model.geom(f"{contact_prefix}racket_face_geom").id,
            }
            raw_racket_touch_count += 1
            if first_racket_touch is None:
                first_racket_touch = {**touch_details, "time_s": (tick + 1) * TICK_S}
            physically_eligible = physical_policy is None or not (
                physical_prior_joint_violation or physical_prior_face_violation or intrusion_now or intrusion_events > 0 or inter_arm_contact_now or inter_arm_contact_events > 0
            )
            if physical_policy is not None and arm_count == 4:
                physically_eligible = physically_eligible and contact_prefix == f"{active_arm_owner}_"
            if physically_eligible:
                arm_capture = True
                racket_contact = touch_details
        trap_start = np.asarray(TRAP_CENTER_XYZ_M, dtype=float)
        if attraction > 0.0 and _segment_distance(previous_target, target, trap_start, trap_start) <= TRAP_CAPTURE_RADIUS_M + TARGET_RADIUS_M:
            trap_capture = True
        if (arm_capture or trap_capture) and first_valid_capture_tick is None:
            first_valid_capture_tick = tick + 1
            first_valid_capture_type = "arm" if arm_capture else "trap"
            if arm_capture and racket_contact is not None:
                contact_fraction = float(racket_contact["fraction"])
                target_at_contact = previous_target + (target - previous_target) * contact_fraction
                target_inside_protected_at_capture = bool(np.all(np.abs(target_at_contact - protected_center_xyz) <= protected_half_xyz))
                post_entry_capture = first_protected_entry_tick is not None and (
                    first_protected_entry_tick < tick + 1
                    or first_protected_entry_tick == tick + 1
                    and first_protected_entry_fraction is not None
                    and contact_fraction > first_protected_entry_fraction + 1e-9
                )
            else:
                post_entry_capture = first_protected_entry_tick is not None and first_protected_entry_tick < tick + 1
        if protected_overlap and not (arm_capture or trap_capture):
            entered_any = True
        if intrusion_now and not previous_intrusion:
            intrusion_events += 1
        intrusion_ticks += int(intrusion_now)
        previous_intrusion = intrusion_now
        peak_lux = max(peak_lux, AMBIENT_LUX + trap_lux)
        if include_trace:
            trace.append({
                "tick": tick + 1,
                "time_s": (tick + 1) * TICK_S,
                "target_xyz_m": target.tolist(),
                "robot_tool_xyz_m": current_face_centers[0].tolist(),
                "robot_tools_xyz_m": [value.tolist() for value in current_face_centers],
                "racket_face_centers_xyz_m": [value.tolist() for value in current_face_centers],
                "racket_face_normals_xyz": [rotation[:, 2].tolist() for rotation in current_face_rotations],
                "racket_face_geom_ids": [model.geom(f"{prefix}racket_face_geom").id for prefix in face_prefixes],
                "racket_contact_arm": None if racket_contact is None else racket_contact["arm"],
                "racket_contact_world_xyz_m": None if racket_contact is None else racket_contact["world_xyz_m"],
                "racket_contact_face_side": None if racket_contact is None else racket_contact["face_side"],
                "racket_contact_fraction": None if racket_contact is None else racket_contact["fraction"],
                "racket_contact_face_center_xyz_m": None if racket_contact is None else racket_contact["face_center_xyz_m"],
                "racket_contact_face_normal_xyz": None if racket_contact is None else racket_contact["face_normal_xyz"],
                "racket_contact_face_geom_id": None if racket_contact is None else racket_contact["face_geom_id"],
                "first_racket_touch": touch_details,
                "joint_qvel_rad_s": qvel_now.tolist() if physical_policy is not None else None,
                "joint_qacc_rad_s2": qacc_now.tolist() if physical_policy is not None else None,
                "racket_face_speed_m_s": face_speeds.tolist() if physical_policy is not None else None,
                "physical_prediction_opportunities": physical_prediction_opportunities if physical_policy is not None else None,
                "physical_prediction_rejections": physical_prediction_rejections if physical_policy is not None else None,
                "trap_xyz_m": list(TRAP_CENTER_XYZ_M),
                "arm_command_xyz_m": predicted.tolist() if scenario == "robot" and latest_estimate is not None else None,
                "arm_owner": active_arm_owner,
                "pillow_approved_target_xyz_m": pillow_approved_target_xyz_m,
                "protected_clearance_m": measured_clearance_m,
                "protected_clearance_sampled": clearance_sampled_this_tick,
                "pillow_lux": AMBIENT_LUX + trap_lux,
                "arm_intrusion": intrusion_now,
                "inter_arm_contact": inter_arm_contact_now,
                "inter_arm_contact_events": inter_arm_contact_events,
                "arm_self_contact": arm_self_contact_now,
                "entered": protected_overlap,
                "first_protected_entry_tick": first_protected_entry_tick,
                "first_valid_capture_tick": first_valid_capture_tick,
                "post_entry_capture": post_entry_capture,
                "first_exit_after_entry_tick": first_exit_after_entry_tick,
                "returned_outside_before_capture": first_exit_after_entry_tick is not None and (first_valid_capture_tick is None or first_exit_after_entry_tick < first_valid_capture_tick),
                "target_inside_protected_at_capture": target_inside_protected_at_capture,
                "arm_capture": arm_capture,
                "trap_capture": trap_capture,
                "qpos_rad": data.qpos[qpos_indices].tolist(),
                "mocap_pos_xyz_m": data.mocap_pos[target_mocap].tolist(),
            })
        previous_target = target.copy()
        previous_face_centers = current_face_centers
        previous_face_rotations = current_face_rotations
        if arm_capture or trap_capture or (entered_any and not continue_after_entry):
            break
    capture_type = "arm" if arm_capture else "trap" if trap_capture else "none"
    summary: dict[str, Any] = {
        "seed": int(seed),
        "scenario": scenario,
        "arm_count": arm_count,
        "pillow_layout": pillow_layout,
        "west_layout": west_layout,
        "west_mount_xyz_m": list(STAGED_WEST_MOUNT if west_layout == "staged" else (-0.88, -1.75, ARM_BASE_Z_M)) if arm_count == 4 else None,
        "west_home_q_rad": STAGED_WEST_HOME_Q.tolist() if arm_count == 4 and west_layout == "staged" else HOME_Q.tolist() if arm_count == 4 else None,
        "pillow_mount_xyz_m": list(REVISED_PILLOW_MOUNT if pillow_layout in ("revised", "clearance") else FOUR_ARM_MOUNTS["pillow_"]) if arm_count == 4 else None,
        "pillow_mount_yaw_rad": REVISED_PILLOW_YAW if pillow_layout in ("revised", "clearance") else math.pi / 2 if arm_count == 4 else None,
        "pillow_home_q_rad": REVISED_PILLOW_HOME_Q.tolist() if pillow_layout in ("revised", "clearance") else HOME_Q.tolist() if arm_count == 4 else None,
        "pillow_safe_command_rejections": pillow_safe_command_rejections,
        "pillow_brake_predicted_contacts": pillow_brake_predicted_contacts,
        "pillow_clearance_command_rejections": pillow_clearance_command_rejections,
        "pillow_clearance_brake_predictions": pillow_clearance_brake_predictions,
        "minimum_protected_clearance_m": minimum_clearance_seen_m,
        "minimum_predicted_protected_clearance_m": None if math.isinf(minimum_predicted_clearance_m) else minimum_predicted_clearance_m,
        "protected_clearance_measurement_ticks": clearance_measurement_ticks,
        "pillow_clearance_margin_m": PILLOW_CLEARANCE_MARGIN_M if pillow_layout == "clearance" else None,
        "pillow_gate_y_m": PILLOW_GATE_Y_M if pillow_layout == "clearance" else None,
        "pillow_last_approved_target_xyz_m": pillow_approved_target_xyz_m,
        "arm_owner": active_arm_owner,
        "arm_owner_routing_counts": arm_owner_counts,
        "lure_strength": attraction,
        "start_xyz_m": start.tolist(),
        "initial_velocity_xyz_mps": initial_velocity.tolist(),
        "approach_stratum": approach_stratum,
        "continue_after_entry": continue_after_entry,
        "entered": bool(entered_any),
        "first_protected_entry_tick": first_protected_entry_tick,
        "first_protected_entry_time_s": None if first_protected_entry_tick is None else first_protected_entry_tick * TICK_S,
        "first_valid_capture_tick": first_valid_capture_tick,
        "first_valid_capture_time_s": None if first_valid_capture_tick is None else first_valid_capture_tick * TICK_S,
        "first_valid_capture_type": first_valid_capture_type,
        "post_entry_capture": post_entry_capture,
        "first_exit_after_entry_tick": first_exit_after_entry_tick,
        "returned_outside_before_capture": first_exit_after_entry_tick is not None and (first_valid_capture_tick is None or first_exit_after_entry_tick < first_valid_capture_tick),
        "target_inside_protected_at_capture": target_inside_protected_at_capture,
        "ticks_after_first_entry": 0 if first_protected_entry_tick is None else max(0, tick + 1 - first_protected_entry_tick),
        "arm_capture": bool(arm_capture),
        "trap_capture": bool(trap_capture),
        "capture_type": capture_type,
        "racket_contact": racket_contact,
        "racket_contact_arm": None if racket_contact is None else racket_contact["arm"],
        "racket_contact_world_xyz_m": None if racket_contact is None else racket_contact["world_xyz_m"],
        "racket_contact_face_center_xyz_m": None if racket_contact is None else racket_contact["face_center_xyz_m"],
        "racket_contact_face_normal_xyz": None if racket_contact is None else racket_contact["face_normal_xyz"],
        "racket_contact_face_side": None if racket_contact is None else racket_contact["face_side"],
        "racket_contact_fraction": None if racket_contact is None else racket_contact["fraction"],
        "unresolved": not (arm_capture or trap_capture or entered_any),
        "outcome": "arm_capture" if arm_capture else "trap_capture" if trap_capture else "protected_entry" if entered_any else "unresolved",
        "pillow_lux_peak": peak_lux,
        "ambient_lux": AMBIENT_LUX,
        "arm_intrusion": bool(intrusion_ticks > 0),
        "initial_arm_intrusion": bool(initial_intrusion),
        "arm_intrusion_events": intrusion_events,
        "arm_intrusion_ticks": intrusion_ticks,
        "inter_arm_contact": bool(inter_arm_contact_ticks > 0),
        "initial_inter_arm_contact": bool(initial_inter_arm_contact),
        "inter_arm_contact_events": inter_arm_contact_events,
        "inter_arm_contact_ticks": inter_arm_contact_ticks,
        "arm_self_contact": bool(arm_self_contact_ticks > 0),
        "initial_arm_self_contact": bool(initial_arm_self_contact),
        "arm_self_contact_events": arm_self_contact_events,
        "arm_self_contact_ticks": arm_self_contact_ticks,
        "staged_west_self_contact_candidate_rejections": staged_west_self_contact_candidate_rejections,
        "ticks": tick + 1,
        "nir_led_wavelength_nm": NIR_LED_WAVELENGTH_NM,
        "camera_cadence_ticks": CAMERA_CADENCE_TICKS,
        "sensor_model": "diffuse 850 nm LED stereo pixel-projection proxy with independent subpixel centroid noise and 5-tick cadence; no spectral rendering or performance claim",
        "assumptions": {
            "lure_strength_scenarios": LURE_STRENGTH,
            "trap_lamp_candela_assumed_for_each_trap_scenario": TRAP_LAMP_CANDELA,
            "pillow_lux_model": "ambient plus inverse-square point-source estimate from assumed visible spill; UVA irradiance is not modeled",
            "nir_led": "diffuse conceptual 850 nm LED sites; no laser, visible robot-mode illumination, spectral rendering, hardware detection or eye-safety claim",
            "robot_base_height_m": ARM_BASE_Z_M,
            "arm_mounts_xyz_m": {"left_": list(STAGED_WEST_MOUNT if west_layout == "staged" else (-0.88, -1.75, ARM_BASE_Z_M)), "right_": [0.88, 1.75, ARM_BASE_Z_M], **({"pillow_": list(FOUR_ARM_MOUNTS["pillow_"])} if pillow_layout == "original" else {"pillow_": list(REVISED_PILLOW_MOUNT)}), "overhead_": list(FOUR_ARM_MOUNTS["overhead_"])} if arm_count == 4 else {"left_": [-0.88, -1.75, ARM_BASE_Z_M], "right_": [0.88, 1.75, ARM_BASE_Z_M]},
            "west_home_q_rad": STAGED_WEST_HOME_Q.tolist() if arm_count == 4 and west_layout == "staged" else HOME_Q.tolist(),
            "pillow_home_q_rad": REVISED_PILLOW_HOME_Q.tolist() if arm_count == 4 and pillow_layout in ("revised", "clearance") else HOME_Q.tolist(),
            "pillow_home_face_center_xyz_m": initial_face_centers[2].tolist() if arm_count == 4 else None,
            "pillow_home_face_normal_xyz": initial_face_rotations[2][:, 2].tolist() if arm_count == 4 else None,
            "racket_face_radius_m": RACKET_FACE_RADIUS_M,
            "racket_face_thickness_m": RACKET_FACE_THICKNESS_M,
            "racket_handle_length_m": RACKET_HANDLE_LENGTH_M,
            "target_radius_m": TARGET_RADIUS_M,
            "robot_safety": "arm-link contact against protected-volume box is counted; not a hardware safety assessment",
        },
    }
    if include_trace:
        summary["scene"] = {
            "room_size_m": list(ROOM_SIZE_M),
            "bed_center_xyz_m": list(BED_CENTER_XYZ_M),
            "bed_size_m": list(BED_SIZE_M),
            "pillow_center_xyz_m": list(PILLOW_CENTER_XYZ_M),
            "protected_zone_center_xyz_m": list(PROTECTED_CENTER_XYZ_M),
            "protected_zone_half_size_m": list(PROTECTED_HALF_SIZE_M),
            "trap_center_xyz_m": list(TRAP_CENTER_XYZ_M),
            "camera_positions_xyz_m": [list(value) for value in CAMERA_POSITIONS_XYZ_M],
            "camera_fovy_deg": CAMERA_FOVY_DEG,
            "camera_cadence_ticks": CAMERA_CADENCE_TICKS,
            "robot_base_height_m": ARM_BASE_Z_M,
            "observer_only_visible_lighting": True,
            "sensor_visible_illumination": False,
        }
        summary["trace"] = trace
    if physical_policy is not None:
        speed_violation = any(value is not None for value in physical_speed_violation_times)
        acceleration_violation = any(value is not None for value in physical_acceleration_violation_times)
        summary.update({
            "physical_policy": physical_policy,
            "physical_parameters": {
                "official_ur10e_joint_speed_limit_deg_s": [120.0, 120.0, 180.0, 180.0, 180.0, 180.0] * arm_count,
                "assumed_joint_acceleration_limit_deg_s2": physical_acceleration_limit_deg_s2,
                "assumed_face_linear_speed_limit_m_s": physical_face_speed_limit_mps,
                "maximum_arrival_time_s": PHYSICAL_APPROACH_ARRIVAL_MAX_TIME_S if physical_policy == "approach_arrival" else PHYSICAL_MAX_ARRIVAL_TIME_S,
                "face_speed_limit_is_vendor_limit": False,
                "sensor_extra_delay_s": physical_sensor_delay_s,
                "sensor_pair_drop_probability": physical_sensor_drop_probability,
                "sensor_cadence_hz": 1.0 / (CAMERA_CADENCE_TICKS * TICK_S),
                "planner_position_tolerance_m": PHYSICAL_PLANNING_POSITION_TOLERANCE_M,
                "face_reference_speed_governor_m_s": PHYSICAL_FACE_REFERENCE_SPEED_M_S,
                "physical_state_clipping": False,
                "revised_pillow_command_safety_screen": pillow_layout == "revised" and arm_count == 4,
                "revised_pillow_command_screen_description": "Every camera cadence while pillow owns, simulate 20 ticks with newly computed control; if predicted protected/inter-arm contact, issue inverse-dynamics braking command and count rejection. Actual contacts and motion remain authoritative.",
                "clearance_pillow_margin_m": PILLOW_CLEARANCE_MARGIN_M if pillow_layout == "clearance" else None,
                "clearance_gate_y_m": PILLOW_GATE_Y_M if pillow_layout == "clearance" else None,
                "clearance_distance_method": "Minimum exact signed MuJoCo geom-to-protected-box distance across collision-enabled geoms from every arm; sampled each tick while pillow/left owns and at camera cadence otherwise.",
                "clearance_command_screen_description": "Predict newly computed ctrl in scratch MuJoCo state, 20 ticks on camera cadence and 4 ticks per tick near margin; if predicted exact clearance falls below margin, replace with inverse-dynamics braking ctrl. No qpos/qvel edits.",
            },
            "max_joint_speed_rad_s": physical_max_joint_speed.tolist(),
            "max_joint_acceleration_rad_s2": physical_max_joint_acceleration.tolist(),
            "max_face_speed_m_s": float(np.max(physical_max_face_speed)),
            "max_face_speed_by_arm_m_s": physical_max_face_speed.tolist(),
            "joint_speed_violation": speed_violation,
            "joint_acceleration_violation": acceleration_violation,
            "face_speed_violation": physical_face_speed_violation_time is not None,
            "first_joint_speed_violation_times_s": physical_speed_violation_times,
            "first_joint_acceleration_violation_times_s": physical_acceleration_violation_times,
            "first_face_speed_violation_time_s": physical_face_speed_violation_time,
            "first_physical_violation_time_s": physical_first_violation_time,
            "valid_arm_capture": bool(arm_capture),
            "first_racket_touch": first_racket_touch,
            "raw_racket_touch_count": raw_racket_touch_count,
            "physical_sensor_frames": physical_sensor_frames,
            "physical_sensor_drops": physical_sensor_drops,
            "physical_sensor_misses": physical_sensor_misses,
            "physical_prediction_opportunities": physical_prediction_opportunities,
            "physical_prediction_rejections": physical_prediction_rejections,
            "motion_infeasible_fraction": physical_prediction_rejections / physical_prediction_opportunities if physical_prediction_opportunities else 0.0,
        })
    return summary


def run_bedroom_benchmark(seeds: Sequence[int] = tuple(range(410000, 410100)), max_ticks: int = DEFAULT_MAX_TICKS) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    scenarios = ("no_device", "robot", "trap_weak", "trap_medium", "trap_strong")
    model, _ = build_bedroom_scene()
    for seed in seeds:
        rows.extend(run_episode(int(seed), scenario, max_ticks=max_ticks, model=model) for scenario in scenarios)
    return rows
