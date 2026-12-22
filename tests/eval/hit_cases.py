import math

import numpy as np
from hypothesis import strategies as st

from swatter.contracts import Mat3, SwatterPose, Vec3

H: Vec3 = (0.10, 0.125, 0.01)
THIN: Vec3 = (0.10, 0.01, 0.01)
O: Vec3 = (0.0, 0.0, 0.0)
X_AXIS: Vec3 = (1.0, 0.0, 0.0)
Z_AXIS: Vec3 = (0.0, 0.0, 1.0)
GRAZE_BAND_M = 1e-3
PATH_SAMPLES = 8001
HIT_RESOLUTION_M = 1e-8
COORDINATE_LIMIT_M = 100.0
HALF_EXTENT_MIN_M = 1e-3
HALF_EXTENT_MAX_M = 10.0
MAX_TURN_RAD = 3.1
BOX_AXES: tuple[Vec3, Vec3, Vec3] = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))


def corner_radius(half_extents_m: Vec3, axis_index: int) -> float:
    first, second = [half_extents_m[index] for index in range(3) if index != axis_index]
    return math.hypot(first, second)


def corner_direction(half_extents_m: Vec3, axis_index: int) -> Vec3:
    direction = [0.0, 0.0, 0.0]
    for index in range(3):
        if index != axis_index:
            direction[index] = half_extents_m[index] / corner_radius(half_extents_m, axis_index)
    return (direction[0], direction[1], direction[2])


def _to_vec3(values) -> Vec3:
    return (float(values[0]), float(values[1]), float(values[2]))


def _to_mat3(matrix) -> Mat3:
    return (_to_vec3(matrix[0]), _to_vec3(matrix[1]), _to_vec3(matrix[2]))


def _cross_matrix(axis_unit):
    x, y, z = axis_unit
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])


def rotation(axis: Vec3, angle_rad: float) -> Mat3:
    axis_unit = np.asarray(axis, dtype=float) / np.linalg.norm(axis)
    k = _cross_matrix(axis_unit)
    return _to_mat3(np.eye(3) + math.sin(angle_rad) * k + (1.0 - math.cos(angle_rad)) * (k @ k))


def pose(center: Vec3, yaw_rad: float = 0.0) -> SwatterPose:
    return SwatterPose(0, _to_vec3(center), rotation(Z_AXIS, yaw_rad))


def pose_about(center: Vec3, axis: Vec3, angle_rad: float) -> SwatterPose:
    return SwatterPose(0, _to_vec3(center), rotation(axis, angle_rad))


def compose(left: Mat3, right: Mat3) -> Mat3:
    return _to_mat3(np.asarray(left) @ np.asarray(right))


def apply(rot: Mat3, offset: Vec3, point: Vec3) -> Vec3:
    return _to_vec3(np.asarray(rot) @ np.asarray(point) + np.asarray(offset))


def transform_pose(rot: Mat3, offset: Vec3, original: SwatterPose) -> SwatterPose:
    return SwatterPose(
        original.tick,
        apply(rot, offset, original.center_world_m),
        compose(rot, original.rot_world_from_swatter),
    )


def scale_pose(factor: float, original: SwatterPose) -> SwatterPose:
    return SwatterPose(original.tick, scale_vec(factor, original.center_world_m), original.rot_world_from_swatter)


def scale_vec(factor: float, vector: Vec3) -> Vec3:
    return (factor * vector[0], factor * vector[1], factor * vector[2])


def _relative_axis_angle(rot0: Mat3, rot1: Mat3):
    relative = np.asarray(rot0).T @ np.asarray(rot1)
    twice_sin_axis = np.array(
        [
            relative[2, 1] - relative[1, 2],
            relative[0, 2] - relative[2, 0],
            relative[1, 0] - relative[0, 1],
        ]
    )
    twice_sin = float(np.linalg.norm(twice_sin_axis))
    twice_cos = float(np.trace(relative)) - 1.0
    angle = math.atan2(twice_sin, twice_cos)
    if angle > MAX_TURN_RAD:
        raise ValueError("turn between poses is outside the oracle domain")
    if twice_sin == 0.0:
        return np.array([0.0, 0.0, 1.0]), 0.0
    return twice_sin_axis / twice_sin, angle


def midpoint(p0: Vec3, p1: Vec3) -> Vec3:
    return _to_vec3((np.asarray(p0) + np.asarray(p1)) / 2.0)


def midpose(pose0: SwatterPose, pose1: SwatterPose) -> SwatterPose:
    axis, angle = _relative_axis_angle(pose0.rot_world_from_swatter, pose1.rot_world_from_swatter)
    return SwatterPose(
        pose0.tick,
        midpoint(pose0.center_world_m, pose1.center_world_m),
        compose(pose0.rot_world_from_swatter, rotation(_to_vec3(axis), angle / 2.0)),
    )


def interpolate_pose(pose0: SwatterPose, pose1: SwatterPose, fraction: float) -> SwatterPose:
    axis, angle = _relative_axis_angle(pose0.rot_world_from_swatter, pose1.rot_world_from_swatter)
    center = (1.0 - fraction) * np.asarray(pose0.center_world_m) + fraction * np.asarray(pose1.center_world_m)
    return SwatterPose(
        pose0.tick,
        _to_vec3(center),
        compose(pose0.rot_world_from_swatter, rotation(_to_vec3(axis), angle * fraction)),
    )


def endpoints_through(point: Vec3, fraction: float, end: Vec3) -> tuple[Vec3, Vec3]:
    start = (np.asarray(point) - fraction * np.asarray(end)) / (1.0 - fraction)
    return _to_vec3(start), end


def _height_that_touches(fraction: float, half_width_m: float, turn_rad: float, face_m: float) -> float:
    angle = fraction * turn_rad
    return (face_m + math.sin(angle) * (2.0 * half_width_m * fraction - half_width_m)) / math.cos(angle)


def tangent_height_below_face(half_extents_m: Vec3, half_width_m: float, turn_rad: float) -> float:
    face_m = -half_extents_m[1]
    low, high = 0.0, 1.0
    for _ in range(200):
        first = low + (high - low) / 3.0
        second = high - (high - low) / 3.0
        if _height_that_touches(first, half_width_m, turn_rad, face_m) < _height_that_touches(
            second, half_width_m, turn_rad, face_m
        ):
            high = second
        else:
            low = first
    coarse = min(
        _height_that_touches(index / 2000.0, half_width_m, turn_rad, face_m) for index in range(2001)
    )
    return min(coarse, _height_that_touches((low + high) / 2.0, half_width_m, turn_rad, face_m))


def path_in_swatter_frame(p0: Vec3, p1: Vec3, pose0: SwatterPose, pose1: SwatterPose, samples: int):
    s = np.linspace(0.0, 1.0, samples)[:, None]
    point = (1.0 - s) * np.asarray(p0) + s * np.asarray(p1)
    center = (1.0 - s) * np.asarray(pose0.center_world_m) + s * np.asarray(pose1.center_world_m)
    in_start_frame = (point - center) @ np.asarray(pose0.rot_world_from_swatter)
    axis, angle = _relative_axis_angle(pose0.rot_world_from_swatter, pose1.rot_world_from_swatter)
    first = np.cross(axis, in_start_frame)
    second = np.cross(axis, first)
    return in_start_frame - np.sin(s * angle) * first + (1.0 - np.cos(s * angle)) * second


def signed_distance_to_box(points, half_extents_m: Vec3):
    excess = np.abs(points) - np.asarray(half_extents_m)
    outside = np.linalg.norm(np.maximum(excess, 0.0), axis=1)
    inside = np.minimum(np.max(excess, axis=1), 0.0)
    return outside + inside


def min_signed_distance(
    p0: Vec3,
    p1: Vec3,
    pose0: SwatterPose,
    pose1: SwatterPose,
    half_extents_m: Vec3,
    samples: int = PATH_SAMPLES,
) -> float:
    path = path_in_swatter_frame(p0, p1, pose0, pose1, samples)
    return float(np.min(signed_distance_to_box(path, half_extents_m)))


def random_case(rng):
    p0 = _to_vec3(rng.uniform(-0.4, 0.4, 3))
    p1 = _to_vec3(rng.uniform(-0.4, 0.4, 3))
    start_rot = rotation(_to_vec3(rng.normal(size=3)), float(rng.uniform(-math.pi, math.pi)))
    turn = rotation(_to_vec3(rng.normal(size=3)), float(rng.uniform(-2.5, 2.5)))
    pose0 = SwatterPose(0, _to_vec3(rng.uniform(-0.3, 0.3, 3)), start_rot)
    pose1 = SwatterPose(1, _to_vec3(rng.uniform(-0.3, 0.3, 3)), compose(start_rot, turn))
    return p0, p1, pose0, pose1


coordinate = st.floats(-0.4, 0.4, allow_nan=False, allow_infinity=False)
center_coordinate = st.floats(-0.3, 0.3, allow_nan=False, allow_infinity=False)
points = st.tuples(coordinate, coordinate, coordinate)
centers = st.tuples(center_coordinate, center_coordinate, center_coordinate)
axes = st.tuples(st.floats(-1.0, 1.0), st.floats(-1.0, 1.0), st.floats(-1.0, 1.0)).filter(
    lambda axis: math.sqrt(axis[0] ** 2 + axis[1] ** 2 + axis[2] ** 2) > 0.1
)
rotations = st.builds(rotation, axes, st.floats(-math.pi, math.pi))
turns = st.builds(rotation, axes, st.floats(-2.5, 2.5))


@st.composite
def pose_pairs(draw):
    start_rot = draw(rotations)
    pose0 = SwatterPose(0, draw(centers), start_rot)
    pose1 = SwatterPose(1, draw(centers), compose(start_rot, draw(turns)))
    return pose0, pose1


@st.composite
def cases(draw):
    pose0, pose1 = draw(pose_pairs())
    return draw(points), draw(points), pose0, pose1


@st.composite
def points_inside(draw, target: SwatterPose, half_extents_m: Vec3):
    local = tuple(draw(st.floats(-0.99 * extent, 0.99 * extent)) for extent in half_extents_m)
    return apply(target.rot_world_from_swatter, target.center_world_m, _to_vec3(local))
