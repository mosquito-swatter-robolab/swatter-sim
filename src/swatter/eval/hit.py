import math

from swatter.contracts import Mat3, SwatterPose, Vec3

_COORDINATE_LIMIT_M = 100.0
_HALF_EXTENT_MIN_M = 1e-3
_HALF_EXTENT_MAX_M = 10.0
_ROTATION_TOLERANCE = 1e-12
_ROTATION_ENTRY_LIMIT = 1.0 + 1e-9
_DEVIATION_TARGET_FRACTION = 0.25
_DEVIATION_FLOOR_M = 1e-9
_ROUNDING_SLACK_M = 5e-10
_TURN_LIMIT_RAD = 3.1

_HIT = 1
_MISS = -1
_UNDECIDED = 0


def _dot(left: Vec3, right: Vec3) -> float:
    return left[0] * right[0] + left[1] * right[1] + left[2] * right[2]


def _cross(left: Vec3, right: Vec3) -> Vec3:
    return (
        left[1] * right[2] - left[2] * right[1],
        left[2] * right[0] - left[0] * right[2],
        left[0] * right[1] - left[1] * right[0],
    )


def _add(left: Vec3, right: Vec3) -> Vec3:
    return (left[0] + right[0], left[1] + right[1], left[2] + right[2])


def _subtract(left: Vec3, right: Vec3) -> Vec3:
    return (left[0] - right[0], left[1] - right[1], left[2] - right[2])


def _scale(vector: Vec3, factor: float) -> Vec3:
    return (vector[0] * factor, vector[1] * factor, vector[2] * factor)


def _norm(vector: Vec3) -> float:
    return math.sqrt(_dot(vector, vector))


def _transform(matrix: Mat3, vector: Vec3) -> Vec3:
    return (
        _dot(matrix[0], vector),
        _dot(matrix[1], vector),
        _dot(matrix[2], vector),
    )


def _transpose(matrix: Mat3) -> Mat3:
    return (
        (matrix[0][0], matrix[1][0], matrix[2][0]),
        (matrix[0][1], matrix[1][1], matrix[2][1]),
        (matrix[0][2], matrix[1][2], matrix[2][2]),
    )


def _compose(left: Mat3, right: Mat3) -> Mat3:
    columns = _transpose(right)
    return (
        (_dot(left[0], columns[0]), _dot(left[0], columns[1]), _dot(left[0], columns[2])),
        (_dot(left[1], columns[0]), _dot(left[1], columns[1]), _dot(left[1], columns[2])),
        (_dot(left[2], columns[0]), _dot(left[2], columns[1]), _dot(left[2], columns[2])),
    )


def _as_float(value: float, message: str) -> float:
    try:
        number = float(value)
    except (OverflowError, TypeError, ValueError):
        raise ValueError(message) from None
    if not math.isfinite(number):
        raise ValueError(message)
    return number


def _as_vector(vector: Vec3, message: str) -> Vec3:
    try:
        first, second, third = vector
    except (TypeError, ValueError):
        raise ValueError(message) from None
    return (
        _as_float(first, message),
        _as_float(second, message),
        _as_float(third, message),
    )


def _read_pose(pose: SwatterPose) -> tuple[Vec3, Mat3]:
    try:
        return pose.center_world_m, pose.rot_world_from_swatter
    except AttributeError:
        raise ValueError("every pose must provide a centre and a rotation") from None


def _as_rotation(rows: Mat3) -> Mat3:
    try:
        first, second, third = rows
    except (TypeError, ValueError):
        raise ValueError("every rotation must have three rows") from None
    converted = (
        _as_vector(first, "every rotation entry must be finite"),
        _as_vector(second, "every rotation entry must be finite"),
        _as_vector(third, "every rotation entry must be finite"),
    )
    for row in converted:
        for entry in row:
            if abs(entry) > _ROTATION_ENTRY_LIMIT:
                raise ValueError("every rotation entry must be within the rotation range")
    if not _proper_rotation(converted):
        raise ValueError("every rotation must be orthonormal with determinant one")
    return converted


def _proper_rotation(matrix: Mat3) -> bool:
    rows = matrix
    for row_index in range(3):
        for column_index in range(3):
            expected = 1.0 if row_index == column_index else 0.0
            if abs(_dot(rows[row_index], rows[column_index]) - expected) > _ROTATION_TOLERANCE:
                return False
    determinant = _dot(rows[0], _cross(rows[1], rows[2]))
    return abs(determinant - 1.0) <= _ROTATION_TOLERANCE


def _validate(
    p0_world_m: Vec3,
    p1_world_m: Vec3,
    pose0: SwatterPose,
    pose1: SwatterPose,
    half_extents_m: Vec3,
) -> tuple[Vec3, Vec3, Vec3, Vec3, Mat3, Mat3, Vec3]:
    center0_world_m, rot0_world_from_swatter = _read_pose(pose0)
    center1_world_m, rot1_world_from_swatter = _read_pose(pose1)
    points = (
        _as_vector(p0_world_m, "every coordinate must be finite"),
        _as_vector(p1_world_m, "every coordinate must be finite"),
        _as_vector(center0_world_m, "every coordinate must be finite"),
        _as_vector(center1_world_m, "every coordinate must be finite"),
    )
    for vector in points:
        if max(abs(vector[0]), abs(vector[1]), abs(vector[2])) > _COORDINATE_LIMIT_M:
            raise ValueError("every coordinate must be within the coordinate limit")
    half_extents = _as_vector(half_extents_m, "every half extent must be finite")
    for half_extent_m in half_extents:
        if half_extent_m < _HALF_EXTENT_MIN_M or half_extent_m > _HALF_EXTENT_MAX_M:
            raise ValueError("every half extent must be within the half extent range")
    rotation0 = _as_rotation(rot0_world_from_swatter)
    rotation1 = _as_rotation(rot1_world_from_swatter)
    return (
        points[0],
        points[1],
        points[2],
        points[3],
        rotation0,
        rotation1,
        half_extents,
    )


def _relative_axis_angle(rotation0: Mat3, rotation1: Mat3) -> tuple[Vec3, float]:
    relative = _compose(_transpose(rotation0), rotation1)
    r00 = relative[0][0]
    r01 = relative[0][1]
    r02 = relative[0][2]
    r10 = relative[1][0]
    r11 = relative[1][1]
    r12 = relative[1][2]
    r20 = relative[2][0]
    r21 = relative[2][1]
    r22 = relative[2][2]
    trace = r00 + r11 + r22
    if trace > 0.0:
        root = 2.0 * math.sqrt(trace + 1.0)
        w = 0.25 * root
        x = (r21 - r12) / root
        y = (r02 - r20) / root
        z = (r10 - r01) / root
    elif r00 > r11 and r00 > r22:
        root = 2.0 * math.sqrt(max(1.0 + r00 - r11 - r22, 0.0))
        w = (r21 - r12) / root
        x = 0.25 * root
        y = (r01 + r10) / root
        z = (r02 + r20) / root
    elif r11 > r22:
        root = 2.0 * math.sqrt(max(1.0 + r11 - r00 - r22, 0.0))
        w = (r02 - r20) / root
        x = (r01 + r10) / root
        y = 0.25 * root
        z = (r12 + r21) / root
    else:
        root = 2.0 * math.sqrt(max(1.0 + r22 - r00 - r11, 0.0))
        w = (r10 - r01) / root
        x = (r02 + r20) / root
        y = (r12 + r21) / root
        z = 0.25 * root
    quaternion_norm = math.sqrt(w * w + x * x + y * y + z * z)
    w /= quaternion_norm
    x /= quaternion_norm
    y /= quaternion_norm
    z /= quaternion_norm
    if w < 0.0:
        w = -w
        x = -x
        y = -y
        z = -z
    axis_norm = math.sqrt(x * x + y * y + z * z)
    if axis_norm == 0.0:
        return (0.0, 0.0, 1.0), 0.0
    angle_rad = 2.0 * math.atan2(axis_norm, w)
    return (x / axis_norm, y / axis_norm, z / axis_norm), angle_rad


def _rotate_rad(vector: Vec3, axis_unit: Vec3, angle_rad: float) -> Vec3:
    cosine = math.cos(angle_rad)
    sine = math.sin(angle_rad)
    axial = _dot(axis_unit, vector)
    return _add(
        _add(_scale(vector, cosine), _scale(_cross(axis_unit, vector), sine)),
        _scale(axis_unit, axial * (1.0 - cosine)),
    )


def _segment_hits_box(point_a: Vec3, point_b: Vec3, half_extents_m: Vec3) -> bool:
    t_enter = 0.0
    t_exit = 1.0
    for index in range(3):
        start = point_a[index]
        delta = point_b[index] - point_a[index]
        limit = half_extents_m[index]
        if delta == 0.0:
            if start < -limit or start > limit:
                return False
        else:
            t_low = (-limit - start) / delta
            t_high = (limit - start) / delta
            if t_low > t_high:
                t_low, t_high = t_high, t_low
            t_enter = max(t_enter, t_low)
            t_exit = min(t_exit, t_high)
            if t_enter > t_exit:
                return False
    return True


def _piece_verdict(
    s_start: float,
    s_end: float,
    offset_start: Vec3,
    translation: Vec3,
    translation_length: float,
    axis_unit: Vec3,
    turn_rad: float,
    half_extents_m: Vec3,
) -> int:
    span = s_end - s_start
    start = _add(offset_start, _scale(translation, s_start))
    end = _add(offset_start, _scale(translation, s_end))
    reach = max(_norm(start), _norm(end))
    curvature_bound = 2.0 * turn_rad * translation_length + turn_rad * turn_rad * reach
    deviation = curvature_bound * span * span * 0.125
    point_start = _rotate_rad(start, axis_unit, -turn_rad * s_start)
    point_end = _rotate_rad(end, axis_unit, -turn_rad * s_end)
    half_extent_x, half_extent_y, half_extent_z = half_extents_m
    eroded = (
        half_extent_x - deviation,
        half_extent_y - deviation,
        half_extent_z - deviation,
    )
    if min(eroded) > 0.0 and _segment_hits_box(point_start, point_end, eroded):
        return _HIT
    margin = deviation + _ROUNDING_SLACK_M
    grown = (
        half_extent_x + margin,
        half_extent_y + margin,
        half_extent_z + margin,
    )
    if not _segment_hits_box(point_start, point_end, grown):
        return _MISS
    if deviation <= _DEVIATION_FLOOR_M:
        return _HIT
    return _UNDECIDED


def swept_hit(
    p0_world_m: Vec3,
    p1_world_m: Vec3,
    pose0: SwatterPose,
    pose1: SwatterPose,
    half_extents_m: Vec3,
) -> bool:
    (
        p0_world_m,
        p1_world_m,
        center0_world_m,
        center1_world_m,
        rotation0,
        rotation1,
        half_extents_m,
    ) = _validate(p0_world_m, p1_world_m, pose0, pose1, half_extents_m)
    inverse0 = _transpose(rotation0)
    offset_start = _transform(inverse0, _subtract(p0_world_m, center0_world_m))
    offset_end = _transform(inverse0, _subtract(p1_world_m, center1_world_m))
    translation = _subtract(offset_end, offset_start)
    translation_length = _norm(translation)
    reach = _norm(offset_start) + translation_length
    axis_unit, turn_rad = _relative_axis_angle(rotation0, rotation1)
    if turn_rad > _TURN_LIMIT_RAD:
        raise ValueError("the turn between the two poses must be within the turn limit")
    deviation_target = min(half_extents_m) * _DEVIATION_TARGET_FRACTION
    curvature_bound = 2.0 * turn_rad * translation_length + turn_rad * turn_rad * reach
    divisions = max(1, math.ceil(math.sqrt(curvature_bound / (8.0 * deviation_target))))
    levels = max(0, math.ceil(math.log(deviation_target / _DEVIATION_FLOOR_M) / math.log(4.0)))
    span = 1.0 / divisions
    undecided: list[tuple[float, float]] = [
        (index * span, (index + 1) * span) for index in range(divisions)
    ]
    for _level in range(levels + 1):
        remaining: list[tuple[float, float]] = []
        for s_start, s_end in undecided:
            verdict = _piece_verdict(
                s_start,
                s_end,
                offset_start,
                translation,
                translation_length,
                axis_unit,
                turn_rad,
                half_extents_m,
            )
            if verdict == _HIT:
                return True
            if verdict == _UNDECIDED:
                middle = 0.5 * (s_start + s_end)
                remaining.append((s_start, middle))
                remaining.append((middle, s_end))
        if not remaining:
            return False
        undecided = remaining
    return True
