import math

from swatter.contracts import Mat3, SwatterPose, Vec3


def _finite(values: tuple[float, ...]) -> bool:
    return all(math.isfinite(value) for value in values)


def _matrix_values(matrix: Mat3) -> tuple[float, ...]:
    return tuple(value for row in matrix for value in row)


def _determinant(matrix: Mat3) -> float:
    a, b, c = matrix
    return (
        a[0] * (b[1] * c[2] - b[2] * c[1])
        - a[1] * (b[0] * c[2] - b[2] * c[0])
        + a[2] * (b[0] * c[1] - b[1] * c[0])
    )


def _valid_rotation(matrix: Mat3) -> bool:
    if not _finite(_matrix_values(matrix)):
        return False
    for i in range(3):
        for j in range(3):
            dot = sum(matrix[i][k] * matrix[j][k] for k in range(3))
            if abs(dot - (1.0 if i == j else 0.0)) > 1e-6:
                return False
    return abs(_determinant(matrix) - 1.0) <= 1e-6


def _matrix_to_quaternion(matrix: Mat3) -> tuple[float, float, float, float]:
    m00, m01, m02 = matrix[0]
    m10, m11, m12 = matrix[1]
    m20, m21, m22 = matrix[2]
    trace = m00 + m11 + m22
    if trace > 0.0:
        scale = math.sqrt(trace + 1.0) * 2.0
        q = (0.25 * scale, (m21 - m12) / scale, (m02 - m20) / scale, (m10 - m01) / scale)
    elif m00 > m11 and m00 > m22:
        scale = math.sqrt(1.0 + m00 - m11 - m22) * 2.0
        q = ((m21 - m12) / scale, 0.25 * scale, (m01 + m10) / scale, (m02 + m20) / scale)
    elif m11 > m22:
        scale = math.sqrt(1.0 + m11 - m00 - m22) * 2.0
        q = ((m02 - m20) / scale, (m01 + m10) / scale, 0.25 * scale, (m12 + m21) / scale)
    else:
        scale = math.sqrt(1.0 + m22 - m00 - m11) * 2.0
        q = ((m10 - m01) / scale, (m02 + m20) / scale, (m12 + m21) / scale, 0.25 * scale)
    length = math.sqrt(sum(component * component for component in q))
    return tuple(component / length for component in q)


def _slerp(
    first: tuple[float, float, float, float],
    second: tuple[float, float, float, float],
    amount: float,
) -> tuple[float, float, float, float]:
    dot = sum(a * b for a, b in zip(first, second))
    if dot < 0.0:
        second = tuple(-component for component in second)
        dot = -dot
    dot = min(1.0, max(-1.0, dot))
    if dot > 0.9995:
        q = tuple(a + amount * (b - a) for a, b in zip(first, second))
        length = math.sqrt(sum(component * component for component in q))
        return tuple(component / length for component in q)
    angle = math.acos(dot)
    sine = math.sin(angle)
    first_weight = math.sin((1.0 - amount) * angle) / sine
    second_weight = math.sin(amount * angle) / sine
    return tuple(first_weight * a + second_weight * b for a, b in zip(first, second))


def _quaternion_to_matrix(q: tuple[float, float, float, float]) -> Mat3:
    w, x, y, z = q
    return (
        (1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)),
        (2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)),
        (2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)),
    )


def swept_hit_reference(
    p0_world_m: Vec3,
    p1_world_m: Vec3,
    pose0: SwatterPose,
    pose1: SwatterPose,
    half_extents_m: Vec3,
) -> bool:
    numeric_values = (
        *p0_world_m,
        *p1_world_m,
        *pose0.center_world_m,
        *pose1.center_world_m,
        *half_extents_m,
        *_matrix_values(pose0.rot_world_from_swatter),
        *_matrix_values(pose1.rot_world_from_swatter),
        pose0.tick,
        pose1.tick,
    )
    if not _finite(numeric_values):
        raise ValueError("all numeric inputs must be finite")
    if any(extent <= 0.0 for extent in half_extents_m):
        raise ValueError("half extents must be positive")
    if not _valid_rotation(pose0.rot_world_from_swatter) or not _valid_rotation(pose1.rot_world_from_swatter):
        raise ValueError("rotations must be proper rotation matrices")

    quaternion0 = _matrix_to_quaternion(pose0.rot_world_from_swatter)
    quaternion1 = _matrix_to_quaternion(pose1.rot_world_from_swatter)
    for sample in range(4096):
        amount = sample / 4095.0
        point = tuple(p0_world_m[i] + amount * (p1_world_m[i] - p0_world_m[i]) for i in range(3))
        center = tuple(
            pose0.center_world_m[i] + amount * (pose1.center_world_m[i] - pose0.center_world_m[i])
            for i in range(3)
        )
        rotation = _quaternion_to_matrix(_slerp(quaternion0, quaternion1, amount))
        relative = tuple(point[i] - center[i] for i in range(3))
        local = tuple(sum(rotation[j][i] * relative[j] for j in range(3)) for i in range(3))
        if all(abs(local[i]) <= half_extents_m[i] for i in range(3)):
            return True
    return False
