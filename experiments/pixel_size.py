import math

import mujoco
import numpy as np

_CAMERA = "cam"
_BODY = "target"
_DEFAULT_THRESHOLD = 8
_EXTENT_M = 4.0
_MAX_OFFSCREEN_HEIGHT = 1080
_MAX_OFFSCREEN_WIDTH = 1920
_BACKGROUND = "1 1 1"
_SPHERE_RGBA = "0 0 0 1"
_FOV_DEGREES = (30.0, 45.0, 60.0)
_SIZES = ((640, 360), (1280, 720), (1920, 1080))
_DISTANCES_M = (0.5, 1.0, 1.5, 2.0)
_DEFAULT_RADIUS_M = 0.0015


def _model(
    fov_deg: float,
    width_px: int,
    height_px: int,
    distance_m: float,
    sphere_radius_m: float,
    with_sphere: bool,
) -> mujoco.MjModel:
    sphere = (
        f'<body name="{_BODY}" pos="0 0 {-distance_m}">'
        f'<geom type="sphere" size="{sphere_radius_m}" rgba="{_SPHERE_RGBA}"/>'
        "</body>"
        if with_sphere
        else ""
    )
    xml = f"""
<mujoco>
  <visual>
    <global offwidth="{max(width_px, _MAX_OFFSCREEN_WIDTH)}" offheight="{max(height_px, _MAX_OFFSCREEN_HEIGHT)}"/>
    <headlight ambient="0 0 0" diffuse="0 0 0" specular="0 0 0"/>
  </visual>
  <statistic center="0 0 0" extent="{_EXTENT_M}"/>
  <asset>
    <texture name="background" type="skybox" builtin="flat" rgb1="{_BACKGROUND}" rgb2="{_BACKGROUND}" width="32" height="32"/>
  </asset>
  <worldbody>
    <camera name="{_CAMERA}" pos="0 0 0" xyaxes="1 0 0 0 1 0" fovy="{fov_deg}"/>
    {sphere}
  </worldbody>
</mujoco>
"""
    return mujoco.MjModel.from_xml_string(xml)


def _focal_px(fov_deg: float, height_px: int) -> float:
    return (height_px / 2.0) / math.tan(math.radians(fov_deg) / 2.0)


def _differing_pixels(first: np.ndarray, second: np.ndarray, threshold: int) -> np.ndarray:
    difference = np.abs(first.astype(np.int16) - second.astype(np.int16))
    return np.any(difference > threshold, axis=2)


def _validate(
    fov_deg: float,
    width_px: int,
    height_px: int,
    distance_m: float,
    sphere_radius_m: float,
    threshold: int,
) -> None:
    if not 0 < fov_deg < 180:
        raise ValueError("fov_deg must lie strictly between 0 and 180")
    if width_px < 1:
        raise ValueError("width_px must be at least 1")
    if height_px < 1:
        raise ValueError("height_px must be at least 1")
    if sphere_radius_m <= 0:
        raise ValueError("sphere_radius_m must be positive")
    if distance_m <= sphere_radius_m:
        raise ValueError("distance_m must exceed sphere_radius_m")
    if not 0 <= threshold <= 254:
        raise ValueError("threshold must lie between 0 and 254")


def _counts(
    fov_deg: float,
    width_px: int,
    height_px: int,
    distance_m: float,
    sphere_radius_m: float,
    offsets: tuple[tuple[float, float], ...],
    threshold: int,
) -> list[int]:
    with_sphere = _model(fov_deg, width_px, height_px, distance_m, sphere_radius_m, True)
    without_sphere = _model(fov_deg, width_px, height_px, distance_m, sphere_radius_m, False)
    body_id = mujoco.mj_name2id(with_sphere, mujoco.mjtObj.mjOBJ_BODY, _BODY)
    sphere_data = mujoco.MjData(with_sphere)
    empty_data = mujoco.MjData(without_sphere)
    mujoco.mj_forward(without_sphere, empty_data)
    metres_per_pixel = distance_m / _focal_px(fov_deg, height_px)
    counts: list[int] = []
    with (
        mujoco.Renderer(with_sphere, height_px, width_px) as sphere_renderer,
        mujoco.Renderer(without_sphere, height_px, width_px) as empty_renderer,
    ):
        empty_renderer.update_scene(empty_data, camera=_CAMERA)
        empty = empty_renderer.render()
        for right_px, down_px in offsets:
            with_sphere.body_pos[body_id] = (
                right_px * metres_per_pixel,
                -down_px * metres_per_pixel,
                -distance_m,
            )
            mujoco.mj_forward(with_sphere, sphere_data)
            sphere_renderer.update_scene(sphere_data, camera=_CAMERA)
            counts.append(int(np.count_nonzero(_differing_pixels(sphere_renderer.render(), empty, threshold))))
    return counts


def measure(
    fov_deg: float,
    width_px: int,
    height_px: int,
    distance_m: float,
    sphere_radius_m: float = _DEFAULT_RADIUS_M,
    offset_px: tuple[float, float] = (0.0, 0.0),
    threshold: int = _DEFAULT_THRESHOLD,
) -> int:
    _validate(fov_deg, width_px, height_px, distance_m, sphere_radius_m, threshold)
    return _counts(
        fov_deg, width_px, height_px, distance_m, sphere_radius_m, (offset_px,), threshold
    )[0]


def measure_over_offsets(
    fov_deg: float,
    width_px: int,
    height_px: int,
    distance_m: float,
    sphere_radius_m: float = _DEFAULT_RADIUS_M,
    grid: int = 4,
    threshold: int = _DEFAULT_THRESHOLD,
) -> tuple[int, float, int]:
    if grid < 1:
        raise ValueError("grid must be at least 1")
    _validate(fov_deg, width_px, height_px, distance_m, sphere_radius_m, threshold)
    offsets = tuple((column / grid, row / grid) for row in range(grid) for column in range(grid))
    counts = _counts(fov_deg, width_px, height_px, distance_m, sphere_radius_m, offsets, threshold)
    ordered = sorted(counts)
    middle = len(ordered) // 2
    if len(ordered) % 2 == 0:
        median = (ordered[middle - 1] + ordered[middle]) / 2.0
    else:
        median = float(ordered[middle])
    return ordered[0], median, ordered[-1]


def _expected_disc_area_px(fov_deg: float, height_px: int, distance_m: float, sphere_radius_m: float) -> float:
    radius_px = _focal_px(fov_deg, height_px) * math.tan(math.asin(sphere_radius_m / distance_m))
    return math.pi * radius_px * radius_px


def _main() -> None:
    header = (
        f"{'fov_deg':>8} {'width':>5} {'height':>6} {'distance_m':>10} {'measured_px':>11} {'expected_px':>11}"
        f" {'min_px':>7} {'median_px':>10} {'max_px':>7} {'min_px_t64':>11}"
    )
    print(header)
    for fov_deg in _FOV_DEGREES:
        for width_px, height_px in _SIZES:
            for distance_m in _DISTANCES_M:
                measured = measure(fov_deg, width_px, height_px, distance_m)
                expected = _expected_disc_area_px(fov_deg, height_px, distance_m, _DEFAULT_RADIUS_M)
                lowest, median, highest = measure_over_offsets(fov_deg, width_px, height_px, distance_m)
                lowest_t64 = measure_over_offsets(fov_deg, width_px, height_px, distance_m, threshold=64)[0]
                print(
                    f"{fov_deg:>8.1f} {width_px:>5} {height_px:>6} {distance_m:>10.1f}"
                    f" {measured:>11} {expected:>11.1f} {lowest:>7} {median:>10.1f} {highest:>7}"
                    f" {lowest_t64:>11}"
                )


if __name__ == "__main__":
    _main()
