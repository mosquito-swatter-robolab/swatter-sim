import math
import platform
import time

import mujoco
import numpy as np
from mujoco import gl_context

_CAMERA_COUNT = 16
_CAMERA_RING_RADIUS_M = 1.5
_DIFFERENCE_THRESHOLD = 8
_EPISODE_SECONDS = 2.0
_EPISODES = 1000
_EXTENT_M = 4.0
_FOVY_DEG = 45.0
_FRAMES_PER_SECOND = 120.0
_INITIAL_VELOCITY = (0.5, -0.3, 0.2)
_MAX_OFFSCREEN_HEIGHT = 1080
_MAX_OFFSCREEN_WIDTH = 1920
_MOSQUITO_RADIUS_M = 0.0015
_TIMESTEP_S = 0.0005
_BACKGROUND = "1 1 1"
_MOSQUITO_RGBA = "0 0 0 1"
_ACTIVE_CAMERAS = (2, 4, 16)
_SIZES = ((640, 360), (1280, 720), (1920, 1080))
_FRAMES = 500


def _ring_cameras() -> str:
    cameras = []
    for index in range(_CAMERA_COUNT):
        angle = 2.0 * math.pi * index / _CAMERA_COUNT
        x = _CAMERA_RING_RADIUS_M * math.cos(angle)
        y = _CAMERA_RING_RADIUS_M * math.sin(angle)
        cameras.append(
            f'<camera name="cam{index}" pos="{x:.6f} {y:.6f} 0" zaxis="{x:.6f} {y:.6f} 0" fovy="{_FOVY_DEG}"/>'
        )
    return "".join(cameras)


def _model(width_px: int, height_px: int, with_sphere: bool) -> mujoco.MjModel:
    sphere = (
        f'<body name="mosquito" pos="0 0 0"><freejoint/>'
        f'<geom type="sphere" size="{_MOSQUITO_RADIUS_M}" rgba="{_MOSQUITO_RGBA}"/></body>'
        if with_sphere
        else ""
    )
    xml = f"""
<mujoco>
  <option timestep="{_TIMESTEP_S}"/>
  <visual>
    <global offwidth="{max(width_px, _MAX_OFFSCREEN_WIDTH)}" offheight="{max(height_px, _MAX_OFFSCREEN_HEIGHT)}"/>
    <headlight ambient="0 0 0" diffuse="0 0 0" specular="0 0 0"/>
  </visual>
  <statistic center="0 0 0" extent="{_EXTENT_M}"/>
  <asset>
    <texture name="background" type="skybox" builtin="flat" rgb1="{_BACKGROUND}" rgb2="{_BACKGROUND}" width="32" height="32"/>
  </asset>
  <worldbody>
    {_ring_cameras()}
    {sphere}
  </worldbody>
</mujoco>
"""
    return mujoco.MjModel.from_xml_string(xml)


def _differing_pixels(frame: np.ndarray, background: np.ndarray) -> np.ndarray:
    difference = np.abs(frame.astype(np.int16) - background.astype(np.int16))
    return np.any(difference > _DIFFERENCE_THRESHOLD, axis=2)


def measure(active_cameras: int, width_px: int, height_px: int, frames: int) -> tuple[float, float]:
    if not 1 <= active_cameras <= _CAMERA_COUNT:
        raise ValueError(f"active_cameras must lie between 1 and {_CAMERA_COUNT}")
    if width_px < 1:
        raise ValueError("width_px must be at least 1")
    if height_px < 1:
        raise ValueError("height_px must be at least 1")
    if frames < 1:
        raise ValueError("frames must be at least 1")
    live_model = _model(width_px, height_px, True)
    live_data = mujoco.MjData(live_model)
    live_data.qvel[:] = (*_INITIAL_VELOCITY, 0.0, 0.0, 0.0)
    mujoco.mj_forward(live_model, live_data)
    empty_model = _model(width_px, height_px, False)
    empty_data = mujoco.MjData(empty_model)
    mujoco.mj_forward(empty_model, empty_data)
    with (
        mujoco.Renderer(live_model, height_px, width_px) as live_renderer,
        mujoco.Renderer(empty_model, height_px, width_px) as empty_renderer,
    ):
        backgrounds = []
        for camera_id in range(active_cameras):
            empty_renderer.update_scene(empty_data, camera=camera_id)
            backgrounds.append(empty_renderer.render())
        masks = {}
        durations_ms = []
        for _ in range(frames):
            start = time.perf_counter()
            mujoco.mj_step(live_model, live_data)
            for camera_id in range(active_cameras):
                live_renderer.update_scene(live_data, camera=camera_id)
                frame = live_renderer.render()
                masks[camera_id] = _differing_pixels(frame, backgrounds[camera_id])
            durations_ms.append((time.perf_counter() - start) * 1000.0)
    median_ms = float(np.median(durations_ms))
    p95_ms = float(np.percentile(durations_ms, 95.0))
    return median_ms, p95_ms


def _projected_hours(median_ms: float) -> float:
    ticks = _EPISODES * _EPISODE_SECONDS * _FRAMES_PER_SECOND
    return median_ms * ticks / 1000.0 / 3600.0


def _main() -> None:
    print(f"processor: {platform.processor()}")
    print(f"mujoco: {mujoco.__version__}")
    print(f"opengl backend: {gl_context.GLContext.__module__}.{gl_context.GLContext.__qualname__}")
    header = (
        f"{'active_cameras':>14} {'width':>5} {'height':>6} {'frames':>6}"
        f" {'median_ms':>10} {'p95_ms':>8} {'hours_1000_episodes':>19}"
    )
    print(header)
    for active_cameras in _ACTIVE_CAMERAS:
        for width_px, height_px in _SIZES:
            median_ms, p95_ms = measure(active_cameras, width_px, height_px, _FRAMES)
            print(
                f"{active_cameras:>14} {width_px:>5} {height_px:>6} {_FRAMES:>6}"
                f" {median_ms:>10.1f} {p95_ms:>8.1f} {_projected_hours(median_ms):>19.2f}"
            )


if __name__ == "__main__":
    _main()
