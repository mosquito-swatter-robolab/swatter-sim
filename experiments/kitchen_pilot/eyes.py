"""Native Flybody compound-eye cameras looking at the bright kitchen scene.

The scene is rendered in metres in a separate MuJoCo model; the fly's actual
eye-camera extrinsics are copied from the live native Flybody physics state,
exactly as in the earlier ``experiments/fly_eyes.py`` calibration.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from .scene import build_model

_EYES = ("walker/eye_left", "walker/eye_right")
WIDTH, HEIGHT = 160, 120
NEAR, FAR = 0.0001, 3.0


def _rotation_z(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


class KitchenEyeScene:
    """Own a separate metric kitchen scene; never steps or edits fly physics."""

    def __init__(self, fly):
        import mujoco

        self.fly = fly
        self.model = build_model(include_visual_fly=False)
        self.model.vis.map.znear = NEAR
        self.model.vis.map.zfar = FAR
        self.data = mujoco.MjData(self.model)
        self.renderer = mujoco.Renderer(self.model, height=HEIGHT, width=WIDTH)
        self._eye_ids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, f"eye_{side}")
            for side in ("left", "right")
        ]
        if min(self._eye_ids) < 0:
            raise RuntimeError("kitchen eye cameras were not created")
        self._banana_ids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, f"banana_{index}_{segment}")
            for index in range(5) for segment in range(5)
        ]
        self._fly_eye_ids = [
            mujoco.mj_name2id(fly._physics.model.ptr, mujoco.mjtObj.mjOBJ_CAMERA, name)
            for name in _EYES
        ]
        if min(self._fly_eye_ids) < 0:
            raise RuntimeError(f"Flybody eye cameras not found: {_EYES}")
        raw = fly._physics.model.ptr
        free = next((j for j in range(raw.njnt) if raw.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE), None)
        self._root_body = int(raw.jnt_bodyid[free]) if free is not None else 0

    def _sync_cameras(self) -> None:
        import mujoco

        fly = self.fly
        source_model, source_data = fly._physics.model.ptr, fly._physics.data.ptr
        mujoco.mj_forward(source_model, source_data)
        root_p = np.asarray(source_data.xpos[self._root_body], float)
        root_R = np.asarray(source_data.xmat[self._root_body], float).reshape(3, 3)
        body_yaw = math.atan2(root_R[1, 0], root_R[0, 0])
        delta = _rotation_z(float(fly.yaw()) - body_yaw)
        world_p = np.asarray(fly.pos(), float)
        for out_id, src_id in zip(self._eye_ids, self._fly_eye_ids):
            src_p = np.asarray(source_data.cam_xpos[src_id], float)
            src_R = np.asarray(source_data.cam_xmat[src_id], float).reshape(3, 3)
            # Flybody physics is in centimetres; the kitchen sensor scene is metres.
            p = world_p + delta @ (src_p - root_p) / 100.0
            R = delta @ src_R
            self.model.cam_pos[out_id] = p
            self.model.cam_fovy[out_id] = source_model.cam_fovy[src_id]
            quat = np.zeros(4)
            mujoco.mju_mat2Quat(quat, R.reshape(-1))
            self.model.cam_quat[out_id] = quat
        mujoco.mj_forward(self.model, self.data)

    def capture(self, fly, visible: str = "all"):
        """Return ``(anatomical_left_rgb, right_rgb)`` at the current fly pose."""
        if visible not in ("all", "none"):
            raise ValueError("visible must be 'all' or 'none'")
        self.fly = fly
        self._sync_cameras()
        for geom_id in self._banana_ids:
            self.model.geom_rgba[geom_id, 3] = 1.0 if visible == "all" else 0.0
        frames = []
        for cam_id in self._eye_ids:
            self.renderer.update_scene(self.data, camera=cam_id)
            self.renderer.scene.flags[int(__import__("mujoco").mjtRndFlag.mjRND_SKYBOX)] = 1
            frames.append(np.asarray(self.renderer.render(), dtype=np.uint8).copy())
        return tuple(frames)

    def gl_info(self) -> dict:
        try:
            from OpenGL import GL

            context = getattr(self.renderer, "_gl_context", None)
            if context is not None:
                context.make_current()
            decode = lambda value: value.decode("utf-8", errors="replace") if value else None
            return {
                "vendor": decode(GL.glGetString(GL.GL_VENDOR)),
                "renderer": decode(GL.glGetString(GL.GL_RENDERER)),
                "version": decode(GL.glGetString(GL.GL_VERSION)),
            }
        except Exception as exc:
            return {"available": False, "reason": f"{type(exc).__name__}: {exc}"}

    def close(self) -> None:
        self.renderer.close()
