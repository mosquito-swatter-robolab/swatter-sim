"""Metric, head-mounted binocular cameras for the Flybody flight scene.

Run the fixed-pose calibration with the policy environment:
    .flybody-policy-env/Scripts/python.exe experiments/fly_eyes.py --calibrate
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import mujoco
import numpy as np

WIDTH, HEIGHT = 160, 120
NEAR, FAR = 0.0001, 3.0
_EYES = ("walker/eye_left", "walker/eye_right")


def _rotation_z(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _xml() -> str:
    # Fruit coordinates deliberately match banana_guard._banana_pts in metres.
    # The surrounding colored posts provide neutral, visible depth landmarks.
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from banana_guard import _banana_pts

    geoms = []
    pts = _banana_pts()
    for side, offset in (("left", -0.10), ("right", 0.10)):
        for i in range(len(pts) - 1):
            a = (pts[i][0], pts[i][1] + offset, pts[i][2])
            b = (pts[i + 1][0], pts[i + 1][1] + offset, pts[i + 1][2])
            geoms.append(f'<geom name="banana_{side}_{i}" type="capsule" fromto="{" ".join(f"{v:.8f}" for v in (*a, *b))}" size="0.0085" rgba="0.97 0.84 0.10 1" contype="0" conaffinity="0"/>')
    # A small set of asymmetric but non-target-colored landmarks for optic flow.
    center_y = -0.06462
    landmarks = [(-.16, .12, .025, .02, .12, "0.20 0.55 0.82 1"),
                 (.19, .16, .018, .018, .16, "0.82 0.31 0.25 1"),
                 (-.12, .20, .02, .02, .20, "0.35 0.72 0.42 1"),
                 (.16, .10, .03, .02, .10, "0.65 0.40 0.78 1")]
    for i, (x, z, sx, sy, sz, color) in enumerate(landmarks):
        for side, y in (("left", center_y - 0.15), ("right", center_y + 0.15)):
            geoms.append(f'<geom name="landmark_{i}_{side}" type="box" pos="{x} {y} {z}" size="{sx} {sy} {sz}" rgba="{color}" contype="0" conaffinity="0"/>')
    cameras = ''.join(f'<camera name="eye_{i}" pos="0 0 0" quat="1 0 0 0" fovy="80" resolution="{WIDTH} {HEIGHT}"/>' for i in range(2))
    return ('<mujoco model="fly_eyes_metric"><compiler angle="radian"/><option gravity="0 0 0"/> '
            '<asset><texture name="day_sky" type="skybox" builtin="gradient" '
            'rgb1="0.48 0.62 0.78" rgb2="0.24 0.38 0.58" width="512" height="3072"/></asset>'
            '<visual><map znear="0.0001" zfar="3"/><quality shadowsize="1024"/></visual>'
            '<worldbody><light name="daylight" directional="true" pos="0 0 2" dir="0 0 -1" '
            'diffuse="0.24 0.24 0.22" ambient="0.46 0.46 0.48" specular="0.02 0.02 0.02"/>'
            '<geom name="floor" type="plane" pos="0 0 0" size="2 2 0.01" rgba="0.70 0.69 0.64 1" contype="0" conaffinity="0"/>'
            '<geom name="wall_xn" type="box" pos="-1.5 -0.06462 1.2" size="0.025 1.5 1.2" rgba="0.48 0.58 0.68 1" contype="0" conaffinity="0"/>'
            '<geom name="wall_xp" type="box" pos="1.5 -0.06462 1.2" size="0.025 1.5 1.2" rgba="0.48 0.58 0.68 1" contype="0" conaffinity="0"/>'
            '<geom name="wall_yn" type="box" pos="0 -1.56462 1.2" size="1.5 0.025 1.2" rgba="0.48 0.58 0.68 1" contype="0" conaffinity="0"/>'
            '<geom name="wall_yp" type="box" pos="0 1.43538 1.2" size="1.5 0.025 1.2" rgba="0.48 0.58 0.68 1" contype="0" conaffinity="0"/>'
            '<geom name="ceiling" type="box" pos="0 -0.06462 2.4" size="1.5 1.5 0.025" rgba="0.72 0.76 0.80 1" contype="0" conaffinity="0"/>'
            + ''.join(geoms) + cameras + '</worldbody></mujoco>')


class EyeScene:
    """Own a separate metric MuJoCo scene; never steps or edits the fly physics."""

    def __init__(self, fly):
        self.fly = fly
        self.model = mujoco.MjModel.from_xml_string(_xml())
        self.model.vis.map.znear = NEAR
        self.model.vis.map.zfar = FAR
        self.data = mujoco.MjData(self.model)
        self.renderer = mujoco.Renderer(self.model, height=HEIGHT, width=WIDTH)
        self._eye_ids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, f"eye_{i}") for i in range(2)]
        self._target_ids = {side: [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, f"banana_{side}_{i}") for i in range(5)] for side in ("left", "right")}
        self._fly_eye_ids = [mujoco.mj_name2id(fly._physics.model.ptr, mujoco.mjtObj.mjOBJ_CAMERA, name) for name in _EYES]
        if min(self._fly_eye_ids) < 0:
            raise RuntimeError(f"Flybody eye cameras not found: {_EYES}")
        # Identify the root free body in the raw renderer model; camera transforms
        # are transferred relative to it, then yaw-aligned to Fly.yaw()'s world frame.
        raw = fly._physics.model.ptr
        free = next((j for j in range(raw.njnt) if raw.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE), None)
        self._root_body = int(raw.jnt_bodyid[free]) if free is not None else 0

    def _sync_cameras(self):
        fly = self.fly
        source_model, source_data = fly._physics.model.ptr, fly._physics.data.ptr
        mujoco.mj_forward(source_model, source_data)
        root_p = np.asarray(source_data.xpos[self._root_body], float)
        root_R = np.asarray(source_data.xmat[self._root_body], float).reshape(3, 3)
        # The wrapper's simulated world heading is pi-offset from Flybody's
        # native wing heading in the calibrated starting pose. Align camera
        # poses through the measured root frame, never an assumed 180-degree turn.
        body_yaw = math.atan2(root_R[1, 0], root_R[0, 0])
        delta = _rotation_z(float(fly.yaw()) - body_yaw)
        world_p = np.asarray(fly.pos(), float)
        for out_id, src_id in zip(self._eye_ids, self._fly_eye_ids):
            src_p = np.asarray(source_data.cam_xpos[src_id], float)
            src_R = np.asarray(source_data.cam_xmat[src_id], float).reshape(3, 3)
            # Actual physics extrinsics are in centimetres; the sensor scene is metres.
            p = world_p + delta @ (src_p - root_p) / 100.0
            R = delta @ src_R
            self.model.cam_pos[out_id] = p
            self.model.cam_fovy[out_id] = source_model.cam_fovy[src_id]
            quat = np.zeros(4)
            mujoco.mju_mat2Quat(quat, R.reshape(-1))
            self.model.cam_quat[out_id] = quat
        mujoco.mj_forward(self.model, self.data)

    def capture(self, fly, visible="both"):
        if visible not in ("none", "left", "right", "both"):
            raise ValueError("visible must be one of none, left, right, both")
        self.fly = fly
        self._sync_cameras()
        for side, ids in self._target_ids.items():
            for geom_id in ids:
                self.model.geom_rgba[geom_id, 3] = float(visible in ("both", side))
        frames = []
        for cam_id in self._eye_ids:
            self.renderer.update_scene(self.data, camera=cam_id)
            self.renderer.scene.flags[int(mujoco.mjtRndFlag.mjRND_SKYBOX)] = 1
            frames.append(np.asarray(self.renderer.render(), dtype=np.uint8).copy())
        return tuple(frames)

    def close(self):
        self.renderer.close()


def capture(fly, visible="both"):
    """Convenience one-shot API returning (anatomical-left RGB, right RGB)."""
    scene = EyeScene(fly)
    try:
        return scene.capture(fly, visible=visible)
    finally:
        scene.close()


def _calibrate(root: Path, output: Path):
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import banana_guard
    import flybody_wing
    start = np.asarray(banana_guard.FRUIT, float) + np.array([0.50, 0.0, 0.0])
    fly = flybody_wing.Fly(str(root), start, math.pi)
    scene = EyeScene(fly)
    output.mkdir(parents=True, exist_ok=True)
    result = {"pose": {"pos_m": fly.pos().tolist(), "yaw_rad": fly.yaw()}, "eyes": {}}
    try:
        images = {cond: scene.capture(fly, cond) for cond in ("none", "left", "right", "both")}
        for cond, pair in images.items():
            for side, image in zip(("left", "right"), pair):
                from PIL import Image
                Image.fromarray(image).save(output / f"{cond}_{side}.png")
        none = images["none"]
        for i, side in enumerate(("left", "right")):
            base = none[i].astype(float)
            target_box = _bbox_diff(images[side][i], none[i])
            target_count = int(np.count_nonzero(np.max(np.abs(images[side][i].astype(np.int16) - none[i].astype(np.int16)), axis=2) > 12))
            result["eyes"][side] = {"shape": list(none[i].shape), "bbox": _bbox(images["both"][i]),
                "visible_target_bbox": target_box, "visible_target_pixels": target_count,
                "delta_left": float(np.mean(np.abs(images["left"][i].astype(float)-base))),
                "delta_right": float(np.mean(np.abs(images["right"][i].astype(float)-base))),
                "delta_both": float(np.mean(np.abs(images["both"][i].astype(float)-base))),
                "mean_rgb_none": np.mean(none[i], axis=(0, 1)).round(2).tolist(),
                "mean_rgb_both": np.mean(images["both"][i], axis=(0, 1)).round(2).tolist(),
                "highlight_clip_fraction": float(np.mean(np.max(images["both"][i], axis=2) >= 250))}
        # Mirror sanity: bilateral cameras should share calibrated fov and look axes;
        # object contrasts must remain detectable in each eye.
        result["checks"] = {"left_eye_sees_left_target": result["eyes"]["left"]["delta_left"] > 0,
                             "right_eye_sees_right_target": result["eyes"]["right"]["delta_right"] > 0,
                             "both_eyes_see_fruit": all(e["delta_both"] > 0 for e in result["eyes"].values())}
        result["camera_pose"] = {}
        scene._sync_cameras()
        for side, cam_id in zip(("left", "right"), scene._eye_ids):
            pos = np.asarray(scene.model.cam_pos[cam_id], float)
            direction = -np.asarray(scene.data.cam_xmat[cam_id], float).reshape(3, 3)[:, 2]
            result["camera_pose"][side] = {"position_m": pos.tolist(), "forward": direction.tolist()}
        left, right = (np.asarray(result["camera_pose"][s]["position_m"]) for s in ("left", "right"))
        # At yaw=pi, anatomical left maps to negative world Y.
        result["checks"]["anatomical_pair_order"] = bool(left[1] < right[1])
        result["renderer"] = _gl_info(scene.renderer)
        (output / "eye-check.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(json.dumps(result, indent=2))
    finally:
        scene.close()


def _bbox(image):
    mask = np.any(image != 0, axis=2)
    ys, xs = np.where(mask)
    return [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())] if len(xs) else None


def _bbox_diff(image, background):
    mask = np.max(np.abs(image.astype(np.int16) - background.astype(np.int16)), axis=2) > 12
    ys, xs = np.where(mask)
    return [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())] if len(xs) else None


def _gl_info(renderer):
    """Read the active OpenGL driver's strings while MuJoCo's context is current."""
    try:
        from OpenGL import GL
        # MuJoCo makes its context current for rendering; explicitly activate it
        # here when the binding exposes the context object.
        context = getattr(renderer, "_gl_context", None)
        if context is not None:
            context.make_current()
        decode = lambda value: value.decode("utf-8", errors="replace") if value else None
        return {"vendor": decode(GL.glGetString(GL.GL_VENDOR)),
                "renderer": decode(GL.glGetString(GL.GL_RENDERER)),
                "version": decode(GL.glGetString(GL.GL_VERSION))}
    except Exception as exc:
        return {"available": False, "reason": f"{type(exc).__name__}: {exc}"}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--output", type=Path, default=Path("reports/fly-vision/eye-check-daylit"))
    args = ap.parse_args()
    if args.calibrate:
        _calibrate(Path(__file__).resolve().parents[1], args.output)
