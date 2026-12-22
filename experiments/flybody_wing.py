import math
import os

import mujoco
import numpy as np
import tensorflow as tf
import tensorflow_probability
from tensorflow_probability import distributions as tfd

from flybody import fly_envs
from flybody.tasks import task_utils

try:
    from flybody.tasks.flight_imitation import com2root as _official_com2root
except Exception:
    _official_com2root = None

NEURAL_DT = 0.0002
EPISODE_S = 6.0
COM_START_CM = (0.0, 0.0, 1.4)
REF_SPEED_CM_S = 14.0
PITCH_RAD = math.radians(-47.5)
LOOKAHEAD_S = 0.02
CM_PER_M = 100.0


def _qmul(a, b):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    aw, ax, ay, az = np.moveaxis(a, -1, 0)
    bw, bx, by, bz = np.moveaxis(b, -1, 0)
    return np.stack([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ], axis=-1)


def _qconj(q):
    q = np.asarray(q, float)
    return np.concatenate([q[..., :1], -q[..., 1:]], axis=-1)


def _qrot(q, v):
    q = np.asarray(q, float)
    v = np.asarray(v, float)
    qv = q[..., 1:]
    w = q[..., :1]
    t = 2.0 * np.cross(qv, v)
    return v + w * t + np.cross(qv, t)


def _yaw_pitch(yaw, pitch=PITCH_RAD):
    yaw = np.asarray(yaw, float)
    qy = np.stack([np.cos(yaw / 2), 0.0 * yaw, 0.0 * yaw, np.sin(yaw / 2)], axis=-1)
    qp = np.array([math.cos(pitch / 2), 0.0, math.sin(pitch / 2), 0.0])
    return _qmul(qy, qp)


def _yaw_of(q):
    w, x, y, z = np.asarray(q, float)
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _euler(q):
    w, x, y, z = np.asarray(q, float)
    roll = math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    pitch = math.asin(max(-1.0, min(1.0, 2.0 * (w * y - z * x))))
    return roll, pitch, _yaw_of(q)


def _wrap(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def _omega(q0, q1, dt):
    d = _qmul(_qconj(q0), q1)
    d = np.where(d[..., :1] < 0.0, -d, d)
    return 2.0 * d[..., 1:] / dt


def _block(com0, yaw0, speed, rate, n, dt):
    n = int(n)
    if n <= 0:
        return np.zeros((0, 7)), np.zeros((0, 6))
    yaws = yaw0 + rate * dt * np.arange(n, dtype=float)
    vel = np.zeros((n, 3))
    vel[:, 0] = speed * np.cos(yaws)
    vel[:, 1] = speed * np.sin(yaws)
    steps = np.zeros((n, 3))
    steps[1:] = np.cumsum(vel[:-1] * dt, axis=0)
    qpos = np.zeros((n, 7))
    qpos[:, :3] = np.asarray(com0, float).reshape(1, 3) + steps
    qpos[:, 3:] = _yaw_pitch(yaws)
    qvel = np.zeros((n, 6))
    qvel[:, :3] = vel
    qs = _yaw_pitch(np.append(yaws, yaw0 + rate * dt * n))
    qvel[:, 3:] = _omega(qs[:-1], qs[1:], dt)
    return qpos, qvel


class NeuralFlightController:
    def __init__(self, path, action_dim):
        self.path = os.fspath(path)
        self.action_dim = int(action_dim)
        self.module = tf.saved_model.load(self.path)
        self._mode = None

    def _modes(self):
        sigs = list(getattr(self.module, "signatures", {}).keys())
        sigs.sort(key=lambda k: 0 if k == "serving_default" else 1)
        modes = [(k, "signature", True) for k in sigs]
        if callable(self.module):
            modes.append(("call", "module", True))
            modes.append(("call_kw", "module_kw", True))
        modes.extend((k, "signature", False) for k in sigs)
        return modes

    def _batch(self, obs, batched):
        batch = {}
        for key, value in obs.items():
            arr = np.asarray(value, dtype=np.float32)
            if batched:
                arr = arr[None, ...]
            batch[key] = tf.constant(arr)
        return batch

    def _invoke(self, mode, batch):
        key, kind, _ = mode
        if kind == "signature":
            return self.module.signatures[key](**batch)
        if kind == "module":
            return self.module(batch)
        if kind == "module_kw":
            return self.module(**batch)
        raise ValueError(kind)

    @staticmethod
    def _numpy(value):
        if hasattr(value, "numpy"):
            try:
                return np.asarray(value.numpy(), dtype=np.float32)
            except Exception:
                pass
        return np.asarray(value, dtype=np.float32)

    def _take(self, arr, batched):
        arr = np.asarray(arr, dtype=np.float32)
        if batched and arr.ndim > 1 and arr.shape[0] == 1:
            arr = arr[0]
        arr = arr.reshape(-1)
        if arr.size != self.action_dim:
            raise ValueError(f"action size {arr.size} != {self.action_dim}")
        return arr

    def _extract(self, output, batched):
        if isinstance(output, dict):
            values = list(output.values())
        elif isinstance(output, (list, tuple)):
            values = list(output)
        else:
            values = [output]
        for value in values:
            mean = getattr(value, "mean", None)
            if callable(mean):
                try:
                    arr = self._numpy(mean())
                except Exception:
                    continue
                if arr.size:
                    return self._take(arr, batched)
        for value in values:
            arr = self._numpy(value)
            if arr.ndim >= 1 and arr.shape[-1] == self.action_dim:
                return self._take(arr, batched)
        raise ValueError("no action tensor in policy output")

    def action(self, obs):
        if self._mode is not None:
            batch = self._batch(obs, self._mode[2])
            return self._extract(self._invoke(self._mode, batch), self._mode[2])
        errors = []
        for mode in self._modes():
            try:
                batch = self._batch(obs, mode[2])
                action = self._extract(self._invoke(mode, batch), mode[2])
            except Exception as exc:
                errors.append(f"{mode[0]}/{mode[1]}: {type(exc).__name__}: {exc}")
                continue
            self._mode = mode
            return action
        sigs = {k: str(f.structured_input_signature) for k, f in getattr(self.module, "signatures", {}).items()}
        raise RuntimeError(
            "policy inference incompatible with task observation; tried " + " | ".join(errors) + " | signatures " + repr(sigs)
        )


class Fly:
    def __init__(self, root, start_m, heading):
        self.root = os.fspath(root)
        self._start = np.asarray(start_m, dtype=float).reshape(3)
        self._heading = float(heading)
        self._speed = REF_SPEED_CM_S
        self._rate = 0.0
        self._cmd = np.array(COM_START_CM, dtype=float)
        self._cmd_yaw = self._heading
        self.ended = False
        self._action = np.zeros(0)
        self.env = self._make_env()
        self._env = self.env
        self.task = self._env.task
        self._task = self.task
        self._physics = self._env.physics
        self._model = self._physics.model
        self._data = self._physics.data
        self._dt = float(self._env.control_timestep())
        self._n = max(1, int(round(EPISODE_S / self._dt)))
        self._look = max(1, int(round(LOOKAHEAD_S / self._dt)))
        self._step = 0
        self._ref_qpos = np.zeros((self._n, 7))
        self._ref_qvel = np.zeros((self._n, 6))
        qpos, qvel = _block(np.array(COM_START_CM), self._heading, REF_SPEED_CM_S, 0.0, self._n, self._dt)
        self._ref_qpos[...] = qpos
        self._ref_qvel[...] = qvel
        self._apply_ref()
        self._time_step = self._env.reset()
        self._physics = self._env.physics
        self._model = self._physics.model.ptr
        self._data = self._physics.data.ptr
        self._init_state()
        self.controller = NeuralFlightController(os.path.join(self.root, "reports", "flight"), self._action_dim())
        self._build_renderer()
        self.model = self.renderer_model
        self.data = self.renderer_data
        self._sync_renderer()

    def _make_env(self):
        env = fly_envs.flight_imitation(
            ref_path=None,
            wpg_pattern_path=os.path.join(self.root, "reports", "wing_pattern_fmech.npy"),
            random_state=np.random.RandomState(7),
            terminal_com_dist=float("inf"),
        )
        env._time_limit = EPISODE_S
        task = getattr(env, "task", None)
        if task is not None:
            try:
                task._time_limit = EPISODE_S
            except Exception:
                pass
        return env

    def _apply_ref(self):
        generator = getattr(self._task, "_traj_generator", None)
        if generator is None:
            raise RuntimeError("flight task does not expose _traj_generator")
        try:
            generator.set_next_trajectory(self._ref_qpos, self._ref_qvel)
        except (AssertionError, ValueError):
            generator.set_next_trajectory(self._ref_qpos[:-1].copy(), self._ref_qvel[:-1].copy())

    def _action_dim(self):
        spec = self._env.action_spec()
        shape = getattr(spec, "shape", None)
        if shape is None:
            shape = np.asarray(spec).shape
        return int(np.prod(shape)) if shape else 1

    def _pose(self):
        walker = getattr(self._task, "_walker", None)
        if walker is None:
            walker = getattr(self._env, "_walker", None)
        if walker is not None:
            a, b = walker.get_pose(self._physics)
            a = np.asarray(a, dtype=float).reshape(-1)
            b = np.asarray(b, dtype=float).reshape(-1)
            if a.size == 4 and b.size == 3:
                a, b = b, a
            return a[:3], b[:4]
        return np.array(self._data.qpos[:3], float), np.array(self._data.qpos[3:7], float)

    def _init_state(self):
        position, quat = self._pose()
        self._p0 = position.copy()
        self._p = position
        self._quat = quat
        yaw = _yaw_of(quat)
        self._yaw_prev = yaw
        self._dyaw = 0.0
        free = next((j for j in range(self._model.njnt) if self._model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE), None)
        if free is None:
            self._com_off = np.zeros(3)
        else:
            adr = int(self._model.jnt_qposadr[free])
            bid = int(self._model.jnt_bodyid[free])
            self._com_off = _qrot(_qconj(quat), self._data.qpos[adr:adr + 3] - self._data.subtree_com[bid])

    def _update(self):
        position, quat = self._pose()
        self._p = position
        self._quat = quat
        yaw = _yaw_of(quat)
        self._dyaw += _wrap(yaw - self._yaw_prev)
        self._yaw_prev = yaw

    def pos(self):
        return self._start + (self._p - self._p0) / CM_PER_M

    def yaw(self):
        return self._heading + self._dyaw

    def attitude(self):
        roll, pitch, _ = _euler(self._quat)
        return roll, pitch, self.yaw()

    def action_shape(self):
        return tuple(self._action.shape)

    def wing_range(self):
        values = []
        for j in range(self._model.njnt):
            name = mujoco.mj_id2name(self._model, mujoco.mjtObj.mjOBJ_JOINT, j)
            if not name:
                continue
            low = name.lower()
            if "wing" not in low and not (low.startswith("wl") or low.startswith("wr")):
                continue
            if self._model.jnt_type[j] in (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE):
                values.append(float(self._data.qpos[int(self._model.jnt_qposadr[j])]))
        if not values:
            return 0.0, 0.0
        return min(values), max(values)

    def ghost_root_pos(self):
        i = min(self._step, self._n - 1)
        return self._com2root(self._ref_qpos[i, :3], self._ref_qpos[i, 3:])

    def _com2root(self, com, quat):
        com = np.asarray(com, float)
        quat = np.asarray(quat, float)
        if _official_com2root is not None:
            for args in ((com, quat), (com, quat, self._model)):
                try:
                    return np.asarray(_official_com2root(*args), float)
                except TypeError:
                    continue
                except Exception:
                    break
        return com + _qrot(quat, self._com_off)

    def _advance_cmd(self):
        self._cmd[0] += self._speed * math.cos(self._cmd_yaw) * self._dt
        self._cmd[1] += self._speed * math.sin(self._cmd_yaw) * self._dt
        self._cmd_yaw += self._rate * self._dt

    def _write_ref(self, start):
        n = min(self._look, self._n - start)
        if n <= 0:
            return
        qpos, qvel = _block(self._cmd, self._cmd_yaw, self._speed, self._rate, n, self._dt)
        qpos[:, :3] = _official_com2root(qpos[:, :3], qpos[:, 3:])
        self._ref_qpos[start:start + n] = qpos
        self._ref_qvel[start:start + n] = qvel
        for name, source in (("_ref_qpos", self._ref_qpos), ("_ref_qvel", self._ref_qvel)):
            target = getattr(self._task, name, None)
            if target is None or target is source:
                continue
            try:
                target[start:start + n] = source[start:start + n]
            except Exception:
                pass

    def advance(self, speed_m_s, yaw_rate_rad_s, duration_s):
        self._speed = CM_PER_M * float(speed_m_s)
        self._rate = float(yaw_rate_rad_s)
        steps = max(0, int(round(float(duration_s) / self._dt)))
        for _ in range(steps):
            if self.ended:
                break
            if self._step >= self._n:
                self.ended = True
                break
            self._write_ref(self._step)
            obs = self._time_step.observation
            action = np.asarray(self.controller.action(obs), dtype=float).reshape(-1)
            self._action = action
            raw = task_utils.canonical2real(np.clip(action, -1.0, 1.0), self._env.action_spec())
            self._time_step = self._env.step(raw)
            self._step += 1
            self._advance_cmd()
            self._update()
            self._sync_renderer()
            if getattr(self._time_step, "last", lambda: False)():
                self.ended = True
        return self.pos()

    def _build_renderer(self):
        import flybody

        base = os.path.dirname(os.path.abspath(flybody.__file__))
        path = None
        for parts in (
            ("assets", "fruitfly.xml"),
            ("assets", "mujoco_assets", "fruitfly.xml"),
            ("assets", "mujoco_assets", "fly", "fruitfly.xml"),
            ("fruitfly.xml",),
        ):
            candidate = os.path.join(base, *parts)
            if os.path.isfile(candidate):
                path = candidate
                break
        if path is None:
            for directory, dirnames, filenames in os.walk(base):
                if "fruitfly.xml" in filenames:
                    path = os.path.join(directory, "fruitfly.xml")
                    break
                if directory.count(os.sep) - base.count(os.sep) >= 3:
                    dirnames[:] = []
        model = None
        if path is not None:
            try:
                model = mujoco.MjModel.from_xml_path(path)
            except Exception:
                model = None
        self.renderer_path = path
        self.renderer_model = model if model is not None else self._model
        self.renderer_data = mujoco.MjData(self.renderer_model)
        self._raw_qpos0 = np.array(self.renderer_model.qpos0, float, copy=True)
        self._raw_joints = {}
        self._raw_free = None
        for j in range(self.renderer_model.njnt):
            jtype = int(self.renderer_model.jnt_type[j])
            name = mujoco.mj_id2name(self.renderer_model, mujoco.mjtObj.mjOBJ_JOINT, j)
            if jtype == int(mujoco.mjtJoint.mjJNT_FREE) and self._raw_free is None:
                self._raw_free = j
            if name:
                self._raw_joints[name] = (j, jtype)
        self._env_joints = {}
        for j in range(self._model.njnt):
            name = mujoco.mj_id2name(self._model, mujoco.mjtObj.mjOBJ_JOINT, j)
            if name and name.startswith("walker/"):
                self._env_joints[name.split("/", 1)[1]] = (j, int(self._model.jnt_type[j]))

    def _sync_renderer(self):
        model = self.renderer_model
        data = self.renderer_data
        if model is None or data is None:
            return
        data.qpos[:] = self._raw_qpos0
        sizes = {int(mujoco.mjtJoint.mjJNT_BALL): 4}
        for name, (rj, rtype) in self._raw_joints.items():
            if rtype == int(mujoco.mjtJoint.mjJNT_FREE):
                continue
            match = self._env_joints.get(name)
            if match is None or match[1] != rtype:
                continue
            size = sizes.get(rtype, 1)
            rq = int(model.jnt_qposadr[rj])
            eq = int(self._model.jnt_qposadr[match[0]])
            data.qpos[rq:rq + size] = self._data.qpos[eq:eq + size]
        if self._raw_free is not None:
            rq = int(model.jnt_qposadr[self._raw_free])
            data.qpos[rq:rq + 3] = self.pos() * CM_PER_M
            data.qpos[rq + 3:rq + 7] = self._quat
        try:
            mujoco.mj_forward(model, data)
        except Exception:
            pass


def _main():
    fly = Fly(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), np.zeros(3), 0.0)
    origin = fly.pos()
    fly.advance(0.14, 0.0, 0.02)
    first = fly.pos() - origin
    if not fly.ended:
        fly.advance(0.14, 1.0, 0.05)
    roll, pitch, yaw = fly.attitude()
    low, high = fly.wing_range()
    print("controller: pretrained neural flight policy (flybody flight_imitation)")
    print("first_segment_displacement_m:", np.round(first, 6).tolist())
    print("displacement_m:", np.round(fly.pos() - origin, 6).tolist())
    print("attitude_deg:", [round(math.degrees(roll), 2), round(math.degrees(pitch), 2)])
    print("yaw_deg:", round(math.degrees(yaw), 2))
    print("wing_joint_range_deg:", [round(math.degrees(low), 2), round(math.degrees(high), 2)])
    print("action_shape:", fly.action_shape())
    print("ended:", fly.ended)


if __name__ == "__main__":
    _main()
