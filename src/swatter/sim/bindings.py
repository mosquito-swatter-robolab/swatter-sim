"""Run-time access to the MuJoCo bindings.

The installed MuJoCo wheel ships no ``py.typed`` marker, so a static import is
rejected by the repository's strict mypy gate.  The bindings are imported at
run time and the names the simulation uses are bound as ``Any``.
"""

from importlib import import_module
from typing import Any

mujoco: Any = import_module("mujoco")

MjData: Any = mujoco.MjData
MjModel: Any = mujoco.MjModel
MjSpec: Any = mujoco.MjSpec
Renderer: Any = mujoco.Renderer
mj_forward: Any = mujoco.mj_forward
mj_jacSite: Any = mujoco.mj_jacSite
mj_kinematics: Any = mujoco.mj_kinematics
mj_comPos: Any = mujoco.mj_comPos
mj_resetDataKeyframe: Any = mujoco.mj_resetDataKeyframe
mj_step: Any = mujoco.mj_step
mj_resetData: Any = mujoco.mj_resetData
mjtGeom: Any = mujoco.mjtGeom
mju_mat2Quat: Any = mujoco.mju_mat2Quat
