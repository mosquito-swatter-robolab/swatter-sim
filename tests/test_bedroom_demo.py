import mujoco

from swatter.sim.bedroom_demo import build_bedroom_scene


def test_bedroom_scene_has_two_independent_six_joint_arms() -> None:
    model, data = build_bedroom_scene()
    assert isinstance(model, mujoco.MjModel)
    assert model.nu == 12
    controlled_joints = model.actuator_trnid[:, 0]
    assert len(set(controlled_joints)) == 12
    assert all(model.jnt_type[joint] == mujoco.mjtJoint.mjJNT_HINGE for joint in controlled_joints)
    assert data.ctrl.shape == (12,)
