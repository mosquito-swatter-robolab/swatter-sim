import numpy as np
import pytest

from swatter.sim.bedroom_demo import _racket_contact


def test_target_crosses_mesh_between_ticks() -> None:
    center = np.zeros(3)
    rotation = np.eye(3)
    before, after = np.array((0.01, -0.01, 0.05)), np.array((0.01, -0.01, -0.05))
    contact = _racket_contact(before, after, center, center, rotation, rotation)
    assert contact is not None
    np.testing.assert_allclose(contact[:2], before[:2], atol=1e-8)
    assert abs(contact[2]) < 0.01


@pytest.mark.parametrize(
    ("start_xyz", "end_xyz"),
    [
        ((0.11, 0.0, 0.05), (0.11, 0.0, -0.05)),
        ((0.0, -0.15, 0.05), (0.0, -0.15, -0.05)),
        ((0.0, -0.03, 0.03), (0.0, 0.03, 0.03)),
        ((0.0912, 0.0, 0.0022), (0.0912, 0.0, 0.0022)),
    ],
)
def test_nearby_track_without_mesh_contact_is_not_scored(
    start_xyz: tuple[float, float, float], end_xyz: tuple[float, float, float]
) -> None:
    center = np.zeros(3)
    rotation = np.eye(3)
    assert _racket_contact(np.array(start_xyz), np.array(end_xyz), center, center, rotation, rotation) is None


def test_moving_mesh_can_reach_a_stationary_target() -> None:
    target = np.zeros(3)
    rotation = np.array(((0.0, 0.0, 1.0), (0.0, 1.0, 0.0), (-1.0, 0.0, 0.0)))
    before_face = np.array((-0.04, 0.0, 0.0))
    after_face = np.array((0.04, 0.0, 0.0))
    assert _racket_contact(target, target, before_face, after_face, rotation, rotation) is not None
