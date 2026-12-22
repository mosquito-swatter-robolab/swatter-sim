import math

import numpy as np
import pytest
from hit_cases import GRAZE_BAND_M, H, compose, min_signed_distance, random_case, rotation
from hit_reference import swept_hit_reference

from swatter.contracts import SwatterPose
from swatter.eval.hit import swept_hit

LARGE_BOX = (6.0, 8.0, 5.0)
LARGE_BOX_BAND_M = 0.2


def _vector(rng, limit):
    values = rng.uniform(-limit, limit, 3)
    return (float(values[0]), float(values[1]), float(values[2]))


def _axis(rng):
    values = rng.normal(size=3)
    return (float(values[0]), float(values[1]), float(values[2]))


def large_turn_case(rng, scale=1.0):
    start_rot = rotation(_axis(rng), float(rng.uniform(-math.pi, math.pi)))
    turn = rotation(_axis(rng), float(rng.uniform(2.2, 3.05)))
    pose0 = SwatterPose(0, _vector(rng, 0.3 * scale), start_rot)
    pose1 = SwatterPose(1, _vector(rng, 0.3 * scale), compose(start_rot, turn))
    return _vector(rng, 0.4 * scale), _vector(rng, 0.4 * scale), pose0, pose1


def large_box_case(rng):
    return large_turn_case(rng, scale=40.0)


def _compare(seed: int, count: int, make_case=random_case, half_extents_m=H, band_m=GRAZE_BAND_M):
    rng = np.random.default_rng(seed)
    disagreements = []
    outcomes = set()
    compared = 0
    for index in range(count):
        p0, p1, pose0, pose1 = make_case(rng)
        if abs(min_signed_distance(p0, p1, pose0, pose1, half_extents_m)) <= band_m:
            continue
        compared += 1
        expected = swept_hit_reference(p0, p1, pose0, pose1, half_extents_m)
        outcomes.add(expected)
        if swept_hit(p0, p1, pose0, pose1, half_extents_m) != expected:
            disagreements.append(index)
    return compared, disagreements, outcomes


@pytest.mark.differential
def test_fast_sample_agrees_with_the_reference():
    compared, disagreements, outcomes = _compare(seed=20261119, count=150)
    assert compared > 120
    assert disagreements == []
    assert outcomes == {True, False}


@pytest.mark.differential
def test_turns_between_two_point_two_and_three_point_zero_five_radians_agree_with_the_reference():
    compared, disagreements, outcomes = _compare(seed=20261121, count=200, make_case=large_turn_case)
    assert compared > 160
    assert disagreements == []
    assert outcomes == {True, False}


@pytest.mark.differential
def test_a_box_of_several_metres_with_large_turns_agrees_with_the_reference():
    compared, disagreements, outcomes = _compare(
        seed=20261122, count=120, make_case=large_box_case, half_extents_m=LARGE_BOX, band_m=LARGE_BOX_BAND_M
    )
    assert compared > 80
    assert disagreements == []
    assert outcomes == {True, False}


@pytest.mark.differential
@pytest.mark.slow
def test_ten_thousand_cases_agree_with_the_reference():
    compared, disagreements, outcomes = _compare(seed=7, count=10000)
    assert compared > 9000
    assert disagreements == []
    assert outcomes == {True, False}
