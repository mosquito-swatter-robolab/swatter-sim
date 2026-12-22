import math
import time

import numpy as np
import pytest
from hit_cases import (
    BOX_AXES,
    GRAZE_BAND_M,
    HIT_RESOLUTION_M,
    THIN,
    X_AXIS,
    H,
    O,
    apply,
    cases,
    corner_direction,
    corner_radius,
    endpoints_through,
    interpolate_pose,
    midpoint,
    midpose,
    min_signed_distance,
    points,
    points_inside,
    pose,
    pose_about,
    pose_pairs,
    rotation,
    rotations,
    scale_pose,
    scale_vec,
    tangent_height_below_face,
    transform_pose,
)
from hypothesis import assume, given
from hypothesis import strategies as st

from swatter.contracts import SwatterPose
from swatter.eval.hit import swept_hit

SHEAR = ((1.0, 0.1, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
MIRROR = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, -1.0))
STRETCH = ((1.1, 0.0, 0.0), (0.0, 1.1, 0.0), (0.0, 0.0, 1.1))
BARELY_STRETCHED = ((1.0000004, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
BLOCK: tuple[float, float, float] = (3.0, 4.0, 1.0)
PLATE: tuple[float, float, float] = (10.0, 1e-3, 1.0)
MUST_HIT_BELOW_M = 1e-10
BAD_NUMBERS = [float("nan"), float("inf"), float("-inf")]


def _with_center(bad):
    return SwatterPose(0, (bad, 0.0, 0.0), pose(O).rot_world_from_swatter)


def _with_rot_entry(bad):
    return SwatterPose(0, O, ((1.0, 0.0, 0.0), (0.0, bad, 0.0), (0.0, 0.0, 1.0)))


@pytest.mark.unit
def test_head_on_pass_with_both_endpoints_outside_is_hit():
    assert swept_hit((0, 0, -0.05), (0, 0, 0.05), pose(O), pose(O), H)


@pytest.mark.unit
def test_edge_graze_inside_by_one_millimetre_is_hit():
    assert swept_hit((0.099, 0, -0.05), (0.099, 0, 0.05), pose(O), pose(O), H)


@pytest.mark.unit
def test_near_miss_outside_by_one_millimetre_is_not_hit():
    assert not swept_hit((0.101, 0, -0.05), (0.101, 0, 0.05), pose(O), pose(O), H)


@pytest.mark.unit
def test_moving_swatter_sweeps_through_stationary_mosquito():
    assert swept_hit((0, 0, 0), (0, 0, 0), pose((0, 0, -0.05)), pose((0, 0, 0.05)), H)


@pytest.mark.unit
def test_rotating_swatter_catches_point_missed_at_both_endpoints():
    p = (0.08, 0.0, 0.0)
    assert swept_hit(p, p, pose(O, yaw_rad=1.2), pose(O, yaw_rad=-1.2), THIN)
    assert not swept_hit(p, p, pose(O, yaw_rad=1.2), pose(O, yaw_rad=1.2), THIN)


@pytest.mark.unit
def test_stationary_inside_is_hit():
    assert swept_hit(O, O, pose(O), pose(O), H)


@pytest.mark.unit
def test_boundary_touch_counts_as_hit():
    assert swept_hit((0.10, 0, 0), (0.10, 0, 0), pose(O), pose(O), H)


@pytest.mark.unit
def test_fast_pass_through_thin_face_is_hit():
    assert swept_hit((0, 0, -5.0), (0, 0, 5.0), pose(O), pose(O), H)


@pytest.mark.unit
def test_fast_pass_beside_the_face_is_not_hit():
    assert not swept_hit((0.2, 0, -5.0), (0.2, 0, 5.0), pose(O), pose(O), H)


@pytest.mark.unit
def test_diagonal_pass_clipping_the_edge_is_hit():
    assert swept_hit((0.12, 0, -0.02), (0.08, 0, 0.02), pose(O), pose(O), H)


@pytest.mark.unit
def test_diagonal_pass_staying_outside_the_edge_is_not_hit():
    assert not swept_hit((0.13, 0, -0.02), (0.11, 0, 0.02), pose(O), pose(O), H)


@pytest.mark.unit
def test_mosquito_flying_alongside_the_swatter_above_it_is_not_hit():
    assert not swept_hit((0, 0, 0.05), (1.0, 0, 0.05), pose(O), pose((1.0, 0, 0)), H)


@pytest.mark.unit
def test_mosquito_carried_inside_a_moving_swatter_is_hit():
    assert swept_hit(O, (1.0, 0, 0), pose(O), pose((1.0, 0, 0)), H)


@pytest.mark.unit
def test_rotation_maps_swatter_frame_to_world_not_the_reverse():
    assert swept_hit((0.023848, 0.144071, 0.0), (0.023848, 0.144071, 0.0), pose(O, 0.5), pose(O, 0.5), H)
    assert not swept_hit((0.023848, 0.144071, 0.0), (0.023848, 0.144071, 0.0), pose(O, -0.5), pose(O, -0.5), H)


@pytest.mark.unit
def test_swing_about_the_handle_axis_catches_point_missed_at_both_endpoints():
    p = (0.0, 0.10, 0.0)
    assert swept_hit(p, p, pose_about(O, X_AXIS, -1.0), pose_about(O, X_AXIS, 1.0), H)
    assert not swept_hit(p, p, pose_about(O, X_AXIS, 1.0), pose_about(O, X_AXIS, 1.0), H)


@pytest.mark.unit
def test_rotation_takes_the_shortest_arc():
    p = (0.0, 0.08, 0.0)
    assert not swept_hit(p, p, pose(O, yaw_rad=3.0), pose(O, yaw_rad=-3.0), THIN)
    assert swept_hit(p, p, pose(O, yaw_rad=1.0), pose(O, yaw_rad=2.0), THIN)


@pytest.mark.unit
def test_result_is_a_plain_bool():
    assert swept_hit(O, O, pose(O), pose(O), H) is True
    assert swept_hit((1.0, 0, 0), (1.0, 0, 0), pose(O), pose(O), H) is False


@pytest.mark.unit
@pytest.mark.parametrize("bad", BAD_NUMBERS)
def test_non_finite_input_raises(bad):
    with pytest.raises(ValueError):
        swept_hit((bad, 0, 0), O, pose(O), pose(O), H)


@pytest.mark.unit
@pytest.mark.parametrize("bad", BAD_NUMBERS)
@pytest.mark.parametrize(
    "build",
    [
        lambda bad: (O, (0, bad, 0), pose(O), pose(O), H),
        lambda bad: (O, O, _with_center(bad), pose(O), H),
        lambda bad: (O, O, pose(O), _with_center(bad), H),
        lambda bad: (O, O, _with_rot_entry(bad), pose(O), H),
        lambda bad: (O, O, pose(O), _with_rot_entry(bad), H),
        lambda bad: (O, O, pose(O), pose(O), (0.10, bad, 0.01)),
    ],
)
def test_non_finite_value_anywhere_raises(bad, build):
    with pytest.raises(ValueError):
        swept_hit(*build(bad))


@pytest.mark.unit
@pytest.mark.parametrize("half_extents_m", [(0.0, 0.125, 0.01), (0.10, -0.125, 0.01), (0.10, 0.125, 0.0)])
def test_non_positive_half_extent_raises(half_extents_m):
    with pytest.raises(ValueError):
        swept_hit(O, O, pose(O), pose(O), half_extents_m)


@pytest.mark.unit
@pytest.mark.parametrize("matrix", [SHEAR, MIRROR, STRETCH, BARELY_STRETCHED])
@pytest.mark.parametrize("slot", [0, 1])
def test_matrix_that_is_not_a_rotation_raises(matrix, slot):
    poses = [pose(O), pose(O)]
    poses[slot] = SwatterPose(0, O, matrix)
    with pytest.raises(ValueError):
        swept_hit(O, O, poses[0], poses[1], H)


@pytest.mark.unit
@pytest.mark.parametrize("bad", [100.0001, -100.0001, 1e200, -1e300])
@pytest.mark.parametrize(
    "build",
    [
        lambda bad: ((bad, 0, 0), O, pose(O), pose(O), H),
        lambda bad: (O, (0, 0, bad), pose(O), pose(O), H),
        lambda bad: (O, O, pose((0, bad, 0)), pose(O), H),
        lambda bad: (O, O, pose(O), pose((bad, 0, 0)), H),
    ],
)
def test_coordinate_beyond_one_hundred_metres_raises(bad, build):
    with pytest.raises(ValueError):
        swept_hit(*build(bad))


@pytest.mark.unit
@pytest.mark.parametrize("extent", [9.99e-4, 1e-9, 5e-324, 1e-310, 1e-30, 10.0001, 1e200])
@pytest.mark.parametrize("slot", [0, 1, 2])
def test_half_extent_outside_one_millimetre_to_ten_metres_raises(extent, slot):
    half_extents_m = [0.10, 0.125, 0.01]
    half_extents_m[slot] = extent
    with pytest.raises(ValueError):
        swept_hit(O, O, pose(O), pose(O), (half_extents_m[0], half_extents_m[1], half_extents_m[2]))


@pytest.mark.unit
def test_values_exactly_at_the_limits_are_accepted():
    assert swept_hit((0, 0, -100.0), (0, 0, 100.0), pose(O), pose(O), H) is True
    assert swept_hit((100.0, 0, -100.0), (100.0, 0, 100.0), pose(O), pose(O), H) is False
    assert swept_hit(O, O, pose(O), pose(O), (1e-3, 1e-3, 1e-3)) is True
    assert swept_hit((11.0, 0, 0), (11.0, 0, 0), pose(O), pose(O), (10.0, 10.0, 10.0)) is False


@pytest.mark.unit
def test_long_straight_pass_costs_no_more_than_a_short_one():
    started = time.perf_counter()
    for _ in range(200):
        assert swept_hit((0, 0, -100.0), (0, 0, 100.0), pose(O), pose(O), H)
        assert not swept_hit((0.2, 0, -100.0), (0.2, 0, 100.0), pose(O), pose((90.0, 0, 0)), H)
    assert time.perf_counter() - started < 1.0


@pytest.mark.unit
def test_distant_point_with_turning_swatter_returns_promptly():
    started = time.perf_counter()
    assert swept_hit((99.0, 0, 0), (99.0, 0, 0), pose(O, 1.0), pose(O, 2.0), H) is False
    assert swept_hit((99.0, 0, 0), (0, 0, 0), pose(O, 1.0), pose(O, 2.0), H) is True
    assert time.perf_counter() - started < 1.0


@pytest.mark.unit
def test_corner_passing_one_tenth_of_a_micrometre_inside_the_point_is_not_hit():
    p = (5.0000001, 0.0, 0.0)
    assert swept_hit(p, p, pose(O, -1.1), pose(O, -0.8), BLOCK) is False
    assert swept_hit(p, p, pose(O, -0.8), pose(O, -1.1), BLOCK) is False


@pytest.mark.unit
def test_corner_touching_the_point_exactly_is_hit():
    p = (5.0, 0.0, 0.0)
    assert swept_hit(p, p, pose(O, -1.1), pose(O, -0.8), BLOCK) is True
    assert swept_hit(p, p, pose(O, -0.8), pose(O, -1.1), BLOCK) is True


def _planar(cosine: float, sine: float):
    return ((cosine, -sine, 0.0), (sine, cosine, 0.0), (0.0, 0.0, 1.0))


NEAR_HALF_TURN_START = SwatterPose(0, O, _planar(0.9736663950053749, 0.2279775235351884))
NEAR_HALF_TURN_END = SwatterPose(0, O, _planar(-0.9736663950053749, -0.22797752353518844))


@pytest.mark.unit
def test_turn_of_three_radians_sweeps_through_the_point():
    p = (0.0, 0.08, 0.0)
    assert swept_hit(p, p, pose(O, 0.0), pose(O, 3.05), THIN) is True
    assert swept_hit(p, p, pose(O, 0.0), pose(O, -3.05), THIN) is True
    assert swept_hit(p, p, pose(O, 0.0), pose(O, 1.0), THIN) is False
    assert swept_hit(p, p, pose(O, -1.7), pose(O, 1.7), THIN) is False
    assert swept_hit(p, p, pose(O, 0.0), pose(O, 3.09), THIN) is True
    assert min_signed_distance(p, p, pose(O, 0.0), pose(O, 3.05), THIN) < 0.0


@pytest.mark.unit
@pytest.mark.parametrize(
    "first, second",
    [
        (pose(O, 0.0), pose(O, math.pi - 1e-13)),
        (pose(O, 0.0), pose(O, math.pi)),
        (pose(O, 0.0), pose(O, 3.14)),
        (pose(O, 0.0), pose(O, 3.11)),
        (pose(O, -1.6), pose(O, 1.55)),
        (pose(O, 1.0), pose(O, -2.15)),
        (pose_about(O, (1.0, 1.0, 1.0), 0.0), pose_about(O, (1.0, 1.0, 1.0), math.pi - 4e-7)),
        (NEAR_HALF_TURN_START, NEAR_HALF_TURN_END),
    ],
)
def test_turn_beyond_three_point_one_radians_raises(first, second):
    low = (0.6797524506972862, -0.42182532613753015, -0.25)
    high = (0.6797524506972862, -0.42182532613753015, 0.75)
    for arguments in ((low, high, first, second), (high, low, second, first), (O, O, first, second)):
        with pytest.raises(ValueError):
            swept_hit(*arguments, (1.0, 0.01, 0.001))


@pytest.mark.unit
@pytest.mark.parametrize("huge", [10**400, -(10**400), 10**309])
@pytest.mark.parametrize(
    "build",
    [
        lambda huge: ((huge, 0, 0), O, pose(O), pose(O), H),
        lambda huge: (O, (0, huge, 0), pose(O), pose(O), H),
        lambda huge: (O, O, SwatterPose(0, (0, 0, huge), pose(O).rot_world_from_swatter), pose(O), H),
        lambda huge: (O, O, pose(O), pose(O), (1.0, 1.0, abs(huge))),
        lambda huge: (O, O, pose(O), SwatterPose(0, O, ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, huge, 1.0))), H),
    ],
)
def test_integer_too_large_for_a_float_raises_value_error(huge, build):
    with pytest.raises(ValueError):
        swept_hit(*build(huge))


@pytest.mark.unit
@pytest.mark.parametrize("stretch", [1e-10, 1e-11, 2e-12, -1e-10])
def test_matrix_off_by_more_than_the_rotation_tolerance_raises(stretch):
    matrix = ((1.0 + stretch, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    sheared = ((1.0, stretch * 2.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    for bad in (matrix, sheared):
        with pytest.raises(ValueError):
            swept_hit(O, O, SwatterPose(0, O, bad), pose(O), H)
        with pytest.raises(ValueError):
            swept_hit(O, O, pose(O), SwatterPose(0, O, bad), H)


@pytest.mark.unit
@pytest.mark.parametrize("stretch", [1e-13, -1e-13, 1e-15, 0.0])
def test_matrix_within_the_rotation_tolerance_is_accepted(stretch):
    matrix = ((1.0 + stretch, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    assert swept_hit(O, O, SwatterPose(0, O, matrix), pose(O), H) is True


@pytest.mark.unit
@pytest.mark.parametrize("turn_rad", [1e-8, 1e-6, 1e-3])
def test_small_turn_is_not_discarded(turn_rad):
    reached_m = 9.9 * math.sin(turn_rad)
    inside = (9.9, 1e-3 + 0.5 * reached_m, 0.0)
    assert swept_hit(inside, inside, pose(O, 0.0), pose(O, turn_rad), PLATE) is True
    assert swept_hit(inside, inside, pose(O, 0.0), pose(O, 0.0), PLATE) is False
    clear_m = 9.9 * math.tan(turn_rad) + 1e-3 * (1.0 / math.cos(turn_rad) - 1.0) + 1e-7
    outside = (9.9, 1e-3 + clear_m, 0.0)
    assert swept_hit(outside, outside, pose(O, 0.0), pose(O, turn_rad), PLATE) is False


@pytest.mark.unit
def test_grazing_corner_on_the_standard_box_resolves_within_time():
    radius_m = corner_radius(H, 2)
    direction = corner_direction(H, 2)
    started = time.perf_counter()
    for offset_m, expected in ((-3e-8, True), (3e-8, False)):
        p = scale_vec(radius_m + offset_m, direction)
        assert swept_hit(p, p, pose(O, -1.5), pose(O, 1.5), H) is expected
        assert swept_hit(p, p, pose(O, 1.5), pose(O, -1.5), H) is expected
    assert time.perf_counter() - started < 0.5


@pytest.mark.unit
def test_extreme_in_range_inputs_return_a_bool_within_time():
    started = time.perf_counter()
    corners = [(100.0, 100.0, 100.0), (-100.0, 100.0, -100.0), (100.0, -100.0, 100.0), (-100.0, -100.0, -100.0)]
    for index, start in enumerate(corners):
        end = corners[(index + 1) % 4]
        for half_extents_m in ((1e-3, 1e-3, 1e-3), (10.0, 1e-3, 10.0), (1e-3, 10.0, 1e-3)):
            result = swept_hit(
                start,
                end,
                pose_about(end, (1.0, 1.0, 1.0), -1.5),
                pose_about(start, (1.0, 1.0, 1.0), 1.5),
                half_extents_m,
            )
            assert type(result) is bool
    assert time.perf_counter() - started < 3.0


@pytest.mark.property
@given(cases())
def test_agrees_with_dense_sampling_away_from_the_boundary(case):
    p0, p1, pose0, pose1 = case
    distance = min_signed_distance(p0, p1, pose0, pose1, H)
    assume(abs(distance) > GRAZE_BAND_M)
    assert swept_hit(p0, p1, pose0, pose1, H) is (distance < 0.0)


@pytest.mark.property
@given(points, rotations, st.tuples(*[st.floats(-0.3, 0.3)] * 3))
def test_static_case_equals_point_in_box(point, rot, center):
    target = SwatterPose(0, center, rot)
    distance = min_signed_distance(point, point, target, target, H, samples=2)
    assume(distance <= MUST_HIT_BELOW_M or distance > HIT_RESOLUTION_M)
    assert swept_hit(point, point, target, target, H) is (distance <= MUST_HIT_BELOW_M)


@pytest.mark.property
@given(st.data(), points, pose_pairs())
def test_endpoint_inside_implies_hit(data, p_any, pair):
    pose0, pose1 = pair
    assert swept_hit(data.draw(points_inside(pose0, H)), p_any, pose0, pose1, H)
    assert swept_hit(p_any, data.draw(points_inside(pose1, H)), pose0, pose1, H)


@pytest.mark.property
@given(cases())
def test_splitting_the_interval_never_changes_the_result(case):
    p0, p1, pose0, pose1 = case
    assume(abs(min_signed_distance(p0, p1, pose0, pose1, H)) > GRAZE_BAND_M)
    mid_p, mid_pose = midpoint(p0, p1), midpose(pose0, pose1)
    whole = swept_hit(p0, p1, pose0, pose1, H)
    halves = swept_hit(p0, mid_p, pose0, mid_pose, H) or swept_hit(mid_p, p1, mid_pose, pose1, H)
    assert whole == halves


@pytest.mark.metamorphic
@given(cases())
def test_reversing_time_leaves_the_result_unchanged(case):
    p0, p1, pose0, pose1 = case
    assume(abs(min_signed_distance(p0, p1, pose0, pose1, H)) > GRAZE_BAND_M)
    assert swept_hit(p0, p1, pose0, pose1, H) == swept_hit(p1, p0, pose1, pose0, H)


@pytest.mark.metamorphic
@given(cases(), rotations, points)
def test_moving_the_whole_scene_rigidly_leaves_the_result_unchanged(case, rot, offset):
    p0, p1, pose0, pose1 = case
    assume(abs(min_signed_distance(p0, p1, pose0, pose1, H)) > GRAZE_BAND_M)
    moved = swept_hit(
        apply(rot, offset, p0),
        apply(rot, offset, p1),
        transform_pose(rot, offset, pose0),
        transform_pose(rot, offset, pose1),
        H,
    )
    assert moved == swept_hit(p0, p1, pose0, pose1, H)


@pytest.mark.metamorphic
@given(cases(), st.floats(0.5, 2.0))
def test_scaling_every_length_leaves_the_result_unchanged(case, factor):
    p0, p1, pose0, pose1 = case
    assume(abs(min_signed_distance(p0, p1, pose0, pose1, H)) * min(1.0, factor) > GRAZE_BAND_M * 2.0)
    scaled = swept_hit(
        scale_vec(factor, p0),
        scale_vec(factor, p1),
        scale_pose(factor, pose0),
        scale_pose(factor, pose1),
        scale_vec(factor, H),
    )
    assert scaled == swept_hit(p0, p1, pose0, pose1, H)


@pytest.mark.unit
def test_hand_values_for_the_rotation_convention_case():
    q = (0.09, 0.115, 0.0)
    p = apply(pose(O, 0.5).rot_world_from_swatter, O, q)
    assert p == pytest.approx((0.023848, 0.144071, 0.0), abs=1e-6)
    assert math.isclose(min_signed_distance(p, p, pose(O, 0.5), pose(O, 0.5), H, samples=2), -0.01, abs_tol=1e-6)


_margins = st.floats(-9.0, -2.0).map(lambda exponent: 10.0**exponent)


@pytest.mark.property
@given(
    st.sampled_from([H, THIN, BLOCK]),
    st.sampled_from([0, 1, 2]),
    st.floats(-math.pi, math.pi),
    st.floats(0.01, 1.2),
    st.floats(0.01, 1.2),
    st.booleans(),
    _margins,
    st.booleans(),
    rotations,
    points,
)
def test_point_on_the_corner_circle_is_hit_only_inside_the_corner_radius(
    half_extents_m, axis_index, aligned_rad, before_rad, after_rad, inside, margin_m, reverse, scene_rot, scene_offset
):
    radius_m = corner_radius(half_extents_m, axis_index)
    if inside:
        distance_m = radius_m - margin_m
    else:
        distance_m = radius_m + margin_m + 2.0 * HIT_RESOLUTION_M
    axis = BOX_AXES[axis_index]
    local_point = scale_vec(distance_m, corner_direction(half_extents_m, axis_index))
    point = apply(rotation(axis, aligned_rad), O, local_point)
    first = pose_about(O, axis, aligned_rad - before_rad)
    second = pose_about(O, axis, aligned_rad + after_rad)
    if reverse:
        first, second = second, first
    moved_point = apply(scene_rot, scene_offset, point)
    result = swept_hit(
        moved_point,
        moved_point,
        transform_pose(scene_rot, scene_offset, first),
        transform_pose(scene_rot, scene_offset, second),
        half_extents_m,
    )
    assert result is inside


@pytest.mark.property
@given(st.data(), pose_pairs(), points, st.floats(0.0, 0.9), st.sampled_from([H, THIN, BLOCK]))
def test_path_through_a_point_inside_the_moving_box_is_hit(data, pair, end, fraction, half_extents_m):
    pose0, pose1 = pair
    meeting_pose = interpolate_pose(pose0, pose1, fraction)
    meeting_point = data.draw(points_inside(meeting_pose, half_extents_m))
    p0, p1 = endpoints_through(meeting_point, fraction, end)
    assert swept_hit(p0, p1, pose0, pose1, half_extents_m) is True


SLAB: tuple[float, float, float] = (10.0, 10.0, 1e-3)
DIAGONAL_AXIS = (1.0, -1.0, 0.0)
ARCS = [(H, 0.05, 0.5), (H, 0.09, 1.0), (BLOCK, 2.5, 0.5), (BLOCK, 2.0, 0.9), (THIN, 0.09, 0.3)]


@pytest.mark.unit
@pytest.mark.parametrize("turn_rad", [2e-9, 1e-8, 1e-6, 1e-3])
def test_small_turn_about_a_diagonal_closes_the_gap(turn_rad):
    closed_m = 9.9 * math.sqrt(2.0) * math.sin(turn_rad)
    point = (9.9, 9.9, 1e-3 + 0.5 * closed_m)
    still = pose_about(O, DIAGONAL_AXIS, 0.0)
    assert swept_hit(point, point, still, pose_about(O, DIAGONAL_AXIS, turn_rad), SLAB) is True
    assert swept_hit(point, point, pose_about(O, DIAGONAL_AXIS, turn_rad), still, SLAB) is True
    assert swept_hit(point, point, still, still, SLAB) is False
    assert swept_hit(point, point, still, pose_about(O, DIAGONAL_AXIS, -turn_rad), SLAB) is False


@pytest.mark.unit
@pytest.mark.parametrize("half_extents_m, half_width_m, turn_rad", ARCS)
@pytest.mark.parametrize("shift_m, expected", [
    (0.0, True),
    (1e-9, True),
    (1e-8, True),
    (1e-7, True),
    (1e-6, True),
    (1e-5, True),
    (1e-4, True),
    (1e-3, True),
    (-5e-8, False),
    (-1e-6, False),
    (-1e-5, False),
    (-1e-4, False),
    (-1e-3, False),
])
@pytest.mark.parametrize("reverse", [False, True])
def test_path_bending_away_from_a_face_touches_only_at_the_tangent_height(
    half_extents_m, half_width_m, turn_rad, shift_m, expected, reverse
):
    height_m = tangent_height_below_face(half_extents_m, half_width_m, turn_rad) + shift_m
    p0, p1 = (-half_width_m, height_m, 0.0), (half_width_m, height_m, 0.0)
    pose0, pose1 = pose(O, 0.0), pose(O, turn_rad)
    if abs(shift_m) >= 1e-4:
        assert (min_signed_distance(p0, p1, pose0, pose1, half_extents_m, samples=200001) < 0.0) is expected
    if reverse:
        p0, p1, pose0, pose1 = p1, p0, pose1, pose0
    assert swept_hit(p0, p1, pose0, pose1, half_extents_m) is expected


@pytest.mark.property
@given(
    st.sampled_from([H, THIN, BLOCK]),
    st.sampled_from([0, 1, 2]),
    st.sampled_from([-1.0, 1.0]),
    st.tuples(st.floats(-0.99, 0.99), st.floats(-0.99, 0.99), st.floats(-0.99, 0.99)),
    st.floats(0.0, 1.0),
    rotations,
    points,
)
def test_point_placed_on_a_face_is_hit_despite_rounding(half_extents_m, face_axis, side, fractions, approach_m, rot, center):
    local = [fractions[index] * half_extents_m[index] for index in range(3)]
    local[face_axis] = side * half_extents_m[face_axis]
    outside = list(local)
    outside[face_axis] = side * (half_extents_m[face_axis] + approach_m)
    target = SwatterPose(0, center, rot)
    on_face = apply(rot, center, (local[0], local[1], local[2]))
    away = apply(rot, center, (outside[0], outside[1], outside[2]))
    assert swept_hit(on_face, on_face, target, target, half_extents_m) is True
    assert swept_hit(away, on_face, target, target, half_extents_m) is True
    assert swept_hit(on_face, away, target, target, half_extents_m) is True


@pytest.mark.unit
def test_point_resting_on_a_turning_face_resolves_within_time():
    started = time.perf_counter()
    assert swept_hit((0, 0, 0.01), (0, 0, 0.01), pose(O, 0.0), pose(O, 3.0), H) is True
    assert swept_hit((0.05, 0.05, 0.01), (0.05, 0.05, 0.01), pose(O, 0.0), pose(O, 3.0), H) is True
    assert swept_hit((0.05, 0.05, 0.01 + 5e-8), (0.05, 0.05, 0.01 + 5e-8), pose(O, 0.0), pose(O, 3.0), H) is False
    assert time.perf_counter() - started < 1.0


@pytest.mark.unit
@pytest.mark.parametrize("half_extents_m", [H, THIN, BLOCK, SLAB])
@pytest.mark.parametrize("axis_index", [0, 1, 2])
@pytest.mark.parametrize("before_rad, after_rad", [(0.3, 0.3), (1.0, 0.7), (0.011, 1.3), (1.5, 1.5), (0.05, 0.02)])
def test_corner_missing_by_just_over_the_resolution_is_not_hit(half_extents_m, axis_index, before_rad, after_rad):
    radius_m = corner_radius(half_extents_m, axis_index) + 1.1 * HIT_RESOLUTION_M
    axis = BOX_AXES[axis_index]
    point = scale_vec(radius_m, corner_direction(half_extents_m, axis_index))
    first = pose_about(O, axis, -before_rad)
    second = pose_about(O, axis, after_rad)
    assert swept_hit(point, point, first, second, half_extents_m) is False
    assert swept_hit(point, point, second, first, half_extents_m) is False


INTEGER_IDENTITY = ((1, 0, 0), (0, 1, 0), (0, 0, 1))
OBLIQUE_AXIS = (1.0, -1.0, 0.0)
OBLIQUE_TURN_RAD = 2.14913771450722
OBLIQUE_HALF_M = 0.0671088572891136
OBLIQUE_FRACTION = 0.5001220703125


def _oblique_corner_case(clearance_m: float):
    reach_m = OBLIQUE_HALF_M + clearance_m / math.sqrt(3.0)
    point = apply(rotation(OBLIQUE_AXIS, OBLIQUE_FRACTION * OBLIQUE_TURN_RAD), O, (reach_m, reach_m, reach_m))
    return point, pose_about(O, OBLIQUE_AXIS, 0.0), pose_about(O, OBLIQUE_AXIS, OBLIQUE_TURN_RAD)


@pytest.mark.unit
@pytest.mark.parametrize("clearance_m, expected", [(11.7e-9, False), (15e-9, False), (1e-7, False), (-1e-9, True), (0.0, True)])
def test_oblique_corner_passing_at_a_known_clearance(clearance_m, expected):
    cube = (OBLIQUE_HALF_M, OBLIQUE_HALF_M, OBLIQUE_HALF_M)
    point, first, second = _oblique_corner_case(clearance_m)
    assert swept_hit(point, point, first, second, cube) is expected
    assert swept_hit(point, point, second, first, cube) is expected


@pytest.mark.unit
@pytest.mark.parametrize("entry", [10**200, -(10**200), 10**160, 2, 1e200, 1.0000001])
@pytest.mark.parametrize("row, column", [(0, 0), (0, 1), (2, 1), (2, 2)])
@pytest.mark.parametrize("slot", [0, 1])
def test_rotation_entry_too_large_to_be_a_rotation_raises_value_error(entry, row, column, slot):
    rows = [list(line) for line in INTEGER_IDENTITY]
    rows[row][column] = entry
    matrix = (tuple(rows[0]), tuple(rows[1]), tuple(rows[2]))
    poses = [pose(O), pose(O)]
    poses[slot] = SwatterPose(0, O, matrix)
    with pytest.raises(ValueError):
        swept_hit(O, O, poses[0], poses[1], H)


@pytest.mark.unit
def test_integer_arguments_are_accepted_like_floats():
    still = SwatterPose(0, (0, 0, 0), INTEGER_IDENTITY)
    assert swept_hit((0, 0, 0), (0, 0, 0), still, still, (1, 1, 1)) is True
    assert swept_hit((3, 0, 0), (3, 0, 0), still, still, (1, 1, 1)) is False
    assert swept_hit((3, 0, 0), (-3, 0, 0), still, SwatterPose(0, (0, 0, 0), INTEGER_IDENTITY), (1, 1, 1)) is True


@pytest.mark.unit
def test_turn_clearly_above_the_limit_raises_and_clearly_below_is_accepted():
    with pytest.raises(ValueError):
        swept_hit(O, O, pose(O, 0.0), pose(O, 3.1 + 2e-9), H)
    with pytest.raises(ValueError):
        swept_hit(O, O, pose(O, 3.1 + 2e-9), pose(O, 0.0), H)
    assert swept_hit(O, O, pose(O, 0.0), pose(O, 3.1 - 2e-9), H) is True
    assert swept_hit(O, O, pose_about(O, OBLIQUE_AXIS, 0.0), pose_about(O, OBLIQUE_AXIS, 3.1 - 2e-9), H) is True


@pytest.mark.unit
@pytest.mark.parametrize(
    "first, second",
    [
        (pose_about(O, (1.0, 1.0, 1.0), 0.0), pose_about(O, (1.0, 1.0, 1.0), math.pi - 4e-7)),
        (pose(O, 0.0), pose(O, math.pi - 1e-13)),
        (pose(O, 0.0), pose(O, 3.11)),
        (pose_about(O, OBLIQUE_AXIS, 1.0), pose_about(O, OBLIQUE_AXIS, -2.15)),
    ],
)
def test_the_sampling_helper_refuses_turns_above_the_limit(first, second):
    with pytest.raises(ValueError):
        min_signed_distance((1.0, 1.0, 1.0), (1.0, 1.0, 1.0), first, second, (10.0, 10.0, 1.0))
    with pytest.raises(ValueError):
        interpolate_pose(first, second, 0.5)
    with pytest.raises(ValueError):
        midpose(first, second)


IDENTITY_ROWS = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))


class _NotAPose:
    tick = 0


@pytest.mark.unit
@pytest.mark.parametrize(
    "arguments",
    [
        (None, O, pose(O), pose(O), H),
        (O, 5.0, pose(O), pose(O), H),
        ((0.0, 0.0), O, pose(O), pose(O), H),
        (O, [], pose(O), pose(O), H),
        (O, (0.0, 0.0, 0.0, 1.0), pose(O), pose(O), H),
        ((0.0, "a", 0.0), O, pose(O), pose(O), H),
        (O, (0.0, None, 0.0), pose(O), pose(O), H),
        (O, O, None, pose(O), H),
        (O, O, pose(O), _NotAPose(), H),
        (O, O, SwatterPose(0, None, IDENTITY_ROWS), pose(O), H),
        (O, O, pose(O), SwatterPose(0, (0.0,), IDENTITY_ROWS), H),
        (O, O, SwatterPose(0, O, None), pose(O), H),
        (O, O, pose(O), SwatterPose(0, O, ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0))), H),
        (O, O, SwatterPose(0, O, (None, None, None)), pose(O), H),
        (O, O, pose(O), SwatterPose(0, O, ((1.0, 0.0), (0.0, 1.0), (0.0, 0.0))), H),
        (O, O, pose(O), SwatterPose(0, O, (*IDENTITY_ROWS, (0.0, 0.0, 1.0))), H),
        (O, O, pose(O), SwatterPose(0, O, np.eye(4)), H),
        (O, O, pose(O), pose(O), None),
        (O, O, pose(O), pose(O), (0.1,)),
        (O, O, pose(O), pose(O), (0.10, 0.125, 0.01, 0.01)),
        (np.zeros(4), O, pose(O), pose(O), H),
        (np.zeros((3, 1)), O, pose(O), pose(O), H),
    ],
)
def test_malformed_arguments_raise_value_error(arguments):
    with pytest.raises(ValueError):
        swept_hit(*arguments)


@pytest.mark.unit
@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int32, np.int64])
def test_numpy_arrays_and_scalars_are_accepted_as_arguments(dtype):
    inside = np.zeros(3, dtype=dtype)
    outside = np.array([3, 0, 0], dtype=dtype)
    rows = np.eye(3, dtype=dtype)
    extents = np.array([1, 1, 1], dtype=dtype)
    still = SwatterPose(0, inside, rows)
    assert swept_hit(inside, O, pose(O), pose(O), H) is True
    assert swept_hit(inside, inside, still, still, extents) is True
    assert swept_hit(outside, outside, still, still, extents) is False
    assert swept_hit(outside, -outside, still, still, extents) is True
    assert swept_hit((dtype(0), dtype(0), dtype(0)), O, pose(O), pose(O), H) is True


@pytest.mark.unit
def test_lists_are_accepted_like_tuples():
    rows = [list(row) for row in IDENTITY_ROWS]
    still = SwatterPose(0, [0.0, 0.0, 0.0], rows)
    assert swept_hit([0.0, 0.0, 0.0], [0.0, 0.0, 0.0], still, still, [0.10, 0.125, 0.01]) is True
    assert swept_hit([3.0, 0.0, 0.0], [3.0, 0.0, 0.0], still, still, [0.10, 0.125, 0.01]) is False


@pytest.mark.unit
@pytest.mark.parametrize("excess", [4e-13, -4e-13])
@pytest.mark.parametrize("slot", [0, 1])
def test_matrix_with_orthogonal_rows_but_a_determinant_off_by_more_than_the_tolerance_raises(excess, slot):
    scale = 1.0 + excess
    scaled = SwatterPose(0, O, ((scale, 0.0, 0.0), (0.0, scale, 0.0), (0.0, 0.0, scale)))
    poses = [pose(O), pose(O)]
    poses[slot] = scaled
    assert abs(scale * scale - 1.0) < 1e-12 < abs(scale**3 - 1.0)
    with pytest.raises(ValueError):
        swept_hit(O, O, poses[0], poses[1], H)


@pytest.mark.unit
@pytest.mark.parametrize("axes", [(0, 1), (1, 2), (0, 2)])
@pytest.mark.parametrize("slot", [0, 1])
def test_matrix_stretched_and_squeezed_by_reciprocal_factors_raises(axes, slot):
    scales = [1.0, 1.0, 1.0]
    scales[axes[0]] = 1.0000000001
    scales[axes[1]] = 1.0 / 1.0000000001
    matrix = tuple(tuple(scales[row] if row == column else 0.0 for column in range(3)) for row in range(3))
    poses = [pose(O), pose(O)]
    poses[slot] = SwatterPose(0, O, matrix)
    assert abs(scales[0] * scales[1] * scales[2] - 1.0) < 1e-15
    with pytest.raises(ValueError):
        swept_hit(O, O, poses[0], poses[1], H)


HALF_TURN_ABOUT_X = ((1.0, 0.0, 0.0), (0.0, -1.0, 0.0), (0.0, 0.0, -1.0))
HALF_TURN_ABOUT_Y = ((-1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, -1.0))
HALF_TURN_ABOUT_Z = ((-1.0, 0.0, 0.0), (0.0, -1.0, 0.0), (0.0, 0.0, 1.0))


@pytest.mark.unit
@pytest.mark.parametrize("half_turn", [HALF_TURN_ABOUT_X, HALF_TURN_ABOUT_Y, HALF_TURN_ABOUT_Z])
def test_exact_half_turn_about_a_box_axis_raises_value_error(half_turn):
    with pytest.raises(ValueError):
        swept_hit(O, O, pose(O), SwatterPose(0, O, half_turn), H)
    with pytest.raises(ValueError):
        swept_hit(O, O, SwatterPose(0, O, half_turn), pose(O), H)


@pytest.mark.unit
@pytest.mark.parametrize("turn_rad", [0.25, 0.5, 0.9])
def test_long_pass_past_a_slowly_turning_swatter(turn_rad):
    first, second = pose(O, 0.0), pose(O, turn_rad)
    assert swept_hit((-40.0, 0.0, 0.0), (40.0, 0.0, 0.0), first, second, H) is True
    assert swept_hit((-40.0, 5.0, 0.0), (40.0, 5.0, 0.0), first, second, H) is False


@pytest.mark.unit
def test_rows_whose_dot_product_equals_the_rotation_tolerance_are_accepted():
    matrix = ((1.0, 0.0, 0.0), (1e-12, 1.0, 0.0), (0.0, 0.0, 1.0))
    assert swept_hit(O, O, SwatterPose(0, O, matrix), pose(O), H) is True
    assert swept_hit(O, O, pose(O), SwatterPose(0, O, matrix), H) is True


@pytest.mark.unit
@pytest.mark.parametrize("axis", [(1.0, 0.3, -0.2), (0.3, 1.0, -0.2), (-0.2, 0.3, 1.0)])
@pytest.mark.parametrize("depth_m", [0.008, -0.008])
@pytest.mark.parametrize("local", [(0.0, 0.11), (0.09, 0.0), (0.09, 0.11), (-0.09, 0.11)])
def test_point_inside_only_at_the_end_of_a_large_oblique_turn_is_hit(axis, depth_m, local):
    end = pose_about(O, axis, 2.6)
    point = apply(end.rot_world_from_swatter, O, (local[0], local[1], depth_m))
    assert swept_hit(point, point, pose(O), end, H) is True
    assert swept_hit(point, point, end, pose(O), H) is True
