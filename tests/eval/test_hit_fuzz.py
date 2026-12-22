import numpy as np
import pytest
from hit_cases import rotations
from hypothesis import given, settings
from hypothesis import strategies as st

from swatter.contracts import SwatterPose
from swatter.eval.hit import swept_hit

numbers = st.one_of(
    st.floats(allow_nan=True, allow_infinity=True),
    st.floats(-150.0, 150.0),
    st.integers(-(10**400), 10**400),
    st.integers(-3, 3),
    st.sampled_from([0.0, -0.0, 1.0, -1.0, 100.0, -100.0, 1e-3, 10.0, 5e-324, 1e308, 1 + 1e-9, 1 - 1e-12]),
    st.builds(np.float32, st.floats(-150.0, 150.0, width=32)),
    st.builds(np.int64, st.integers(-200, 200)),
)
entries = st.one_of(numbers, numbers, numbers, st.sampled_from([None, "a", "", (), [1.0]]))


def sequences_of(elements, smallest, largest):
    lists = st.lists(elements, min_size=smallest, max_size=largest)
    return st.one_of(lists, lists.map(tuple))


wild_vectors = st.one_of(
    sequences_of(numbers, 3, 3),
    sequences_of(entries, 0, 4),
    st.lists(st.floats(-150.0, 150.0), min_size=3, max_size=3).map(np.array),
    st.sampled_from([None, 5.0, "abc"]),
)
wild_matrices = st.one_of(
    sequences_of(sequences_of(numbers, 3, 3), 3, 3),
    sequences_of(wild_vectors, 0, 4),
    st.lists(st.floats(-1.0, 1.0), min_size=9, max_size=9).map(lambda values: np.array(values).reshape(3, 3)),
    st.sampled_from([None, 1.0]),
)
wild_poses = st.one_of(
    st.builds(SwatterPose, st.integers(0, 5000), wild_vectors, rotations),
    st.builds(SwatterPose, st.integers(0, 5000), wild_vectors, wild_matrices),
    st.none(),
)

near_coordinate = st.one_of(st.floats(-0.5, 0.5), st.floats(-100.0, 100.0))
sound_vectors = st.tuples(near_coordinate, near_coordinate, near_coordinate)
sound_extent = st.one_of(st.floats(1e-3, 10.0), st.sampled_from([1e-3, 0.01, 0.1, 0.125, 10.0]))
sound_extents = st.tuples(sound_extent, sound_extent, sound_extent)
sound_poses = st.builds(SwatterPose, st.integers(0, 5000), sound_vectors, rotations)
sound_cases = st.tuples(sound_vectors, sound_vectors, sound_poses, sound_poses, sound_extents)
wild_by_position = [wild_vectors, wild_vectors, wild_poses, wild_poses, wild_vectors]


@st.composite
def spoiled_cases(draw):
    arguments = list(draw(sound_cases))
    for position in draw(st.sets(st.integers(0, 4), min_size=1, max_size=5)):
        arguments[position] = draw(wild_by_position[position])
    return tuple(arguments)


cases = st.one_of(sound_cases, sound_cases, spoiled_cases())


def check_bool_or_value_error(arguments):
    try:
        result = swept_hit(*arguments)
    except ValueError:
        return
    assert type(result) is bool


@pytest.mark.property
@given(cases)
def test_swept_hit_returns_a_bool_or_raises_value_error(arguments):
    check_bool_or_value_error(arguments)


@pytest.mark.slow
@settings(max_examples=1_000_000, deadline=None, derandomize=False, database=None)
@given(cases)
def test_swept_hit_returns_a_bool_or_raises_value_error_over_a_million_inputs(arguments):
    check_bool_or_value_error(arguments)
