import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from swatter.eval.seeds import DEV_SEEDS, HELDOUT_SEEDS, STREAM_VERSION, stream_rng

COMPONENTS = ("mosquito", "mic", "camera", "estimator", "arm")
GOLDEN = [
    ((0, "mosquito"), [3139582220, 772600843, 3307684475]),
    ((100000, "mosquito"), [2570137896, 249834896, 2397567298]),
    ((0, "mic"), [2406761807, 1079734519, 2756168149]),
    ((0, "mic", 0), [1806877760, 2524354904, 969084944]),
    ((0, "mic", 7), [2208083611, 492482915, 3393418455]),
    ((999, "camera", 4999), [641494350, 1471225780, 2100711642]),
    ((2**32, "mic", 0), [2481710066, 2529525539, 2330980185]),
    ((0, "mic/1", 7), [187653906, 2205904258, 3549990394]),
    ((1, "마이크"), [3646655552, 2162699478, 2810868963]),
    ((1, "카메라"), [4043449935, 2906318402, 1329522741]),
    ((1, "마이크", 3), [2702051572, 3426765193, 282272483]),
]
MIC_TAG = 2470585905175315132


def _first_draws(*arguments) -> list[int]:
    return stream_rng(*arguments).integers(0, 2**32, 3).tolist()


@pytest.mark.unit
def test_stream_version_is_two():
    assert STREAM_VERSION == 2


@pytest.mark.unit
def test_keys_that_collided_under_version_one_are_distinct():
    assert _first_draws(0, "mic", 2**64 + MIC_TAG - 1) != _first_draws(MIC_TAG << 32, "mic", 0)


@pytest.mark.unit
@pytest.mark.parametrize("low, high", [(0, 2**32), (1, 2**32 + 1), (5, 2**64 + 5), (0, 2**128), (7, 2**31 + 7)])
def test_no_part_of_the_key_is_truncated(low, high):
    assert _first_draws(low, "mic") != _first_draws(high, "mic")
    assert _first_draws(low, "mic", 3) != _first_draws(high, "mic", 3)
    assert _first_draws(3, "mic", low) != _first_draws(3, "mic", high)


@pytest.mark.unit
def test_field_boundaries_cannot_be_shifted_between_parts_of_the_key():
    draws = {
        tuple(_first_draws(1, "23", 4)),
        tuple(_first_draws(12, "3", 4)),
        tuple(_first_draws(1, "2", 34)),
        tuple(_first_draws(1, "2/3", 4)),
        tuple(_first_draws(1, "2", 3)),
        tuple(_first_draws(1, "2/3")),
        tuple(_first_draws(1, "2/-")),
        tuple(_first_draws(1, "2")),
        tuple(_first_draws(1, "2", 0)),
    }
    assert len(draws) == 9


@pytest.mark.unit
def test_non_ascii_component_names_are_distinct_streams():
    assert _first_draws(1, "마이크") != _first_draws(1, "mic")
    assert _first_draws(1, "마이크") == _first_draws(1, "마이크")


@pytest.mark.unit
@pytest.mark.parametrize("arguments, expected", GOLDEN)
def test_stream_derivation_is_frozen(arguments, expected):
    assert _first_draws(*arguments) == expected


@pytest.mark.unit
def test_stream_rng_returns_a_fresh_numpy_generator_each_call():
    first = stream_rng(3, "mic")
    second = stream_rng(3, "mic")
    assert type(first) is np.random.Generator
    assert first is not second
    first.random(100)
    assert second.random() == stream_rng(3, "mic").random()


@pytest.mark.unit
def test_dev_seed_zero_and_heldout_seed_one_hundred_thousand_do_not_share_a_stream():
    for component in COMPONENTS:
        assert _first_draws(0, component) != _first_draws(100000, component)
        assert _first_draws(0, component, 0) != _first_draws(100000, component, 0)


@pytest.mark.unit
def test_no_dev_stream_equals_any_heldout_stream():
    dev = {tuple(_first_draws(seed, component)) for seed in DEV_SEEDS for component in COMPONENTS}
    heldout = {tuple(_first_draws(seed, component)) for seed in HELDOUT_SEEDS for component in COMPONENTS}
    assert len(dev) == len(DEV_SEEDS) * len(COMPONENTS)
    assert len(heldout) == len(HELDOUT_SEEDS) * len(COMPONENTS)
    assert not dev & heldout


@pytest.mark.unit
def test_components_of_one_episode_have_different_streams():
    draws = {tuple(_first_draws(17, component)) for component in COMPONENTS}
    assert len(draws) == len(COMPONENTS)


@pytest.mark.unit
def test_tick_streams_differ_from_each_other_and_from_the_episode_stream():
    draws = {tuple(_first_draws(17, "mic", tick)) for tick in range(500)}
    draws.add(tuple(_first_draws(17, "mic")))
    assert len(draws) == 501


@pytest.mark.property
@given(st.integers(0, 2**40), st.sampled_from(COMPONENTS), st.integers(0, 5000), st.lists(st.integers(0, 5000), max_size=5))
def test_tick_noise_does_not_depend_on_which_other_ticks_were_drawn(seed, component, tick, other_ticks):
    alone = stream_rng(seed, component, tick).normal(size=4).tolist()
    for other in other_ticks:
        stream_rng(seed, component, other).normal(size=9)
    assert stream_rng(seed, component, tick).normal(size=4).tolist() == alone


@pytest.mark.unit
@pytest.mark.parametrize(
    "arguments",
    [(True, "mic"), (1.0, "mic"), ("1", "mic"), (1, 5), (1, b"mic"), (1, "mic", True), (1, "mic", 2.0), (None, "mic")],
)
def test_stream_rng_rejects_wrong_argument_types(arguments):
    with pytest.raises(TypeError):
        stream_rng(*arguments)


@pytest.mark.unit
@pytest.mark.parametrize("arguments", [(-1, "mic"), (1, ""), (1, "mic", -1)])
def test_stream_rng_rejects_out_of_range_arguments(arguments):
    with pytest.raises(ValueError):
        stream_rng(*arguments)


@pytest.mark.unit
@pytest.mark.parametrize("too_large", [2**256, 2**256 + 1, 10**100, 10**5000], ids=["two_to_256", "one_more", "googol", "five_thousand_digits"])
def test_stream_rng_rejects_seed_or_tick_of_more_than_256_bits(too_large):
    with pytest.raises(ValueError):
        stream_rng(too_large, "mic")
    with pytest.raises(ValueError):
        stream_rng(1, "mic", too_large)


@pytest.mark.unit
def test_stream_rng_accepts_the_largest_256_bit_seed_and_tick():
    largest = 2**256 - 1
    assert _first_draws(largest, "mic") != _first_draws(largest - 1, "mic")
    assert _first_draws(1, "mic", largest) != _first_draws(1, "mic", largest - 1)
    assert _first_draws(largest, "mic", largest) == _first_draws(largest, "mic", largest)


@pytest.mark.unit
@pytest.mark.parametrize("name", [chr(0xD800), "mic" + chr(0xDFFF), chr(0xD83D) + "x"], ids=["lone", "trailing", "leading"])
def test_stream_rng_rejects_a_name_that_cannot_be_encoded_as_utf8(name):
    with pytest.raises(ValueError):
        stream_rng(1, name)


@pytest.mark.unit
def test_component_names_are_keyed_by_their_exact_code_points():
    composed = stream_rng(1, chr(0xE9)).bit_generator.random_raw()
    decomposed = stream_rng(1, "e" + chr(0x301)).bit_generator.random_raw()
    assert composed == 10153296238441688080
    assert decomposed == 3160705042454193469
    assert stream_rng(1, "Mic").bit_generator.random_raw() != stream_rng(1, "mic").bit_generator.random_raw()
    assert stream_rng(1, "mic ").bit_generator.random_raw() != stream_rng(1, "mic").bit_generator.random_raw()
