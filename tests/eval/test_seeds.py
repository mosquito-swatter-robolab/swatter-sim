import pytest

from swatter.eval.seeds import DEV_SEEDS, HELDOUT_SEEDS


@pytest.mark.unit
def test_seed_sets_are_disjoint_and_sized():
    assert len(DEV_SEEDS) == 1000 and len(HELDOUT_SEEDS) == 1000
    assert not set(DEV_SEEDS) & set(HELDOUT_SEEDS)


@pytest.mark.unit
@pytest.mark.parametrize("seeds, start, stop", [(DEV_SEEDS, 0, 1_000), (HELDOUT_SEEDS, 100_000, 101_000)])
def test_seed_lists_are_exact_ordered_integer_tuples(seeds, start, stop):
    assert type(seeds) is tuple
    assert all(type(seed) is int for seed in seeds)
    assert seeds == tuple(range(start, stop))
