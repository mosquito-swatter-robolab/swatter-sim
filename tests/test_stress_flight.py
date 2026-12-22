from itertools import pairwise

import numpy as np
import pytest


@pytest.mark.parametrize(
    ("profile", "turns", "brakes"),
    (("two_turns", 2, 0), ("three_turns", 3, 0), ("brake", 0, 1), ("mixed", 2, 1)),
)
def test_stress_flight_has_distinct_early_maneuvers(profile: str, turns: int, brakes: int) -> None:
    from swatter.sim.stress_flight import StressMosquito

    flight = StressMosquito((0.18, 0.20, 0.521), (0.0, -0.5, 0.0), profile)
    states = (flight.reset(300000), *(flight.step() for _ in range(115)))
    assert states == (flight.reset(300000), *(flight.step() for _ in range(115)))
    events = flight.maneuvers
    assert sum(event.kind == "turn" for event in events) == turns
    assert sum(event.kind == "brake" for event in events) == brakes
    assert all(0 < event.start_tick < event.end_tick <= 115 for event in events)
    assert all(first.end_tick <= second.start_tick for first, second in pairwise(events))
    for event in events:
        before = np.asarray(states[event.start_tick].vel_world_mps)
        after = np.asarray(states[event.end_tick].vel_world_mps)
        if event.kind == "turn":
            cosine = np.dot(before, after) / (np.linalg.norm(before) * np.linalg.norm(after))
            assert cosine < np.cos(np.deg2rad(24))
        else:
            assert np.linalg.norm(before) - np.linalg.norm(after) >= 0.15

    positions = np.asarray([state.pos_world_m for state in states])
    assert np.max(np.linalg.norm(np.diff(positions, axis=0), axis=1)) < 0.004
