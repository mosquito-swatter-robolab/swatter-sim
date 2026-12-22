import numpy as np


def test_maneuvering_flight_changes_speed_and_heading_and_repeats_by_seed() -> None:
    from swatter.sim.camera_demo import ManeuveringMosquito

    flight = ManeuveringMosquito((0.18, 0.20, 0.521), (0.0, -0.5, 0.0))

    def trace(seed: int) -> tuple:
        start = flight.reset(seed)
        return (start, *(flight.step() for _ in range(200)))

    first = trace(0)
    assert first == trace(0)
    second = trace(1)
    assert first != second

    for states in (first, second):
        assert [state.tick for state in states] == list(range(201))
        velocities = np.asarray([state.vel_world_mps for state in states])
        speeds = np.linalg.norm(velocities, axis=1)
        assert np.ptp(speeds) > 0.05
        headings = velocities / speeds[:, None]
        assert np.max(np.linalg.norm(headings - headings[0], axis=1)) > 0.2
        positions = np.asarray([state.pos_world_m for state in states])
        assert np.max(np.linalg.norm(np.diff(positions, axis=0), axis=1)) < 0.004
