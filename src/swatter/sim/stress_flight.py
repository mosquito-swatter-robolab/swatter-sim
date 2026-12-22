"""Seeded abrupt synthetic flight profiles for robustness evaluation."""
from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar, cast

import numpy as np

from swatter.constants import TICK_S
from swatter.contracts import MosquitoState, Vec3
from swatter.eval.seeds import stream_rng


@dataclass(frozen=True)
class Maneuver:
    start_tick: int
    end_tick: int
    kind: str


class StressMosquito:
    PROFILES = ("two_turns", "three_turns", "brake", "mixed")
    _SCHEDULES: ClassVar[dict[str, tuple[tuple[int, str], ...]]] = {
        "two_turns": ((24, "turn"), (60, "turn")),
        "three_turns": ((24, "turn"), (54, "turn"), (84, "turn")),
        "brake": ((24, "brake"),),
        "mixed": ((24, "turn"), (54, "turn"), (84, "brake")),
    }

    def __init__(self, start_world_m: Vec3, velocity_world_mps: Vec3, profile: str) -> None:
        if profile not in self._SCHEDULES:
            raise ValueError(f"unknown stress profile: {profile}")
        self._start = np.asarray(start_world_m, dtype=float)
        velocity = np.asarray(velocity_world_mps, dtype=float)
        self._initial_velocity = velocity
        self.profile = profile
        self.maneuvers: tuple[Maneuver, ...] = ()
        self.reset(0)

    def reset(self, seed: int) -> MosquitoState:
        position_rng = stream_rng(seed, "mosquito.stress_position")
        event_rng = stream_rng(seed, "mosquito.stress_events")
        self._origin = self._start + position_rng.uniform(-0.018, 0.018, size=3)
        self._events: dict[int, tuple[int, str, np.ndarray | float]] = {}
        self._event_start_velocity: dict[int, np.ndarray] = {}
        maneuvers: list[Maneuver] = []
        velocity = self._initial_velocity.copy()
        for start, kind in self._SCHEDULES[self.profile]:
            duration = 15
            end = start + duration
            self._event_start_velocity[start] = velocity.copy()
            if kind == "turn":
                angle = float(event_rng.uniform(29.0, 43.0)) * np.pi / 180.0
                sign = -1.0 if len(maneuvers) % 2 else 1.0
                c, s = np.cos(sign * angle), np.sin(sign * angle)
                target = velocity.copy()
                target[0], target[1] = c * velocity[0] - s * velocity[1], s * velocity[0] + c * velocity[1]
                target[2] += float(event_rng.uniform(-0.045, 0.045))
                target *= np.linalg.norm(velocity) / np.linalg.norm(target)
                target[1] = -abs(target[1])
                target *= np.linalg.norm(velocity) / np.linalg.norm(target)
                self._events[start] = (end, kind, target)
                velocity = target.copy()
            else:
                reduction = float(event_rng.uniform(0.17, 0.23))
                self._events[start] = (end, kind, reduction)
                velocity *= max(0.0, (np.linalg.norm(velocity) - reduction) / np.linalg.norm(velocity))
            maneuvers.append(Maneuver(start, end, kind))
        self.maneuvers = tuple(maneuvers)
        self._event_targets: dict[int, np.ndarray] = {}
        velocity = self._initial_velocity.copy()
        for event in self.maneuvers:
            if event.kind == "turn":
                velocity = np.asarray(self._events[event.start_tick][2], dtype=float)
            else:
                speed = max(0.0, np.linalg.norm(velocity) - float(self._events[event.start_tick][2]))
                velocity *= speed / np.linalg.norm(velocity)
            self._event_targets[event.start_tick] = velocity.copy()
        self._tick = 0
        self._position = self._origin.copy()
        self._velocity = self._initial_velocity.copy()
        self._state = self._make_state()
        return self._state

    def _make_state(self) -> MosquitoState:
        return MosquitoState(self._tick, cast(Vec3, tuple(map(float, self._position))), cast(Vec3, tuple(map(float, self._velocity))))

    def step(self) -> MosquitoState:
        self._tick += 1
        self._velocity = self._initial_velocity.copy()
        for event in self.maneuvers:
            if self._tick < event.start_tick:
                break
            target = self._event_targets[event.start_tick]
            if self._tick >= event.end_tick:
                self._velocity = target.copy()
            else:
                fraction = (self._tick - event.start_tick) / (event.end_tick - event.start_tick)
                start_velocity = self._event_start_velocity[event.start_tick]
                self._velocity = start_velocity + (target - start_velocity) * fraction
                break
        old_velocity = np.asarray(self._state.vel_world_mps)
        self._position += 0.5 * (old_velocity + self._velocity) * TICK_S
        self._state = self._make_state()
        return self._state
