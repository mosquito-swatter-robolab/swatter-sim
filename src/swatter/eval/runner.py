from collections.abc import Callable, Sequence
from dataclasses import dataclass

from swatter.constants import LOCK_TIMEOUT_TICKS, MAX_TICKS, SWATTER_HALF_EXTENTS_M
from swatter.contracts import AimCommand, Components
from swatter.eval.hit import swept_hit
from swatter.eval.stats import wilson_interval


@dataclass(frozen=True)
class EpisodeResult:
    seed: int
    hit: bool
    hit_tick: int | None
    first_mic_tick: int | None
    lock_tick: int | None
    false_alarms: int
    frames_processed: int
    ticks_run: int


@dataclass(frozen=True)
class Report:
    episodes: int
    hits: int
    hit_rate: float
    hit_rate_ci: tuple[float, float]
    mean_lock_delay_ticks: float | None
    false_alarms: int
    frames_processed: int
    results: tuple[EpisodeResult, ...]


def run_episode(
    components: Components,
    seed: int,
    max_ticks: int = MAX_TICKS,
    half_extents_m: tuple[float, float, float] = SWATTER_HALF_EXTENTS_M,
) -> EpisodeResult:
    if max_ticks < 1:
        raise ValueError("max_ticks must be at least 1")

    previous_truth = components.mosquito.reset(seed)
    previous_pose = components.arm.reset()
    if previous_truth.tick != 0 or previous_pose.tick != 0:
        raise ValueError("component reset ticks must be zero")
    pending_command: AimCommand | None = None
    hit_tick: int | None = None
    first_mic_tick: int | None = None
    lock_tick: int | None = None
    false_alarms = 0
    frames_processed = 0
    active_without_lock = 0

    for tick in range(1, max_ticks + 1):
        truth = components.mosquito.step()
        pose = components.arm.step(pending_command)
        if truth.tick != tick or pose.tick != tick:
            raise ValueError("component ticks must match the episode tick")
        if swept_hit(
            previous_truth.pos_world_m,
            truth.pos_world_m,
            previous_pose,
            pose,
            half_extents_m,
        ):
            hit_tick = tick
            break

        event = components.mic.sense(truth)
        if event is not None:
            if first_mic_tick is None:
                first_mic_tick = tick
            if not components.rig.active():
                components.rig.set_active(components.selector.select(event))

        detections = components.rig.observe(truth)
        active_count = len(components.rig.active())
        frames_processed += active_count
        estimate = components.estimator.update(tick, detections)
        if estimate is not None and lock_tick is None:
            lock_tick = tick

        if not active_count:
            active_without_lock = 0
        elif lock_tick is None:
            active_without_lock += 1
            if active_without_lock >= LOCK_TIMEOUT_TICKS:
                false_alarms += 1
                components.rig.set_active(())
                active_without_lock = 0

        pending_command = components.aim.aim(estimate, pose) if estimate is not None else None
        previous_truth, previous_pose = truth, pose

    return EpisodeResult(
        seed=seed,
        hit=hit_tick is not None,
        hit_tick=hit_tick,
        first_mic_tick=first_mic_tick,
        lock_tick=lock_tick,
        false_alarms=false_alarms,
        frames_processed=frames_processed,
        ticks_run=tick,
    )


def evaluate(
    factory: Callable[[], Components],
    seeds: Sequence[int],
    *,
    max_ticks: int = MAX_TICKS,
    half_extents_m: tuple[float, float, float] = SWATTER_HALF_EXTENTS_M,
) -> Report:
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("seeds must be nonempty and unique")
    results = tuple(run_episode(factory(), seed, max_ticks=max_ticks, half_extents_m=half_extents_m) for seed in seeds)
    episodes = len(results)
    hits = sum(result.hit for result in results)
    delays = [
        result.lock_tick - result.first_mic_tick
        for result in results
        if result.lock_tick is not None and result.first_mic_tick is not None
    ]
    return Report(
        episodes=episodes,
        hits=hits,
        hit_rate=hits / episodes,
        hit_rate_ci=wilson_interval(hits, episodes),
        mean_lock_delay_ticks=sum(delays) / len(delays) if delays else None,
        false_alarms=sum(result.false_alarms for result in results),
        frames_processed=sum(result.frames_processed for result in results),
        results=results,
    )


def paired_hits(first: Report, second: Report) -> tuple[tuple[bool, ...], tuple[bool, ...]]:
    if tuple(result.seed for result in first.results) != tuple(result.seed for result in second.results):
        raise ValueError("reports must have the same seeds in the same order")
    return (
        tuple(bool(result.hit) for result in first.results),
        tuple(bool(result.hit) for result in second.results),
    )
