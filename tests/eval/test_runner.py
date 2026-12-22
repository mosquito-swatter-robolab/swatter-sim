import math
from dataclasses import FrozenInstanceError, fields, replace

import pytest

from swatter.constants import LOCK_TIMEOUT_TICKS, MAX_TICKS, TICK_S
from swatter.contracts import AimCommand, Components, MicEvent, MosquitoState, SwatterPose, TargetEstimate
from swatter.eval.runner import EpisodeResult, Report, evaluate, paired_hits, run_episode
from swatter.eval.seeds import DEV_SEEDS, stream_rng
from swatter.eval.stats import mcnemar_exact, wilson_interval
from swatter.stubs import (
    AllCamerasSelector,
    AlwaysFalseMic,
    AlwaysOnRig,
    FixedRig,
    LeadAim,
    NullAim,
    PerfectMic,
    RecordingArm,
    ScriptedArm,
    ScriptedMosquito,
    SilentMic,
    StraightMosquito,
    TeleportArm,
    TruthEstimator,
)

IDENTITY = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
O = (0.0, 0.0, 0.0)
FAR = (10.0, 0.0, 0.0)
ABOVE = (0.0, 0.0, 5.0)
START_M = (1.5, 0.1, 0.2)
VELOCITY_MPS = (-1.0, 0.0, 0.0)
MIC_RANGE_M = 1.0
LEAD_TICKS = 10
START_POSE = SwatterPose(0, (0.0, 0.0, 1.0), IDENTITY)
CAMERAS = (0, 1)
SEEDS = DEV_SEEDS[:20]


class NeverLocks:
    def update(self, tick, detections):
        return None


class OffByOneMosquito:
    def __init__(self):
        self._tick = 0

    def reset(self, seed):
        self._tick = 0
        return MosquitoState(0, FAR, O)

    def step(self):
        self._tick += 2 if self._tick == 0 else 1
        return MosquitoState(self._tick, FAR, O)


class LateArm:
    def __init__(self):
        self._tick = 0

    def reset(self):
        self._tick = 0
        return SwatterPose(0, ABOVE, IDENTITY)

    def step(self, command):
        self._tick += 1
        return SwatterPose(self._tick - 1 if self._tick == 3 else self._tick, ABOVE, IDENTITY)


class HalfTurnArm:
    def __init__(self, turn_tick):
        self._tick = 0
        self._turn_tick = turn_tick

    def reset(self):
        self._tick = 0
        return SwatterPose(0, ABOVE, IDENTITY)

    def step(self, command):
        self._tick += 1
        if self._tick < self._turn_tick:
            return SwatterPose(self._tick, ABOVE, IDENTITY)
        cos, sin = math.cos(3.14), math.sin(3.14)
        return SwatterPose(self._tick, ABOVE, ((cos, -sin, 0.0), (sin, cos, 0.0), (0.0, 0.0, 1.0)))


def make_components(**overrides):
    mosquito = overrides.pop("mosquito", None) or StraightMosquito(START_M, VELOCITY_MPS)
    parts = {
        "mosquito": mosquito,
        "mic": PerfectMic(MIC_RANGE_M),
        "selector": AllCamerasSelector(CAMERAS),
        "rig": FixedRig(CAMERAS),
        "estimator": TruthEstimator(mosquito),
        "aim": LeadAim(),
        "arm": TeleportArm(START_POSE),
    }
    parts.update(overrides)
    return Components(**parts)


def make_oracle_components():
    return make_components()


def make_null_aim_components():
    return make_components(aim=NullAim())


def make_always_on_components():
    return make_components(rig=AlwaysOnRig(CAMERAS))


def expected_first_tick_in_mic_range(seed):
    mosquito = StraightMosquito(START_M, VELOCITY_MPS)
    state = mosquito.reset(seed)
    while math.sqrt(sum(value * value for value in state.pos_world_m)) >= MIC_RANGE_M:
        state = mosquito.step()
    return state.tick


@pytest.mark.system
def test_oracle_stubs_hit_every_dev_seed():
    report = evaluate(make_oracle_components, SEEDS)
    assert (report.episodes, report.hits, report.hit_rate) == (20, 20, 1.0)
    assert all(result.hit for result in report.results)


@pytest.mark.system
@pytest.mark.parametrize("seed", [0, 3, 17])
def test_oracle_episode_timeline(seed):
    mic_tick = expected_first_tick_in_mic_range(seed)
    assert mic_tick > 1
    result = run_episode(make_oracle_components(), seed)
    assert result == EpisodeResult(
        seed=seed,
        hit=True,
        hit_tick=mic_tick + LEAD_TICKS,
        first_mic_tick=mic_tick,
        lock_tick=mic_tick,
        false_alarms=0,
        frames_processed=len(CAMERAS) * LEAD_TICKS,
        ticks_run=mic_tick + LEAD_TICKS,
    )


@pytest.mark.system
def test_null_aim_never_hits():
    report = evaluate(make_null_aim_components, SEEDS[:3])
    assert report.hits == 0
    assert report.hit_rate == 0.0
    assert all(result.ticks_run == MAX_TICKS and result.hit_tick is None for result in report.results)


@pytest.mark.system
def test_same_seed_gives_identical_result():
    assert run_episode(make_oracle_components(), 3) == run_episode(make_oracle_components(), 3)
    assert evaluate(make_oracle_components, SEEDS[:5]) == evaluate(make_oracle_components, SEEDS[:5])


@pytest.mark.system
def test_different_seeds_give_different_episodes():
    report = evaluate(make_oracle_components, DEV_SEEDS[:40])
    assert len({result.hit_tick for result in report.results}) > 1


@pytest.mark.system
def test_silent_mic_ends_cleanly_with_no_frames():
    result = run_episode(make_components(mic=SilentMic()), 0, max_ticks=300)
    assert result == EpisodeResult(0, False, None, None, None, 0, 0, 300)


@pytest.mark.system
def test_false_alarm_is_counted_and_cameras_switch_off():
    rig = FixedRig(CAMERAS)
    components = make_components(mic=AlwaysFalseMic(period_ticks=1000), estimator=NeverLocks(), rig=rig)
    result = run_episode(components, 0, max_ticks=600)
    assert result.false_alarms == 1
    assert result.frames_processed == len(CAMERAS) * LOCK_TIMEOUT_TICKS
    assert (result.first_mic_tick, result.lock_tick, result.hit) == (1, None, False)
    assert rig.active() == ()


@pytest.mark.system
def test_repeated_false_alarms_are_each_counted():
    components = make_components(mic=AlwaysFalseMic(period_ticks=300), estimator=NeverLocks())
    result = run_episode(components, 0, max_ticks=900)
    assert result.false_alarms == 3
    assert result.frames_processed == 3 * len(CAMERAS) * LOCK_TIMEOUT_TICKS
    assert result.first_mic_tick == 1


@pytest.mark.system
def test_gated_rig_processes_fewer_frames_than_always_on():
    for seed in SEEDS[:3]:
        mic_tick = expected_first_tick_in_mic_range(seed)
        gated = run_episode(make_components(aim=NullAim()), seed, max_ticks=600)
        always = run_episode(make_components(aim=NullAim(), rig=AlwaysOnRig(CAMERAS)), seed, max_ticks=600)
        assert gated.frames_processed == len(CAMERAS) * (600 - mic_tick + 1)
        assert always.frames_processed == len(CAMERAS) * 600
        assert (gated.lock_tick, always.lock_tick) == (mic_tick, 1)
        assert gated.false_alarms == always.false_alarms == 0


@pytest.mark.system
def test_always_on_rig_also_hits():
    report = evaluate(make_always_on_components, SEEDS[:5])
    assert report.hits == 5
    assert all(result.hit_tick == 1 + LEAD_TICKS for result in report.results)


@pytest.mark.system
def test_report_summarises_its_results():
    report = evaluate(make_oracle_components, SEEDS)
    assert type(report) is Report
    assert tuple(result.seed for result in report.results) == tuple(SEEDS)
    assert report.results == tuple(run_episode(make_oracle_components(), seed) for seed in SEEDS)
    assert report.hit_rate_ci == wilson_interval(20, 20)
    assert report.mean_lock_delay_ticks == 0.0
    assert report.false_alarms == 0
    assert report.frames_processed == sum(result.frames_processed for result in report.results)


@pytest.mark.system
def test_report_counts_come_from_the_episodes():
    mixed = {seed: (make_oracle_components if seed % 3 else make_null_aim_components) for seed in SEEDS[:6]}
    order = iter(SEEDS[:6])
    report = evaluate(lambda: mixed[next(order)](), SEEDS[:6])
    hits = sum(1 for seed in SEEDS[:6] if seed % 3)
    assert (report.episodes, report.hits) == (6, hits)
    assert report.hit_rate == hits / 6
    assert report.hit_rate_ci == wilson_interval(hits, 6)
    assert [result.hit for result in report.results] == [bool(seed % 3) for seed in SEEDS[:6]]


@pytest.mark.system
def test_mean_lock_delay_is_none_when_nothing_locked_and_averages_otherwise():
    silent = evaluate(lambda: make_components(mic=SilentMic()), SEEDS[:2])
    assert silent.mean_lock_delay_ticks is None

    class LocksLater:
        def __init__(self, inner, delay):
            self._inner = inner
            self._delay = delay
            self._seen = 0

        def update(self, tick, detections):
            estimate = self._inner.update(tick, detections)
            if estimate is None:
                return None
            self._seen += 1
            return estimate if self._seen > self._delay else None

    delays = iter([4, 8])

    def factory():
        components = make_components(aim=NullAim())
        return replace(components, estimator=LocksLater(components.estimator, next(delays)))

    report = evaluate(factory, SEEDS[:2])
    assert [result.lock_tick - result.first_mic_tick for result in report.results] == [4, 8]
    assert report.mean_lock_delay_ticks == 6.0


@pytest.mark.system
def test_swatter_arriving_one_tick_after_mosquito_left_is_not_hit():
    mosquito = ScriptedMosquito([O] * 6 + [FAR])
    arm = ScriptedArm([ABOVE] * 6 + [O])
    result = run_episode(make_components(mosquito=mosquito, arm=arm, mic=SilentMic()), 0, max_ticks=20)
    assert result.hit is False


@pytest.mark.system
def test_mosquito_arriving_one_tick_after_swatter_left_is_not_hit():
    mosquito = ScriptedMosquito([FAR] * 6 + [O])
    arm = ScriptedArm([O] * 6 + [ABOVE])
    result = run_episode(make_components(mosquito=mosquito, arm=arm, mic=SilentMic()), 0, max_ticks=20)
    assert result.hit is False


@pytest.mark.system
def test_crossing_inside_one_interval_reports_the_closing_tick():
    mosquito = ScriptedMosquito([(0.0, 0.0, -0.05)] * 4 + [(0.0, 0.0, 0.05)])
    arm = ScriptedArm([O])
    result = run_episode(make_components(mosquito=mosquito, arm=arm, mic=SilentMic()), 0, max_ticks=20)
    assert (result.hit, result.hit_tick, result.ticks_run) == (True, 4, 4)


@pytest.mark.system
def test_stationary_overlap_at_reset_is_hit_at_tick_one():
    components = make_components(mosquito=ScriptedMosquito([O]), arm=ScriptedArm([O]), mic=SilentMic())
    result = run_episode(components, 0, max_ticks=20)
    assert (result.hit, result.hit_tick, result.ticks_run) == (True, 1, 1)


@pytest.mark.system
def test_hit_on_the_last_allowed_tick_counts_and_one_tick_later_does_not():
    path = [(0.0, 0.0, -0.05)] * 5 + [(0.0, 0.0, 0.05)]
    on_time = run_episode(make_components(mosquito=ScriptedMosquito(path), arm=ScriptedArm([O]), mic=SilentMic()), 0, max_ticks=5)
    too_late = run_episode(make_components(mosquito=ScriptedMosquito(path), arm=ScriptedArm([O]), mic=SilentMic()), 0, max_ticks=4)
    assert (on_time.hit, on_time.hit_tick, on_time.ticks_run) == (True, 5, 5)
    assert (too_late.hit, too_late.hit_tick, too_late.ticks_run) == (False, None, 4)


@pytest.mark.system
def test_no_sensor_work_is_done_on_the_tick_of_the_hit():
    rig = AlwaysOnRig(CAMERAS)
    components = make_components(mosquito=ScriptedMosquito([FAR, FAR, FAR, O]), arm=ScriptedArm([O]), rig=rig, mic=SilentMic())
    result = run_episode(components, 0, max_ticks=20)
    assert (result.hit_tick, result.frames_processed) == (3, 2 * len(CAMERAS))


@pytest.mark.system
def test_arm_never_receives_a_command_from_its_own_tick():
    arm = RecordingArm(TeleportArm(START_POSE))
    components = make_components(mosquito=StraightMosquito((0.8, 0.1, 0.2), VELOCITY_MPS), arm=arm)
    run_episode(components, 3, max_ticks=50)
    assert arm.commands[0] is None
    assert any(command is not None for command in arm.commands)
    for step_index, command in enumerate(arm.commands):
        assert command is None or command.tick == step_index


@pytest.mark.system
def test_misnumbered_tick_raises():
    with pytest.raises(ValueError):
        run_episode(make_components(mosquito=OffByOneMosquito()), 0, max_ticks=5)
    with pytest.raises(ValueError):
        run_episode(make_components(arm=LateArm(), mic=SilentMic()), 0, max_ticks=5)


@pytest.mark.system
def test_a_turn_the_oracle_refuses_is_an_error_not_a_miss():
    with pytest.raises(ValueError):
        run_episode(make_components(arm=HalfTurnArm(turn_tick=3), mic=SilentMic()), 0, max_ticks=10)
    with pytest.raises(ValueError):
        evaluate(lambda: make_components(arm=HalfTurnArm(turn_tick=3), mic=SilentMic()), SEEDS[:2])
    quiet = run_episode(make_components(arm=HalfTurnArm(turn_tick=30), mic=SilentMic()), 0, max_ticks=10)
    assert quiet.hit is False


@pytest.mark.unit
@pytest.mark.parametrize("seeds", [(), (1, 2, 1), (0, 0)])
def test_evaluate_rejects_empty_or_repeated_seeds(seeds):
    with pytest.raises(ValueError):
        evaluate(make_oracle_components, seeds)


@pytest.mark.unit
@pytest.mark.parametrize("max_ticks", [0, -1])
def test_run_episode_rejects_a_non_positive_tick_budget(max_ticks):
    with pytest.raises(ValueError):
        run_episode(make_oracle_components(), 0, max_ticks=max_ticks)


@pytest.mark.system
def test_paired_hits_aligns_two_reports_by_seed():
    oracle = evaluate(make_oracle_components, SEEDS[:4])
    null = evaluate(make_null_aim_components, SEEDS[:4])
    first, second = paired_hits(oracle, null)
    assert first == (True, True, True, True)
    assert second == (False, False, False, False)
    assert all(type(value) is bool for value in first + second)
    assert mcnemar_exact(first, second) == (4, 0, 0.125)


@pytest.mark.system
def test_paired_hits_rejects_reports_over_different_seeds():
    base = evaluate(make_oracle_components, (0, 1, 2))
    with pytest.raises(ValueError):
        paired_hits(base, evaluate(make_oracle_components, (0, 1)))
    with pytest.raises(ValueError):
        paired_hits(base, evaluate(make_oracle_components, (0, 2, 1)))
    with pytest.raises(ValueError):
        paired_hits(base, evaluate(make_oracle_components, (0, 1, 3)))


@pytest.mark.unit
def test_result_and_report_fields():
    assert [field.name for field in fields(EpisodeResult)] == [
        "seed",
        "hit",
        "hit_tick",
        "first_mic_tick",
        "lock_tick",
        "false_alarms",
        "frames_processed",
        "ticks_run",
    ]
    assert [field.name for field in fields(Report)] == [
        "episodes",
        "hits",
        "hit_rate",
        "hit_rate_ci",
        "mean_lock_delay_ticks",
        "false_alarms",
        "frames_processed",
        "results",
    ]


@pytest.mark.unit
@pytest.mark.parametrize("seed", [0, 1, 999, 100000])
def test_mosquito_start_offset_is_the_stated_draw(seed):
    offset = stream_rng(seed, "mosquito.start").uniform(-0.028, 0.028, size=3)
    state = StraightMosquito(START_M, VELOCITY_MPS).reset(seed)
    assert state == MosquitoState(0, tuple(START_M[axis] + float(offset[axis]) for axis in range(3)), VELOCITY_MPS)
    assert all(type(value) is float for value in state.pos_world_m + state.vel_world_mps)
    assert math.dist(state.pos_world_m, START_M) < 0.05


@pytest.mark.unit
def test_mosquito_start_differs_between_seeds_and_repeats_for_one_seed():
    mosquito = StraightMosquito(START_M, VELOCITY_MPS)
    starts = [mosquito.reset(seed).pos_world_m for seed in (0, 1, 2, 0)]
    assert starts[0] == starts[3]
    assert len(set(starts)) == 3


@pytest.mark.unit
def test_straight_mosquito_moves_at_constant_velocity_from_its_start():
    mosquito = StraightMosquito(START_M, (0.5, -0.25, 1.0))
    start = mosquito.reset(5)
    states = [mosquito.step() for _ in range(1000)]
    assert [state.tick for state in states] == list(range(1, 1001))
    last = states[-1]
    for axis, speed in enumerate((0.5, -0.25, 1.0)):
        assert last.pos_world_m[axis] == pytest.approx(start.pos_world_m[axis] + speed * TICK_S * 1000, abs=1e-12)
    assert mosquito.state == last
    assert mosquito.reset(5) == start


@pytest.mark.system
def test_the_mosquito_does_not_depend_on_the_other_components():
    variants = [
        make_components(),
        make_components(aim=NullAim()),
        make_components(aim=NullAim(), rig=AlwaysOnRig(CAMERAS)),
        make_components(arm=ScriptedArm([ABOVE])),
        make_components(estimator=NeverLocks()),
    ]
    mic_ticks = {run_episode(components, 11, max_ticks=400).first_mic_tick for components in variants}
    assert mic_ticks == {expected_first_tick_in_mic_range(11)}


@pytest.mark.unit
def test_scripted_stubs_hold_their_last_entry():
    mosquito = ScriptedMosquito([O, FAR])
    assert mosquito.reset(9) == MosquitoState(0, O, O)
    assert [mosquito.step() for _ in range(3)] == [MosquitoState(tick, FAR, O) for tick in (1, 2, 3)]
    arm = ScriptedArm([O, ABOVE])
    assert arm.reset() == SwatterPose(0, O, IDENTITY)
    command = AimCommand(0, FAR, 1)
    assert [arm.step(command) for _ in range(3)] == [SwatterPose(tick, ABOVE, IDENTITY) for tick in (1, 2, 3)]


@pytest.mark.unit
def test_mic_stubs():
    inside = MosquitoState(7, (0.6, 0.0, 0.8), O)
    outside = MosquitoState(8, (0.6, 0.0, 0.81), O)
    event = PerfectMic(1.0001).sense(inside)
    assert (event.tick_acquired, event.tick_arrived, event.bearing_sigma_rad) == (7, 7, 0.0)
    assert event.bearing_world_unit == pytest.approx((0.6, 0.0, 0.8), abs=1e-12)
    assert PerfectMic(1.0001).sense(outside) is None
    assert SilentMic().sense(inside) is None
    periodic = AlwaysFalseMic(period_ticks=3)
    fired = [periodic.sense(MosquitoState(tick, FAR, O)) is not None for tick in range(1, 8)]
    assert fired == [True, False, False, True, False, False, True]


@pytest.mark.unit
def test_rig_stubs():
    rig = FixedRig((0, 1, 2))
    truth = MosquitoState(4, O, O)
    assert rig.camera_ids() == (0, 1, 2)
    assert rig.active() == ()
    assert rig.observe(truth) == ()
    rig.set_active((2, 0))
    assert rig.active() == (2, 0)
    detections = rig.observe(truth)
    assert [(d.camera_id, d.tick_acquired, d.tick_arrived, d.u_px, d.v_px) for d in detections] == [(2, 4, 4, 0.0, 0.0), (0, 4, 4, 0.0, 0.0)]
    with pytest.raises(ValueError):
        rig.set_active((5,))
    always = AlwaysOnRig((0, 1))
    always.set_active(())
    assert always.active() == (0, 1)
    assert len(always.observe(truth)) == 2
    assert AllCamerasSelector((0, 1)).select(PerfectMic(100.0).sense(MosquitoState(1, FAR, O))) == (0, 1)


@pytest.mark.unit
@pytest.mark.parametrize("rig", [FixedRig((0, 1, 2, 3)), AlwaysOnRig((0, 1, 2, 3))])
def test_rig_calibrations_form_a_ring_looking_at_the_origin(rig):
    calibrations = rig.calibrations()
    assert [calibration.camera_id for calibration in calibrations] == [0, 1, 2, 3]
    assert len({calibration.pos_world_m for calibration in calibrations}) == 4
    for calibration in calibrations:
        position = calibration.pos_world_m
        assert math.sqrt(sum(value * value for value in position)) == pytest.approx(1.5, abs=1e-12)
        rows = calibration.rot_world_from_camera
        for first in range(3):
            for second in range(3):
                dot = sum(rows[first][axis] * rows[second][axis] for axis in range(3))
                assert dot == pytest.approx(1.0 if first == second else 0.0, abs=1e-12)
        optical_axis = tuple(rows[axis][2] for axis in range(3))
        assert optical_axis == pytest.approx(tuple(-value / 1.5 for value in position), abs=1e-12)
        assert calibration.width_px > 0 and calibration.height_px > 0


@pytest.mark.unit
def test_estimator_and_aim_stubs():
    mosquito = ScriptedMosquito([O, (0.1, 0.2, 0.3)])
    mosquito.reset(0)
    truth = mosquito.step()
    rig = FixedRig((0, 1))
    estimator = TruthEstimator(mosquito)
    assert estimator.update(1, ()) is None
    rig.set_active((0,))
    assert estimator.update(1, rig.observe(truth)) is None
    rig.set_active((0, 1))
    estimate = estimator.update(1, rig.observe(truth))
    assert (estimate.tick, estimate.pos_world_m, estimate.vel_world_mps) == (1, (0.1, 0.2, 0.3), O)
    moving = TargetEstimate(5, (1.0, 2.0, 3.0), (10.0, 0.0, -5.0), estimate.cov_6x6)
    command = LeadAim().aim(moving, START_POSE)
    assert (command.tick, command.strike_tick) == (5, 5 + LEAD_TICKS)
    assert command.strike_point_world_m == pytest.approx((1.0 + 10.0 * TICK_S * LEAD_TICKS, 2.0, 3.0 - 5.0 * TICK_S * LEAD_TICKS), abs=1e-12)
    assert NullAim().aim(moving, START_POSE) is None


@pytest.mark.unit
def test_teleport_arm_moves_at_the_strike_tick_of_the_command_it_holds():
    arm = TeleportArm(START_POSE)
    assert arm.reset() == START_POSE
    first = AimCommand(1, (0.3, 0.0, 0.0), 4)
    later = AimCommand(2, (0.9, 0.9, 0.9), 12)
    poses = [arm.step(None), arm.step(first), arm.step(later), arm.step(later), arm.step(None)]
    assert [pose.tick for pose in poses] == [1, 2, 3, 4, 5]
    assert [pose.center_world_m for pose in poses] == [START_POSE.center_world_m] * 3 + [(0.3, 0.0, 0.0)] * 2
    assert all(pose.rot_world_from_swatter == IDENTITY for pose in poses)
    following = [arm.step(later) for _ in range(7)]
    assert following[-1] == SwatterPose(12, (0.9, 0.9, 0.9), IDENTITY)
    assert following[-2].center_world_m == (0.3, 0.0, 0.0)


@pytest.mark.unit
def test_recording_arm_stores_every_command_and_passes_poses_through():
    inner = ScriptedArm([O, ABOVE])
    arm = RecordingArm(inner)
    assert arm.reset() == SwatterPose(0, O, IDENTITY)
    command = AimCommand(0, FAR, 3)
    assert arm.step(None) == SwatterPose(1, ABOVE, IDENTITY)
    assert arm.step(command) == SwatterPose(2, ABOVE, IDENTITY)
    assert arm.commands == [None, command]


class CountingSelector:
    def __init__(self):
        self.calls = 0

    def select(self, event):
        self.calls += 1
        return (0, 1) if self.calls == 1 else (1,)


@pytest.mark.system
def test_cameras_are_selected_only_while_none_is_active():
    selector = CountingSelector()
    rig = FixedRig(CAMERAS)
    components = make_components(selector=selector, rig=rig, aim=NullAim())
    result = run_episode(components, 0, max_ticks=600)
    mic_tick = expected_first_tick_in_mic_range(0)
    assert selector.calls == 1
    assert rig.active() == (0, 1)
    assert result.frames_processed == 2 * (600 - mic_tick + 1)


@pytest.mark.system
def test_cameras_are_selected_again_after_a_false_alarm():
    selector = CountingSelector()
    rig = FixedRig(CAMERAS)
    components = make_components(mic=AlwaysFalseMic(period_ticks=300), estimator=NeverLocks(), selector=selector, rig=rig)
    result = run_episode(components, 0, max_ticks=400)
    assert selector.calls == 2
    assert rig.active() == (1,)
    assert result.false_alarms == 1
    assert result.frames_processed == 2 * LOCK_TIMEOUT_TICKS + 100


@pytest.mark.system
def test_mean_lock_delay_ignores_episodes_without_a_lock():
    makers = iter([lambda: make_components(mic=SilentMic()), make_null_aim_components, lambda: make_components(mic=SilentMic())])
    report = evaluate(lambda: next(makers)(), SEEDS[:3])
    assert [result.lock_tick is None for result in report.results] == [True, False, True]
    assert report.mean_lock_delay_ticks == 0.0

    class LocksAfterFour:
        def __init__(self, inner):
            self._inner = inner
            self._seen = 0

        def update(self, tick, detections):
            estimate = self._inner.update(tick, detections)
            if estimate is None:
                return None
            self._seen += 1
            return estimate if self._seen > 4 else None

    def delayed():
        components = make_components(aim=NullAim())
        return replace(components, estimator=LocksAfterFour(components.estimator))

    makers = iter([delayed, lambda: make_components(mic=SilentMic())])
    report = evaluate(lambda: next(makers)(), SEEDS[:2])
    assert report.mean_lock_delay_ticks == 4.0


@pytest.mark.system
def test_report_sums_false_alarms_and_frames_over_episodes():
    def factory():
        return make_components(mic=AlwaysFalseMic(period_ticks=1000), estimator=NeverLocks())

    report = evaluate(factory, SEEDS[:2])
    alarms_per_episode = MAX_TICKS // 1000
    assert [result.false_alarms for result in report.results] == [alarms_per_episode] * 2
    assert report.false_alarms == 2 * alarms_per_episode
    assert report.frames_processed == 2 * alarms_per_episode * len(CAMERAS) * LOCK_TIMEOUT_TICKS


class WrongResetMosquito:
    def __init__(self):
        self._tick = 0

    def reset(self, seed):
        self._tick = 0
        return MosquitoState(7, O, O)

    def step(self):
        self._tick += 1
        return MosquitoState(self._tick, O, O)


class WrongResetArm:
    def __init__(self):
        self._tick = 0

    def reset(self):
        self._tick = 0
        return SwatterPose(3, O, IDENTITY)

    def step(self, command):
        self._tick += 1
        return SwatterPose(self._tick, O, IDENTITY)


@pytest.mark.system
def test_a_reset_state_that_is_not_tick_zero_raises():
    with pytest.raises(ValueError):
        run_episode(make_components(mosquito=WrongResetMosquito(), arm=ScriptedArm([O]), mic=SilentMic()), 0, max_ticks=1)
    with pytest.raises(ValueError):
        run_episode(make_components(mosquito=ScriptedMosquito([O]), arm=WrongResetArm(), mic=SilentMic()), 0, max_ticks=1)


@pytest.mark.unit
def test_teleport_arm_strikes_on_the_step_that_takes_a_command_due_now():
    arm = TeleportArm(START_POSE)
    arm.reset()
    assert arm.step(AimCommand(0, (0.3, 0.0, 0.0), 1)) == SwatterPose(1, (0.3, 0.0, 0.0), IDENTITY)
    assert arm.step(AimCommand(1, (0.5, 0.0, 0.0), 3)) == SwatterPose(2, (0.3, 0.0, 0.0), IDENTITY)
    assert arm.step(None) == SwatterPose(3, (0.5, 0.0, 0.0), IDENTITY)
    assert arm.step(AimCommand(3, (0.7, 0.0, 0.0), 5)).center_world_m == (0.5, 0.0, 0.0)
    assert arm.step(None).center_world_m == (0.7, 0.0, 0.0)


@pytest.mark.unit
def test_teleport_arm_does_not_take_a_command_whose_strike_tick_has_passed():
    arm = TeleportArm(START_POSE)
    arm.reset()
    arm.step(None)
    assert arm.step(AimCommand(1, (0.3, 0.0, 0.0), 1)) == SwatterPose(2, START_POSE.center_world_m, IDENTITY)
    assert arm.step(AimCommand(2, (0.5, 0.0, 0.0), 4)).center_world_m == START_POSE.center_world_m
    assert arm.step(None).center_world_m == (0.5, 0.0, 0.0)


@pytest.mark.system
@pytest.mark.parametrize("lead_ticks", [1, 2, 10, 25])
def test_oracle_hits_at_the_lead_it_was_given(lead_ticks):
    mic_tick = expected_first_tick_in_mic_range(4)
    result = run_episode(make_components(aim=LeadAim(lead_ticks)), 4)
    assert (result.hit, result.hit_tick, result.lock_tick) == (True, mic_tick + lead_ticks, mic_tick)


@pytest.mark.unit
def test_perfect_mic_bearing_and_range_do_not_overflow_or_underflow():
    near = PerfectMic(1.0).sense(MosquitoState(1, (1e-200, 0.0, 0.0), O))
    assert near.bearing_world_unit == pytest.approx((1.0, 0.0, 0.0), abs=1e-12)
    far = PerfectMic(1e201).sense(MosquitoState(1, (1e200, 0.0, 0.0), O))
    assert far.bearing_world_unit == pytest.approx((1.0, 0.0, 0.0), abs=1e-12)
    assert PerfectMic(1.0).sense(MosquitoState(1, O, O)).bearing_world_unit == (0.0, 0.0, 1.0)


@pytest.mark.system
def test_paired_hits_keeps_each_episode_in_its_seed_position():
    seeds = SEEDS[:4]
    first_makers = iter([make_oracle_components, make_null_aim_components, make_oracle_components, make_null_aim_components])
    second_makers = iter([make_null_aim_components, make_oracle_components, make_oracle_components, make_null_aim_components])
    first = evaluate(lambda: next(first_makers)(), seeds)
    second = evaluate(lambda: next(second_makers)(), seeds)
    assert paired_hits(first, second) == ((True, False, True, False), (False, True, True, False))
    assert mcnemar_exact(*paired_hits(first, second)) == (1, 1, 1.0)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("position", "expected"),
    [
        ((5e-324, 5e-324, 0.0), (math.sqrt(0.5), math.sqrt(0.5), 0.0)),
        ((0.0, -5e-324, 0.0), (0.0, -1.0, 0.0)),
        ((3e-300, 0.0, -4e-300), (0.6, 0.0, -0.8)),
        ((30.0, 40.0, 0.0), (0.6, 0.8, 0.0)),
    ],
)
def test_perfect_mic_bearing_is_a_unit_vector_at_any_scale(position, expected):
    event = PerfectMic(100.0).sense(MosquitoState(1, position, O))
    assert event.bearing_world_unit == pytest.approx(expected, abs=1e-12)
    assert math.hypot(*event.bearing_world_unit) == pytest.approx(1.0, abs=1e-12)


@pytest.mark.unit
def test_perfect_mic_decides_on_the_exact_distance():
    just_inside = (0.5, 0.8660254037844386, 0.0)
    just_outside = (0.5, 0.8660254037844387, 0.0)
    assert math.hypot(*just_inside) == math.hypot(*just_outside) == 1.0
    assert PerfectMic(1.0).sense(MosquitoState(1, just_inside, O)) is not None
    assert PerfectMic(1.0).sense(MosquitoState(1, just_outside, O)) is None
    assert PerfectMic(1.0).sense(MosquitoState(1, (1.0, 0.0, 0.0), O)) is None
    assert PerfectMic(1.0).sense(MosquitoState(1, (0.0, -1.0, 0.0), O)) is None
    assert PerfectMic(1.0).sense(MosquitoState(1, (0.9999999999999999, 0.0, 0.0), O)) is not None
    assert PerfectMic(5.0).sense(MosquitoState(1, (3.0, 4.0, 0.0), O)) is None
    assert PerfectMic(5.000000000000001).sense(MosquitoState(1, (3.0, 4.0, 0.0), O)) is not None


@pytest.mark.unit
@pytest.mark.parametrize(
    ("start", "velocity"),
    [
        ((100.00000000000001, 0.0, 0.0), VELOCITY_MPS),
        ((0.0, -1e308, 0.0), VELOCITY_MPS),
        ((0.0, 0.0, float("inf")), VELOCITY_MPS),
        ((float("nan"), 0.0, 0.0), VELOCITY_MPS),
        (START_M, (1e308, 0.0, 0.0)),
        (START_M, (0.0, -10000.000000000002, 0.0)),
        (START_M, (0.0, 0.0, float("nan"))),
    ],
)
def test_straight_mosquito_rejects_a_start_or_velocity_outside_its_domain(start, velocity):
    with pytest.raises(ValueError):
        StraightMosquito(start, velocity)


@pytest.mark.unit
def test_straight_mosquito_accepts_the_limits_of_its_domain_and_stays_finite():
    mosquito = StraightMosquito((100.0, -100.0, 0.0), (10000.0, -10000.0, 0.0))
    mosquito.reset(0)
    last = [mosquito.step() for _ in range(MAX_TICKS)][-1]
    assert all(math.isfinite(value) for value in last.pos_world_m)
    assert last.pos_world_m[0] == pytest.approx(100.0 + 10000.0 * TICK_S * MAX_TICKS, abs=0.03)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("position", "velocity"),
    [
        ((-1e308, 0.0, 0.0), (1e308, 0.0, 0.0)),
        ((0.0, 1e7, 0.0), O),
        (O, (0.0, 0.0, 10000.000000000002)),
        ((float("nan"), 0.0, 0.0), O),
        (O, (float("inf"), 0.0, 0.0)),
    ],
)
def test_lead_aim_rejects_an_estimate_outside_its_domain(position, velocity):
    covariance = tuple(tuple(0.0 for _ in range(6)) for _ in range(6))
    with pytest.raises(ValueError):
        LeadAim(1000).aim(TargetEstimate(0, position, velocity, covariance), START_POSE)


@pytest.mark.unit
def test_lead_aim_accepts_a_mosquito_that_has_flown_far():
    covariance = tuple(tuple(0.0 for _ in range(6)) for _ in range(6))
    command = LeadAim(MAX_TICKS).aim(TargetEstimate(0, (1e6, 0.0, 0.0), (10000.0, 0.0, 0.0), covariance), START_POSE)
    assert command.strike_point_world_m == pytest.approx((1e6 + 10000.0 * TICK_S * MAX_TICKS, 0.0, 0.0), abs=1e-6)


class TickScriptMosquito:
    def __init__(self, ticks):
        self._ticks = list(ticks)
        self._index = 0

    def reset(self, seed):
        self._index = 0
        return MosquitoState(self._ticks[0], FAR, O)

    def step(self):
        self._index += 1
        return MosquitoState(self._ticks[self._index], FAR, O)


class TickScriptArm:
    def __init__(self, ticks):
        self._ticks = list(ticks)
        self._index = 0

    def reset(self):
        self._index = 0
        return SwatterPose(self._ticks[0], ABOVE, IDENTITY)

    def step(self, command):
        self._index += 1
        return SwatterPose(self._ticks[self._index], ABOVE, IDENTITY)


GOOD_TICKS = [0, 1, 2, 3]


@pytest.mark.system
@pytest.mark.parametrize(
    ("mosquito_ticks", "arm_ticks"),
    [
        ([-1, 1, 2, 3], GOOD_TICKS),
        ([1, 1, 2, 3], GOOD_TICKS),
        (GOOD_TICKS, [-1, 1, 2, 3]),
        (GOOD_TICKS, [1, 1, 2, 3]),
        ([0, 1, 1, 3], GOOD_TICKS),
        ([0, 1, 3, 3], GOOD_TICKS),
        (GOOD_TICKS, [0, 1, 1, 3]),
        (GOOD_TICKS, [0, 1, 3, 3]),
    ],
)
def test_any_tick_that_is_too_low_or_too_high_raises(mosquito_ticks, arm_ticks):
    components = make_components(mosquito=TickScriptMosquito(mosquito_ticks), arm=TickScriptArm(arm_ticks), mic=SilentMic())
    with pytest.raises(ValueError):
        run_episode(components, 0, max_ticks=3)


@pytest.mark.system
def test_correctly_numbered_scripted_ticks_run_to_the_end():
    components = make_components(mosquito=TickScriptMosquito(GOOD_TICKS), arm=TickScriptArm(GOOD_TICKS), mic=SilentMic())
    assert run_episode(components, 0, max_ticks=3).ticks_run == 3


@pytest.mark.system
def test_an_episode_of_a_single_tick_is_allowed():
    result = run_episode(make_components(mic=SilentMic()), 0, max_ticks=1)
    assert (result.hit, result.ticks_run) == (False, 1)
    assert run_episode(make_components(mic=SilentMic()), 0, max_ticks=2).ticks_run == 2


@pytest.mark.unit
def test_results_and_reports_cannot_be_changed_after_the_fact():
    report = evaluate(make_oracle_components, SEEDS[:1])
    with pytest.raises(FrozenInstanceError):
        report.hits = 0
    with pytest.raises(FrozenInstanceError):
        report.results[0].hit = False


@pytest.mark.system
def test_mean_lock_delay_is_a_true_mean_of_differences():
    class LocksAfter:
        def __init__(self, inner, delay):
            self._inner = inner
            self._delay = delay
            self._seen = 0

        def update(self, tick, detections):
            estimate = self._inner.update(tick, detections)
            if estimate is None:
                return None
            self._seen += 1
            return estimate if self._seen > self._delay else None

    delays = iter([4, 9])

    def factory():
        components = make_components(aim=NullAim())
        return replace(components, estimator=LocksAfter(components.estimator, next(delays)))

    report = evaluate(factory, SEEDS[:2])
    assert [result.lock_tick - result.first_mic_tick for result in report.results] == [4, 9]
    assert all(result.first_mic_tick > 9 for result in report.results)
    assert report.mean_lock_delay_ticks == 6.5


@pytest.mark.system
def test_a_false_alarm_window_restarts_from_zero_when_the_mic_fires_on_the_next_tick():
    components = make_components(mic=AlwaysFalseMic(period_ticks=LOCK_TIMEOUT_TICKS), estimator=NeverLocks())
    result = run_episode(components, 0, max_ticks=3 * LOCK_TIMEOUT_TICKS)
    assert result.false_alarms == 3
    assert result.frames_processed == 3 * len(CAMERAS) * LOCK_TIMEOUT_TICKS


@pytest.mark.system
def test_evaluate_accepts_more_than_three_hundred_distinct_seeds():
    report = evaluate(lambda: make_components(mosquito=ScriptedMosquito([O]), arm=ScriptedArm([O]), mic=SilentMic()), DEV_SEEDS[:300])
    assert (report.episodes, report.hits) == (300, 300)
    assert tuple(result.seed for result in report.results) == DEV_SEEDS[:300]


@pytest.mark.system
def test_mean_lock_delay_is_negative_when_the_lock_precedes_the_first_mic_event():
    seed = SEEDS[0]
    mic_tick = expected_first_tick_in_mic_range(seed)
    report = evaluate(lambda: make_components(aim=NullAim(), rig=AlwaysOnRig(CAMERAS)), (seed,))
    assert (report.results[0].lock_tick, report.results[0].first_mic_tick) == (1, mic_tick)
    assert report.mean_lock_delay_ticks == float(1 - mic_tick)


def determinant(rows):
    a, b, c = rows
    return (
        a[0] * (b[1] * c[2] - b[2] * c[1])
        - a[1] * (b[0] * c[2] - b[2] * c[0])
        + a[2] * (b[0] * c[1] - b[1] * c[0])
    )


@pytest.mark.unit
@pytest.mark.parametrize("camera_ids", [(0,), (4, 9, 2), (0, 1, 2, 3), (0, 1, 2, 3, 4, 5, 6)])
@pytest.mark.parametrize("rig_type", [FixedRig, AlwaysOnRig])
def test_rig_exact_calibration_of_every_camera(rig_type, camera_ids):
    calibrations = rig_type(camera_ids).calibrations()
    count = len(camera_ids)
    assert tuple(calibration.camera_id for calibration in calibrations) == camera_ids
    for index, calibration in enumerate(calibrations):
        angle = 2.0 * math.pi * index / count
        expected_position = (1.5 * math.cos(angle), 1.5 * math.sin(angle), 0.0)
        assert calibration.pos_world_m == pytest.approx(expected_position, abs=1e-12)
        assert calibration.focal_length_px == (800.0, 800.0)
        assert calibration.principal_point_px == (320.0, 240.0)
        assert (calibration.width_px, calibration.height_px) == (640, 480)
        rows = calibration.rot_world_from_camera
        optical_axis = tuple(rows[axis][2] for axis in range(3))
        image_down = tuple(rows[axis][1] for axis in range(3))
        image_right = tuple(rows[axis][0] for axis in range(3))
        assert optical_axis == pytest.approx((-math.cos(angle), -math.sin(angle), 0.0), abs=1e-12)
        assert image_down == pytest.approx((0.0, 0.0, -1.0), abs=1e-12)
        assert image_right == pytest.approx((-math.sin(angle), math.cos(angle), 0.0), abs=1e-12)
        assert determinant(rows) == pytest.approx(1.0, abs=1e-12)


@pytest.mark.unit
def test_always_false_mic_event_is_exact():
    mic = AlwaysFalseMic(period_ticks=2)
    assert mic.sense(MosquitoState(7, FAR, O)) == MicEvent(7, 7, (1.0, 0.0, 0.0), 0.0)
    assert mic.sense(MosquitoState(8, FAR, O)) is None
    assert mic.sense(MosquitoState(9, O, O)) == MicEvent(9, 9, (1.0, 0.0, 0.0), 0.0)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("position", "expected"),
    [
        ((0.0, 0.5, 0.0), (0.0, 1.0, 0.0)),
        ((0.0, -0.5, 0.0), (0.0, -1.0, 0.0)),
        ((0.0, 0.0, 0.5), (0.0, 0.0, 1.0)),
        ((0.0, 0.0, -0.5), (0.0, 0.0, -1.0)),
        ((-0.5, 0.0, 0.0), (-1.0, 0.0, 0.0)),
        ((0.4, 0.3, 0.0), (0.8, 0.6, 0.0)),
        ((0.0, 0.4, 0.3), (0.0, 0.8, 0.6)),
        ((0.3, 0.0, -0.4), (0.6, 0.0, -0.8)),
        ((-0.2, 0.4, -0.4), (-1 / 3, 2 / 3, -2 / 3)),
    ],
)
def test_perfect_mic_bearing_in_every_direction(position, expected):
    event = PerfectMic(1.0).sense(MosquitoState(3, position, O))
    assert event == MicEvent(3, 3, event.bearing_world_unit, 0.0)
    assert event.bearing_world_unit == pytest.approx(expected, abs=1e-12)


@pytest.mark.unit
def test_truth_estimator_covariance_and_detection_count():
    mosquito = ScriptedMosquito([O, (0.1, 0.2, 0.3)])
    mosquito.reset(0)
    truth = mosquito.step()
    rig = FixedRig((0, 1, 2))
    rig.set_active((0, 1, 2))
    estimate = TruthEstimator(mosquito).update(1, rig.observe(truth))
    assert estimate == TargetEstimate(1, (0.1, 0.2, 0.3), O, tuple(tuple(0.0 for _ in range(6)) for _ in range(6)))
    assert len(estimate.cov_6x6) == 6 and all(len(row) == 6 for row in estimate.cov_6x6)


@pytest.mark.unit
def test_lead_aim_leads_every_axis():
    covariance = tuple(tuple(0.0 for _ in range(6)) for _ in range(6))
    estimate = TargetEstimate(5, (1.0, 2.0, 3.0), (7.0, -3.0, 0.7), covariance)
    command = LeadAim(25).aim(estimate, START_POSE)
    lead_s = TICK_S * 25
    assert command.strike_point_world_m == pytest.approx((1.0 + 7.0 * lead_s, 2.0 - 3.0 * lead_s, 3.0 + 0.7 * lead_s), abs=1e-12)
    assert (command.tick, command.strike_tick) == (5, 30)


@pytest.mark.unit
def test_lead_aim_position_limit_is_one_thousand_kilometres():
    covariance = tuple(tuple(0.0 for _ in range(6)) for _ in range(6))
    assert LeadAim().aim(TargetEstimate(0, (1e6, -1e6, 1e6), O, covariance), START_POSE) is not None
    for position in ((1000000.5, 0.0, 0.0), (0.0, -1000000.5, 0.0), (0.0, 0.0, 1000000.5)):
        with pytest.raises(ValueError):
            LeadAim().aim(TargetEstimate(0, position, O, covariance), START_POSE)


@pytest.mark.unit
def test_straight_mosquito_position_on_every_axis_at_uneven_speeds():
    velocity = (0.7, -0.3, 0.9)
    mosquito = StraightMosquito(START_M, velocity)
    start = mosquito.reset(8)
    for tick in range(1, 8):
        state = mosquito.step()
        expected = tuple(start.pos_world_m[axis] + velocity[axis] * TICK_S * tick for axis in range(3))
        assert state == MosquitoState(tick, state.pos_world_m, velocity)
        assert state.pos_world_m == pytest.approx(expected, abs=1e-15)
