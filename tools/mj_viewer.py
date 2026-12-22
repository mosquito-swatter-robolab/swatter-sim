import argparse
import csv
import json
import re
import sys
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import mujoco
import numpy as np

SPEEDS = (0.25, 0.5, 1.0, 2.0, 4.0)
TIME_COLUMNS = ("time", "time_s", "sim_time_s", "t")
WIDE_QPOS = re.compile(r"^qpos[_\[]?(\d+)\]?$")

KEY_SPACE = 32
KEY_MINUS = 45
KEY_EQUAL = 61
KEY_RIGHT = 262
KEY_LEFT = 263
KEY_PAGE_UP = 266
KEY_PAGE_DOWN = 267
KEY_HOME = 268
KEY_F9 = 298
KEY_F10 = 299

KEY_HELP = """Keys:
  space          pause / resume
  - / =          slower / faster (0.25x, 0.5x, 1x, 2x, 4x)
  left / right   one frame back / forward while paused
  PgUp / PgDn    1 s back / forward
  Home           return to the start
  F9             toggle contact points
  F10            toggle contact forces
  close the window to quit"""


class RecordError(ValueError):
    pass


@dataclass
class Record:
    times: np.ndarray
    qpos: np.ndarray
    time_column: str
    qpos_layout: str

    @property
    def rows(self) -> int:
        return int(self.times.shape[0])

    @property
    def offset(self) -> float:
        return float(self.times[0])

    @property
    def span(self) -> float:
        return float(self.times[-1] - self.times[0])


def load_model(path: Path) -> mujoco.MjModel:
    if path.suffix.lower() == ".mjb":
        return mujoco.MjModel.from_binary_path(str(path))
    return mujoco.MjModel.from_xml_path(str(path))


def _time_column(header: Sequence[str]) -> str:
    for name in TIME_COLUMNS:
        if name in header:
            return name
    raise RecordError(f"no time column; expected one of {', '.join(TIME_COLUMNS)}")


def _json_qpos_column(header: Sequence[str], first: dict[str, str]) -> str | None:
    for name in header:
        if "qpos" in name and first.get(name, "").lstrip().startswith("["):
            return name
    return None


def _wide_qpos_columns(header: Sequence[str]) -> list[str]:
    indexed = []
    for name in header:
        match = WIDE_QPOS.match(name)
        if match:
            indexed.append((int(match.group(1)), name))
    indexed.sort()
    if [index for index, _ in indexed] != list(range(len(indexed))):
        raise RecordError("qpos columns must be numbered 0..n-1 without gaps")
    return [name for _, name in indexed]


def read_record(path: Path, nq: int) -> Record:
    csv.field_size_limit(2**31 - 1)
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        header = list(reader.fieldnames or [])
        rows = list(reader)
    if not rows:
        raise RecordError(f"record has no data rows: {path}")
    time_name = _time_column(header)
    json_name = _json_qpos_column(header, rows[0])
    if json_name is not None:
        values = [json.loads(row[json_name]) for row in rows]
        layout = f"json column {json_name}"
    else:
        names = _wide_qpos_columns(header)
        if not names:
            raise RecordError("no qpos columns; expected a JSON list column or qpos_0..qpos_n-1")
        values = [[float(row[name]) for name in names] for row in rows]
        layout = f"columns {names[0]}..{names[-1]}"
    widths = {len(item) for item in values}
    if len(widths) != 1:
        raise RecordError(f"qpos rows have different lengths: {sorted(widths)}")
    width = widths.pop()
    if width != nq:
        raise RecordError(f"record has {width} qpos values per row but the model has nq={nq}")
    times = np.array([float(row[time_name]) for row in rows])
    order = np.argsort(times, kind="stable")
    return Record(times[order], np.array(values, dtype=float)[order], time_name, layout)


@dataclass
class Transport:
    paused: bool = False
    speed_index: int = SPEEDS.index(1.0)

    @property
    def speed(self) -> float:
        return SPEEDS[self.speed_index]

    def toggle_pause(self) -> None:
        self.paused = not self.paused

    def slower(self) -> None:
        self.speed_index = max(0, self.speed_index - 1)

    def faster(self) -> None:
        self.speed_index = min(len(SPEEDS) - 1, self.speed_index + 1)

    def status(self) -> str:
        return f"speed {self.speed:g}x" + ("  PAUSED" if self.paused else "")


class Source(Protocol):
    transport: Transport

    def handle_key(self, key: int) -> bool: ...

    def advance(self, wall_seconds: float) -> None: ...

    def apply(self) -> None: ...

    def label(self) -> tuple[str, str]: ...


@dataclass
class RecordPlayer:
    model: mujoco.MjModel
    data: mujoco.MjData
    record: Record
    clock: float = 0.0
    transport: Transport = field(default_factory=Transport)
    applied: int = -1
    max_contacts: int = 0

    def __post_init__(self) -> None:
        self.relative = self.record.times - self.record.offset

    @property
    def end(self) -> float:
        return float(self.relative[-1])

    @property
    def frame(self) -> int:
        index = int(np.searchsorted(self.relative, self.clock + 1e-12, side="right")) - 1
        return min(max(index, 0), self.record.rows - 1)

    def seek(self, seconds: float) -> None:
        self.clock = min(max(seconds, 0.0), self.end)

    def step_frame(self, delta: int) -> None:
        if not self.transport.paused:
            return
        index = min(max(self.frame + delta, 0), self.record.rows - 1)
        self.clock = float(self.relative[index])

    def handle_key(self, key: int) -> bool:
        actions: dict[int, Callable[[], None]] = {
            KEY_SPACE: self.transport.toggle_pause,
            KEY_MINUS: self.transport.slower,
            KEY_EQUAL: self.transport.faster,
            KEY_LEFT: lambda: self.step_frame(-1),
            KEY_RIGHT: lambda: self.step_frame(1),
            KEY_PAGE_UP: lambda: self.seek(self.clock - 1.0),
            KEY_PAGE_DOWN: lambda: self.seek(self.clock + 1.0),
            KEY_HOME: lambda: self.seek(0.0),
        }
        action = actions.get(key)
        if action is None:
            return False
        action()
        return True

    def advance(self, wall_seconds: float) -> None:
        if not self.transport.paused:
            self.seek(self.clock + wall_seconds * self.transport.speed)

    def apply(self) -> None:
        index = self.frame
        self.data.qpos[:] = self.record.qpos[index]
        self.data.qvel[:] = 0.0
        self.data.time = float(self.record.times[index])
        mujoco.mj_forward(self.model, self.data)
        self.applied = index
        self.max_contacts = max(self.max_contacts, int(self.data.ncon))

    def label(self) -> tuple[str, str]:
        index = self.frame
        left = "time\nrecord time\nframe\nplayback"
        right = (
            f"{float(self.relative[index]):.3f} / {self.end:.3f} s\n"
            f"{float(self.record.times[index]):.4f} s\n"
            f"{index + 1} / {self.record.rows}\n"
            f"{self.transport.status()}"
        )
        return left, right


@dataclass
class LiveSimulation:
    model: mujoco.MjModel
    data: mujoco.MjData
    transport: Transport = field(default_factory=Transport)
    steps: int = 0
    max_contacts: int = 0
    max_steps_per_advance: int = 2000

    def step(self, count: int) -> None:
        for _ in range(count):
            mujoco.mj_step(self.model, self.data)
            self.steps += 1
            self.max_contacts = max(self.max_contacts, int(self.data.ncon))

    def reset(self) -> None:
        mujoco.mj_resetData(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)
        self.steps = 0

    def handle_key(self, key: int) -> bool:
        actions: dict[int, Callable[[], None]] = {
            KEY_SPACE: self.transport.toggle_pause,
            KEY_MINUS: self.transport.slower,
            KEY_EQUAL: self.transport.faster,
            KEY_RIGHT: lambda: self.step(1 if self.transport.paused else 0),
            KEY_HOME: self.reset,
        }
        action = actions.get(key)
        if action is None:
            return False
        action()
        return True

    def advance(self, wall_seconds: float) -> None:
        if self.transport.paused:
            return
        wanted = round(wall_seconds * self.transport.speed / self.model.opt.timestep)
        self.step(min(wanted, self.max_steps_per_advance))

    def apply(self) -> None:
        return None

    def label(self) -> tuple[str, str]:
        return "time\nstep\nplayback", f"{self.data.time:.3f} s\n{self.steps}\n{self.transport.status()}"


def toggle_contact_flag(options: mujoco.MjvOption, key: int) -> str | None:
    flags = {KEY_F9: ("contact points", mujoco.mjtVisFlag.mjVIS_CONTACTPOINT),
             KEY_F10: ("contact forces", mujoco.mjtVisFlag.mjVIS_CONTACTFORCE)}
    if key not in flags:
        return None
    name, flag = flags[key]
    options.flags[flag] = 0 if options.flags[flag] else 1
    return f"{name} {'on' if options.flags[flag] else 'off'}"


@dataclass
class HeadlessSummary:
    nq: int
    nu: int
    time_reached: float
    frames: int
    max_contacts: int

    def lines(self) -> list[str]:
        return [
            f"nq={self.nq}",
            f"nu={self.nu}",
            f"time_reached_s={self.time_reached:.6f}",
            f"frames_played={self.frames}",
            f"max_contacts={self.max_contacts}",
        ]


def run_headless(
    model: mujoco.MjModel, data: mujoco.MjData, record: Record | None, start: float, frames: int | None
) -> HeadlessSummary:
    if record is None:
        simulation = LiveSimulation(model, data)
        mujoco.mj_forward(model, data)
        simulation.max_contacts = int(data.ncon)
        simulation.step(frames or 0)
        return HeadlessSummary(model.nq, model.nu, float(data.time), simulation.steps, simulation.max_contacts)
    player = RecordPlayer(model, data, record)
    player.seek(start)
    first = player.frame
    last = record.rows if frames is None else min(record.rows, first + frames)
    for index in range(first, last):
        player.clock = float(player.relative[index])
        player.apply()
    reached = float(player.relative[last - 1]) if last > first else float(player.relative[first])
    return HeadlessSummary(model.nq, model.nu, reached, last - first, player.max_contacts)


def camera_id(model: mujoco.MjModel, value: str | None) -> int:
    if value is None:
        return -1
    if value.lstrip("-").isdigit():
        index = int(value)
        if -1 <= index < model.ncam:
            return index
        raise ValueError(f"camera index {index} is outside -1..{model.ncam - 1}")
    index = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, value)
    if index < 0:
        names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_CAMERA, item) for item in range(model.ncam)]
        raise ValueError(f"no camera named {value}; cameras: {', '.join(str(name) for name in names) or 'none'}")
    return int(index)


def run_window(
    model: mujoco.MjModel, data: mujoco.MjData, source: Source, close_after: float | None, camera: int = -1
) -> None:
    import mujoco.viewer

    pending: list[int] = []
    guard = threading.Lock()

    def on_key(key: int) -> None:
        with guard:
            pending.append(key)

    source.apply()
    with mujoco.viewer.launch_passive(model, data, key_callback=on_key) as handle:
        if camera >= 0:
            with handle.lock():
                handle.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
                handle.cam.fixedcamid = camera
        overlay = getattr(handle, "set_texts", None)
        if overlay is None:
            print("this MuJoCo version has no viewer text overlay; printing time and frame once per second")
        opened = time.perf_counter()
        previous = opened
        printed = 0.0
        while handle.is_running():
            now = time.perf_counter()
            if close_after is not None and now - opened >= close_after:
                break
            with guard:
                keys = list(pending)
                pending.clear()
            with handle.lock():
                for key in keys:
                    message = toggle_contact_flag(handle.opt, key)
                    if message is None and source.handle_key(key) and key in (KEY_SPACE, KEY_MINUS, KEY_EQUAL):
                        message = source.transport.status()
                    if message:
                        print(message, flush=True)
                source.advance(now - previous)
                source.apply()
            previous = now
            handle.sync()
            left, right = source.label()
            if overlay is not None:
                overlay((mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT, left, right))
            elif now - printed >= 1.0:
                printed = now
                print("  ".join(f"{a}: {b}" for a, b in zip(left.split("\n"), right.split("\n"))), flush=True)
            time.sleep(1.0 / 60.0)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mj_viewer",
        description="Open a MuJoCo scene (.xml or .mjb) in an interactive viewer, optionally playing a qpos record.",
    )
    parser.add_argument("scene", nargs="?", help="path to an MJCF (.xml) or compiled (.mjb) model")
    parser.add_argument("--record", help="CSV with a time column and qpos (JSON list column or qpos_0..qpos_n-1)")
    parser.add_argument("--start", type=float, default=0.0, help="initial playback time in seconds from the first row")
    parser.add_argument("--headless", action="store_true", help="run without a window and print a summary")
    parser.add_argument("--frames", type=int, help="headless: record frames to play, or physics steps without a record")
    parser.add_argument("--camera", help="window: fixed camera name or index to start with (-1 is the free camera)")
    parser.add_argument("--close-after", type=float, help="close the window after this many seconds")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.scene is None:
        parser.print_usage(sys.stderr)
        print("mj_viewer: error: a scene path is required", file=sys.stderr)
        return 2
    if args.frames is not None and args.frames < 0:
        print("mj_viewer: error: --frames must be zero or positive", file=sys.stderr)
        return 2
    scene = Path(args.scene)
    if not scene.is_file():
        print(f"mj_viewer: error: scene not found: {scene}", file=sys.stderr)
        return 2
    try:
        model = load_model(scene)
    except ValueError as error:
        print(f"mj_viewer: error: failed to load {scene} with MuJoCo {mujoco.__version__}: {error}", file=sys.stderr)
        return 3
    data = mujoco.MjData(model)
    record = None
    if args.record:
        try:
            record = read_record(Path(args.record), model.nq)
        except (OSError, ValueError, KeyError) as error:
            print(f"mj_viewer: error: cannot read record {args.record}: {error}", file=sys.stderr)
            return 4
    try:
        camera = camera_id(model, args.camera)
    except ValueError as error:
        print(f"mj_viewer: error: {error}", file=sys.stderr)
        return 2
    print(f"scene {scene} (MuJoCo {mujoco.__version__}) nq={model.nq} nv={model.nv} nu={model.nu}")
    if record is not None:
        print(
            f"record {args.record}: {record.rows} rows, {record.time_column} "
            f"{record.times[0]:.4f}..{record.times[-1]:.4f} s (span {record.span:.4f} s), qpos from {record.qpos_layout}"
        )
        if not 0.0 <= args.start <= record.span:
            print(f"--start {args.start} is outside 0..{record.span:.4f} s and is clamped")
    if args.headless:
        summary = run_headless(model, data, record, args.start, args.frames)
        for line in summary.lines():
            print(line)
        return 0
    print(KEY_HELP, flush=True)
    source: Source
    if record is None:
        source = LiveSimulation(model, data)
        mujoco.mj_forward(model, data)
    else:
        player = RecordPlayer(model, data, record)
        player.seek(args.start)
        source = player
    run_window(model, data, source, args.close_after, camera)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
