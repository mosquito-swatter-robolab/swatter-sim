from __future__ import annotations

import argparse
import csv
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, TextIO

PROFILES = ("light", "precise")
DEFAULT_PROFILE = "light"


def parse_window(text: str | None) -> tuple[float, float] | None:
    if not text:
        return None
    start, end = (float(x) for x in text.split(","))
    if not end > start:
        raise ValueError("--wrench-window needs END > START")
    return start, end


def add_log_profile_args(parser: argparse.ArgumentParser, default: str = DEFAULT_PROFILE) -> None:
    parser.add_argument("--log-profile", choices=PROFILES, default=default,
                        help="light (default): seed, settings, events, verdict metrics only; precise: also every per-tick table")
    parser.add_argument("--wrench-window", default=None, metavar="START,END",
                        help="light profile only: also keep per-tick rows whose elapsed_s lies in [START, END)")


class TickTable:

    def __init__(self, path: Path, fields: Sequence[str], keep: str, window: tuple[float, float] | None):
        self.path = path
        self.fields = list(fields)
        self.keep = keep
        self.window = window
        self.written = 0
        self.dropped = 0
        self._stream: TextIO | None = None
        self._writer: csv.DictWriter[str] | None = None

    def _open(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._stream = self.path.open("w", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(self._stream, fieldnames=self.fields)
        self._writer.writeheader()

    def write(self, row: Mapping[str, Any]) -> None:
        if self.keep == "none":
            self.dropped += 1
            return
        if self.keep == "window":
            assert self.window is not None
            if not self.window[0] <= float(row["elapsed_s"]) < self.window[1]:
                self.dropped += 1
                return
        if self._writer is None:
            self._open()
        assert self._writer is not None
        self._writer.writerow(row)
        self.written += 1

    def close(self) -> None:
        if self._stream is not None:
            self._stream.close()
            self._stream = None


class RunLog:

    def __init__(self, out_dir: Path | str, profile: str = DEFAULT_PROFILE, wrench_window: str | tuple[float, float] | None = None):
        if profile not in PROFILES:
            raise ValueError(f"profile must be one of {PROFILES}")
        self.out = Path(out_dir)
        self.profile = profile
        self.window = parse_window(wrench_window) if isinstance(wrench_window, str) or wrench_window is None else wrench_window
        if self.window is not None and profile == "precise":
            raise ValueError("--wrench-window applies to the light profile; precise already keeps every row")
        self.out.mkdir(parents=True, exist_ok=True)
        self._events: list[dict[str, Any]] = []
        self._tables: list[TickTable] = []
        self._settings: dict[str, Any] | None = None
        self._metrics: dict[str, Any] | None = None

    def settings(self, values: Mapping[str, Any]) -> None:
        if "seed" not in values:
            raise ValueError("settings must include the seed")
        self._settings = dict(values)

    def event(self, sim_time_s: float, elapsed_s: float, name: str, detail: str = "") -> None:
        self._events.append({"sim_time_s": sim_time_s, "elapsed_s": elapsed_s, "event": name, "detail": detail})

    def metrics(self, values: Mapping[str, Any]) -> None:
        self._metrics = dict(values)

    def tick_table(self, name: str, fields: Sequence[str], windowable: bool = True) -> TickTable:
        if self.profile == "precise":
            keep = "all"
        elif self.window is not None and windowable:
            keep = "window"
        else:
            keep = "none"
        table = TickTable(self.out / name, fields, keep, self.window)
        self._tables.append(table)
        return table

    def finish(self) -> dict[str, Any]:
        if self._settings is None or self._metrics is None:
            raise ValueError("call settings() and metrics() before finish()")
        for t in self._tables:
            t.close()
        (self.out / "settings.json").write_text(json.dumps(self._settings, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        with (self.out / "events.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=["sim_time_s", "elapsed_s", "event", "detail"])
            writer.writeheader()
            writer.writerows(self._events)
        (self.out / "summary.json").write_text(json.dumps(self._metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        manifest = {
            "log_profile": self.profile,
            "wrench_window_elapsed_s": list(self.window) if self.window else None,
            "tick_tables": {t.path.name: {"keep": t.keep, "rows_written": t.written, "rows_dropped": t.dropped} for t in self._tables},
        }
        (self.out / "log_profile.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        return manifest
