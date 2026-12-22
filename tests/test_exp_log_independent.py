import argparse
import ast
import csv
import json
import runpy
import sys
from pathlib import Path

import pytest
from diagnose_landed_fruit_feeding_12 import write_csv

from swatter.exp_log import DEFAULT_PROFILE, PROFILES, RunLog, add_log_profile_args, parse_window

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
BASELINE = REPORTS / "landed-fruit-feeding-12"
RUNNER = ROOT / "experiments" / "lightlog_diagnose_01.py"
CONDITION = "pose08_seed102_brain000_env000"
RUN_ARGS = ["--condition", CONDITION, "--source", "pose08", "--brain-seed", "0", "--environment-seed", "0"]
FIELDS = ["sim_time_s", "elapsed_s", "value"]
TIMES = [0.0, 0.25, 0.375, 0.5, 0.75]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def test_profiles_and_default_arguments():
    assert PROFILES == ("light", "precise")
    assert DEFAULT_PROFILE == "light"
    parser = argparse.ArgumentParser()
    add_log_profile_args(parser)
    assert parser.parse_args([]).log_profile == "light"
    assert parser.parse_args(["--log-profile", "precise"]).log_profile == "precise"
    window = parser.parse_args(["--wrench-window", "0.25,0.5"]).wrench_window
    assert (parse_window(window) if isinstance(window, str) else window) == (0.25, 0.5)
    assert parse_window(None) is None


def test_light_files_contents_and_per_table_accounting(tmp_path):
    log = RunLog(tmp_path)
    settings = {"seed": 0, "step_s": 0.25}
    log.settings(settings)
    log.event(42.25, 0.25, "contact", "left,right")
    log.metrics({"contact_count": 1})
    counts = {"contact.csv": 2, "pose.csv": 3}
    for name, count in counts.items():
        table = log.tick_table(name, FIELDS)
        for elapsed in TIMES[:count]:
            table.write({"sim_time_s": 42 + elapsed, "elapsed_s": elapsed, "value": 1})
    log.finish()
    assert {p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*") if p.is_file()} == {
        "settings.json", "events.csv", "summary.json", "log_profile.json"
    }
    assert read_json(tmp_path / "settings.json").items() >= settings.items()
    assert read_json(tmp_path / "summary.json")["contact_count"] == 1
    assert rows(tmp_path / "events.csv") == [
        {"sim_time_s": "42.25", "elapsed_s": "0.25", "event": "contact", "detail": "left,right"}
    ]
    manifest = read_json(tmp_path / "log_profile.json")
    assert manifest["log_profile"] == "light"
    for name, count in counts.items():
        record = manifest["tick_tables"][name]
        assert (record["keep"], record["rows_written"], record["rows_dropped"]) == ("none", 0, count)


def test_elapsed_window_includes_start_excludes_end(tmp_path):
    log = RunLog(tmp_path, wrench_window=parse_window("0.25,0.5"))
    log.settings({"seed": 4})
    table = log.tick_table("wrench.csv", FIELDS)
    for elapsed in TIMES:
        table.write({"sim_time_s": 15 + elapsed, "elapsed_s": elapsed, "value": elapsed})
    log.metrics({"n": 5})
    log.finish()
    assert [float(row["elapsed_s"]) for row in rows(tmp_path / "wrench.csv")] == [0.25, 0.375]
    record = read_json(tmp_path / "log_profile.json")["tick_tables"]["wrench.csv"]
    assert record["keep"]
    assert (record["rows_written"], record["rows_dropped"]) == (2, 3)


def test_precise_bytes_match_legacy_writer(tmp_path):
    log = RunLog(tmp_path, profile="precise")
    log.settings({"seed": 3})
    table = log.tick_table("wrench.csv", FIELDS)
    samples = [
        {"value": value, "elapsed_s": elapsed, "sim_time_s": 11 + elapsed}
        for elapsed, value in zip(TIMES, [None, 0, '접촉,"왼쪽"', "a\nb", 1.23e-12], strict=True)
    ]
    for sample in samples:
        table.write(sample)
    log.metrics({"n": len(samples)})
    log.finish()
    reference = tmp_path / "legacy.csv"
    write_csv(reference, FIELDS, samples)
    assert (tmp_path / "wrench.csv").read_bytes() == reference.read_bytes()
    record = read_json(tmp_path / "log_profile.json")["tick_tables"]["wrench.csv"]
    assert (record["keep"], record["rows_written"], record["rows_dropped"]) == ("all", 5, 0)


def test_settings_require_seed(tmp_path):
    log = RunLog(tmp_path)
    log.metrics({"n": 0})
    with pytest.raises(ValueError):
        log.settings({"condition": "probe"})
        log.finish()


def test_finish_requires_metrics(tmp_path):
    log = RunLog(tmp_path)
    log.settings({"seed": 7})
    with pytest.raises(ValueError):
        log.finish()


@pytest.mark.parametrize("text", ["0.25,0.25", "0.5,0.25"])
def test_invalid_window_order(text):
    with pytest.raises(ValueError):
        parse_window(text)


def test_precise_rejects_window(tmp_path):
    with pytest.raises(ValueError):
        log = RunLog(tmp_path, profile="precise", wrench_window=(0.25, 0.5))
        log.settings({"seed": 8})
        log.metrics({"n": 0})
        log.finish()


@pytest.mark.parametrize("number", [10, 11, 12])
def test_legacy_scripts_have_no_profile_dependency(number):
    script = ROOT / "experiments" / f"diagnose_landed_fruit_feeding_{number}.py"
    tree = ast.parse(script.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            for name in [getattr(node, "module", "") or "", *(alias.name for alias in node.names)]:
                assert {"exp_log", "lightlog_diagnose_01"}.isdisjoint(name.split("."))


def test_runner_parser_defaults(monkeypatch):
    class Parsed(Exception):
        pass

    parse = argparse.ArgumentParser.parse_args
    def capture(parser, *args, **kwargs):
        raise Parsed(parse(parser, *args, **kwargs))

    monkeypatch.setattr(sys, "argv", [str(RUNNER), *RUN_ARGS])
    monkeypatch.setattr(argparse.ArgumentParser, "parse_args", capture)
    with pytest.raises(Parsed) as caught:
        runpy.run_path(str(RUNNER), run_name="__main__")
    args = caught.value.args[0]
    assert args.log_profile == "light"
    folder = Path(args.out).resolve()
    assert all(folder != path.resolve() for path in REPORTS.glob("landed-fruit-feeding-*") if path.is_dir())


@pytest.mark.parametrize("output", [BASELINE, Path("reports") / "unused" / ".." / BASELINE.name])
def test_runner_rejects_resolved_baseline(output, monkeypatch):
    def baseline_files():
        files = {}
        for path in BASELINE.rglob("*"):
            if path.is_file():
                metadata = path.stat()
                files[path.relative_to(BASELINE)] = (metadata.st_size, metadata.st_mtime_ns)
        return files

    monkeypatch.chdir(ROOT)
    monkeypatch.setattr(sys, "argv", [str(RUNNER), *RUN_ARGS, "--out", str(output)])
    before = baseline_files()
    with pytest.raises(SystemExit) as caught:
        runpy.run_path(str(RUNNER), run_name="__main__")
    assert caught.value.code not in (0, None)
    assert baseline_files() == before


def test_small_run_pair_without_downloads(tmp_path):
    samples = [
        {"sim_time_s": 42.0 + elapsed, "elapsed_s": elapsed, "value": index}
        for index, elapsed in enumerate(TIMES)
    ]
    for profile in ("light", "precise"):
        log = RunLog(tmp_path / profile, profile=profile)
        log.settings({"seed": 3})
        table = log.tick_table("contact_wrench_by_tick.csv", FIELDS)
        for row in samples:
            table.write(row)
        log.event(42.25, 0.25, "contact", "left,right")
        log.metrics({"n": len(samples)})
        log.finish()
    for name in ("summary.json", "events.csv", "settings.json"):
        assert (tmp_path / "light" / name).read_bytes() == (tmp_path / "precise" / name).read_bytes()
    name = "contact_wrench_by_tick.csv"
    assert not (tmp_path / "light" / name).exists()
    write_csv(tmp_path / "reference.csv", FIELDS, samples)
    assert (tmp_path / "precise" / name).read_bytes() == (tmp_path / "reference.csv").read_bytes()


def recorded_pairs():
    smoke = REPORTS / "lightlog-smoke-01"
    light, precise = (smoke / run / CONDITION for run in ("run_light", "run_precise"))
    baseline = BASELINE / CONDITION
    if all(folder.is_dir() for folder in (light, precise, baseline)):
        return [(light, precise, baseline)]
    return []


@pytest.mark.parametrize(("light", "precise", "baseline"), recorded_pairs())
def test_recorded_smoke_pair_and_baseline_bytes(light, precise, baseline):
    assert [p.relative_to(light).as_posix() for p in light.rglob("*.csv")] == ["events.csv"]
    for name in ("summary.json", "events.csv", "run_proof.json", "settings.json"):
        assert (light / name).read_bytes() == (precise / name).read_bytes(), name
    name = "contact_wrench_by_tick.csv"
    assert (precise / name).stat().st_size == (baseline / name).stat().st_size > 0
    with (precise / name).open("rb") as captured, (baseline / name).open("rb") as original:
        while chunk := original.read(1024 * 1024):
            assert captured.read(len(chunk)) == chunk
        assert not captured.read(1)
