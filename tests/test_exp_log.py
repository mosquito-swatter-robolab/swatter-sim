import argparse
import json
import sys

import pytest

from swatter.exp_log import DEFAULT_PROFILE, RunLog, add_log_profile_args, parse_window

FIELDS = ["physics_tick_index", "sim_time_s", "elapsed_s", "fx"]


def rows(n=200):
    return [{"physics_tick_index": i, "sim_time_s": 4.7 + i * 5e-5, "elapsed_s": i * 5e-5, "fx": i * 0.125} for i in range(n)]


def run(out, profile, window=None, n=200):
    log = RunLog(out, profile, window)
    log.settings({"seed": 102, "brain_seed": 0})
    log.event(4.7, 0.0, "start", "detail")
    table = log.tick_table("contact_wrench_by_tick.csv", FIELDS)
    for r in rows(n):
        table.write(r)
    log.metrics({"entered": True, "min_gap_mm": 0.2})
    return log.finish()


def test_default_profile_for_new_experiments_is_light():
    parser = argparse.ArgumentParser()
    add_log_profile_args(parser)
    args = parser.parse_args([])
    assert DEFAULT_PROFILE == "light" and args.log_profile == "light" and args.wrench_window is None
    assert parser.parse_args(["--log-profile", "precise"]).log_profile == "precise"


def test_light_writes_required_outputs_and_no_tick_tables(tmp_path):
    manifest = run(tmp_path, "light")
    assert sorted(p.name for p in tmp_path.iterdir()) == ["events.csv", "log_profile.json", "settings.json", "summary.json"]
    assert json.loads((tmp_path / "settings.json").read_text())["seed"] == 102
    assert json.loads((tmp_path / "summary.json").read_text())["entered"] is True
    assert "start" in (tmp_path / "events.csv").read_text()
    assert manifest["tick_tables"]["contact_wrench_by_tick.csv"] == {"keep": "none", "rows_written": 0, "rows_dropped": 200}


def test_light_window_keeps_only_rows_inside_window(tmp_path):
    manifest = run(tmp_path, "light", window="0.001,0.002")
    kept = (tmp_path / "contact_wrench_by_tick.csv").read_text().splitlines()
    assert len(kept) - 1 == 20
    entry = manifest["tick_tables"]["contact_wrench_by_tick.csv"]
    assert entry["keep"] == "window" and entry["rows_written"] == 20 and entry["rows_dropped"] == 180


def test_precise_matches_existing_diagnose_csv_format(tmp_path):
    sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1] / "experiments"))
    import diagnose_landed_fruit_feeding_12 as old

    run(tmp_path / "new", "precise")
    old_path = tmp_path / "old.csv"
    old.write_csv(old_path, FIELDS, rows())
    assert (tmp_path / "new" / "contact_wrench_by_tick.csv").read_bytes() == old_path.read_bytes()


def test_light_output_is_smaller_than_precise(tmp_path):
    run(tmp_path / "light", "light", n=5000)
    run(tmp_path / "precise", "precise", n=5000)
    def size(d):
        return sum(p.stat().st_size for p in d.iterdir())

    assert size(tmp_path / "light") * 5 < size(tmp_path / "precise")


def test_settings_require_seed_and_finish_requires_metrics(tmp_path):
    log = RunLog(tmp_path)
    with pytest.raises(ValueError):
        log.settings({"x": 1})
    log.settings({"seed": 1})
    with pytest.raises(ValueError):
        log.finish()


def test_window_rejected_for_precise_and_parse_window():
    assert parse_window("0.1,0.2") == (0.1, 0.2) and parse_window(None) is None
    with pytest.raises(ValueError):
        parse_window("0.2,0.1")
    with pytest.raises(ValueError):
        RunLog("x_unused", "precise", "0.1,0.2")
