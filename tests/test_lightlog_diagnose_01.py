import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
import lightlog_diagnose_01 as runner

BASE = ["--condition", "c", "--source", "pose08", "--source-seed", "102", "--brain-seed", "0", "--environment-seed", "0"]


def test_help_lists_log_profile_with_light_default(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["lightlog_diagnose_01.py", "--help"])
    with pytest.raises(SystemExit) as exc:
        runner.main()
    assert exc.value.code == 0
    text = capsys.readouterr().out
    assert "--log-profile" in text and "light (default)" in text and "--wrench-window" in text and "--duration-s" in text


def test_refuses_to_write_into_the_experiment_12_folder(monkeypatch):
    target = ROOT / "reports" / "landed-fruit-feeding-12"
    monkeypatch.setattr(sys, "argv", ["lightlog_diagnose_01.py", *BASE, "--out", str(target)])
    with pytest.raises(SystemExit) as exc:
        runner.main()
    assert "experiment-12" in str(exc.value)
    monkeypatch.setattr(sys, "argv", ["lightlog_diagnose_01.py", *BASE, "--out", str(target / ".." / "landed-fruit-feeding-12")])
    with pytest.raises(SystemExit):
        runner.main()


def test_default_output_folder_is_not_an_existing_experiment_folder():
    assert runner.OUT == ROOT / "reports" / "lightlog-smoke-01"
    assert runner.OUT != ROOT / "reports" / "landed-fruit-feeding-12"


def test_existing_diagnose_12_is_not_wired_to_the_new_profiles():
    text = (ROOT / "experiments" / "diagnose_landed_fruit_feeding_12.py").read_text(encoding="utf-8")
    assert "exp_log" not in text and "--log-profile" not in text
