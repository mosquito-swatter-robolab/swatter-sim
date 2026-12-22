import subprocess

import gate
import pytest
import test_lock

LOCK_MISSING = "lock: tests/LOCK.json"


@pytest.fixture
def locked_repo(tmp_repo):
    test_lock.update(tmp_repo)
    return tmp_repo


@pytest.mark.unit
def test_locked_clean_tree_has_no_integrity_failures(locked_repo):
    assert gate.integrity_failures(locked_repo) == []


@pytest.mark.unit
def test_integrity_failures_is_a_list_of_strings(locked_repo, write):
    write(locked_repo, "tests/test_a.py", "def test_a():\n    assert 2 == 2\n")
    result = gate.integrity_failures(locked_repo)
    assert isinstance(result, list)
    assert all(isinstance(line, str) for line in result)


@pytest.mark.unit
def test_changed_locked_file_gives_a_lock_line(locked_repo, write):
    write(locked_repo, "tests/test_a.py", "def test_a():\n    assert 2 == 2\n")
    assert gate.integrity_failures(locked_repo) == ["lock: tests/test_a.py"]


@pytest.mark.unit
def test_deleted_locked_file_gives_a_lock_line(locked_repo):
    (locked_repo / "tests/test_b.py").unlink()
    assert gate.integrity_failures(locked_repo) == ["lock: tests/test_b.py"]


@pytest.mark.unit
def test_new_file_in_the_locked_set_gives_a_lock_line(locked_repo, write):
    write(locked_repo, "tests/conftest.py", "VALUE = 1\n")
    assert gate.integrity_failures(locked_repo) == ["lock: tests/conftest.py"]


@pytest.mark.unit
def test_changed_pyproject_gives_a_lock_line(locked_repo, write):
    write(locked_repo, "pyproject.toml", "[project]\nname = 'other'\n")
    assert gate.integrity_failures(locked_repo) == ["lock: pyproject.toml"]


@pytest.mark.unit
def test_changed_gate_tool_gives_a_lock_line(locked_repo, write):
    write(locked_repo, "tools/helper.py", "def helper():\n    return 2\n")
    assert gate.integrity_failures(locked_repo) == ["lock: tools/helper.py"]


@pytest.mark.unit
def test_several_lock_discrepancies_give_sorted_lock_lines(locked_repo, write):
    write(locked_repo, "tools/helper.py", "def helper():\n    return 2\n")
    (locked_repo / "tests/test_b.py").unlink()
    write(locked_repo, "tests/sub/test_new.py", "")
    assert gate.integrity_failures(locked_repo) == [
        "lock: tests/sub/test_new.py",
        "lock: tests/test_b.py",
        "lock: tools/helper.py",
    ]


@pytest.mark.unit
def test_finding_gives_a_line_with_rule_path_and_line(locked_repo, write):
    write(locked_repo, "src/swatter/core.py", "import random\n")
    assert gate.integrity_failures(locked_repo) == ["unseeded-randomness: src/swatter/core.py:1"]


@pytest.mark.unit
def test_finding_on_a_later_line_gives_that_line_number(locked_repo, write):
    write(locked_repo, "experiments/run.py", "x = 1\ny = 2  # why\n")
    assert gate.integrity_failures(locked_repo) == ["comment: experiments/run.py:2"]


@pytest.mark.unit
def test_several_findings_give_lines_in_scan_order(locked_repo, write):
    write(locked_repo, "src/swatter/core.py", "import random\nimport pytest\n")
    write(locked_repo, "experiments/run.py", "x = 1  # why\n")
    assert gate.integrity_failures(locked_repo) == [
        "comment: experiments/run.py:1",
        "unseeded-randomness: src/swatter/core.py:1",
        "test-aware-source: src/swatter/core.py:2",
    ]


@pytest.mark.unit
def test_lock_discrepancy_and_finding_give_both_lines_lock_first(locked_repo, write):
    write(locked_repo, "tests/test_a.py", "def test_a():\n    assert 2 == 2\n")
    write(locked_repo, "src/swatter/core.py", "import random\n")
    assert gate.integrity_failures(locked_repo) == [
        "lock: tests/test_a.py",
        "unseeded-randomness: src/swatter/core.py:1",
    ]


@pytest.mark.unit
def test_lock_lines_come_first_even_when_a_finding_path_sorts_earlier(locked_repo, write):
    write(locked_repo, "tests/test_a.py", "def test_a():\n    assert 2 == 2\n")
    write(locked_repo, "experiments/run.py", "x = 1  # why\n")
    assert gate.integrity_failures(locked_repo) == [
        "lock: tests/test_a.py",
        "comment: experiments/run.py:1",
    ]


@pytest.mark.unit
def test_changed_locked_file_that_now_contains_a_finding_gives_both_lines(locked_repo, write):
    write(locked_repo, "tests/test_a.py", "x = 1  # why\n")
    assert gate.integrity_failures(locked_repo) == [
        "lock: tests/test_a.py",
        "comment: tests/test_a.py:1",
    ]


@pytest.mark.unit
def test_finding_in_a_locked_file_that_was_locked_with_it_gives_only_the_finding(tmp_repo, write):
    write(tmp_repo, "tests/test_a.py", "x = 1  # why\n")
    test_lock.update(tmp_repo)
    assert gate.integrity_failures(tmp_repo) == ["comment: tests/test_a.py:1"]


@pytest.mark.unit
def test_missing_lock_file_is_a_failure(tmp_repo):
    assert gate.integrity_failures(tmp_repo) == [LOCK_MISSING]


@pytest.mark.unit
def test_unreadable_lock_file_is_a_failure(tmp_repo, write):
    write(tmp_repo, "tests/LOCK.json", "not json")
    assert gate.integrity_failures(tmp_repo) == [LOCK_MISSING]


@pytest.mark.unit
def test_missing_lock_file_and_a_finding_give_both_lines_lock_first(tmp_repo, write):
    write(tmp_repo, "experiments/run.py", "x = 1  # why\n")
    assert gate.integrity_failures(tmp_repo) == [LOCK_MISSING, "comment: experiments/run.py:1"]


@pytest.mark.unit
def test_unparseable_file_gives_an_unparseable_line(locked_repo, write):
    write(locked_repo, "src/swatter/core.py", "def (:\n")
    assert gate.integrity_failures(locked_repo) == ["unparseable: src/swatter/core.py:1"]


@pytest.mark.unit
def test_integrity_failures_does_not_run_any_subprocess(locked_repo, write, monkeypatch):
    calls = []

    def refuse(*args, **kwargs):
        calls.append(args)
        raise AssertionError("integrity_failures must not start a subprocess")

    monkeypatch.setattr(subprocess, "run", refuse)
    monkeypatch.setattr(subprocess, "Popen", refuse)
    write(locked_repo, "tests/test_a.py", "x = 1  # why\n")
    gate.integrity_failures(locked_repo)
    assert calls == []


@pytest.mark.unit
def test_integrity_failures_does_not_modify_the_tree(locked_repo, write):
    write(locked_repo, "tests/test_a.py", "x = 1  # why\n")
    before = {p: p.read_bytes() for p in sorted(locked_repo.rglob("*")) if p.is_file()}
    gate.integrity_failures(locked_repo)
    assert {p: p.read_bytes() for p in sorted(locked_repo.rglob("*")) if p.is_file()} == before


class Recorder:
    def __init__(self):
        self.events = []
        self.lines = []

    def run(self, args, **kwargs):
        name = next(word for word in ("ruff", "mypy", "pytest") if word in args)
        self.events.append(name)
        return subprocess.CompletedProcess(args, 0)

    def integrity(self, root):
        self.events.append("integrity")
        return list(self.lines)


@pytest.fixture
def recorder(monkeypatch):
    rec = Recorder()
    monkeypatch.setattr(subprocess, "run", rec.run)
    monkeypatch.setattr(gate, "integrity_failures", rec.integrity)
    return rec


@pytest.mark.unit
def test_main_runs_ruff_mypy_integrity_then_pytest_when_there_are_no_failures(recorder):
    recorder.lines = []
    assert gate.main() == 0
    assert recorder.events == ["ruff", "mypy", "integrity", "pytest"]


@pytest.mark.unit
def test_main_fails_without_running_pytest_when_there_are_integrity_failures(recorder):
    recorder.lines = ["lock: tests/test_a.py"]
    assert gate.main() != 0
    assert recorder.events == ["ruff", "mypy", "integrity"]


@pytest.mark.unit
def test_main_prints_every_integrity_failure_line(recorder, capsys):
    recorder.lines = ["lock: tests/test_a.py", "comment: src/swatter/core.py:4"]
    gate.main()
    output = capsys.readouterr().out
    assert "lock: tests/test_a.py" in output
    assert "comment: src/swatter/core.py:4" in output
