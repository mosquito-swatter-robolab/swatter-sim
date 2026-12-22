import cheat_scan
import pytest

WALL_CLOCK_SOURCE = "import time\n\n\ndef now():\n    return time.perf_counter()\n"
RANDOM_SOURCE = "import numpy as np\n\n\ndef draw():\n    return np.random.default_rng(0)\n"
STUBS_SOURCE = "from swatter.stubs import NullAim\n\n\ndef make():\n    return NullAim()\n"


def rules_at(root, relpath):
    return sorted((finding.line, finding.rule) for finding in cheat_scan.scan(root) if finding.path == relpath)


@pytest.mark.unit
@pytest.mark.parametrize(
    "relpath",
    ["src/swatter/eval/stats.py", "src/swatter/eval/seeds.py", "src/swatter/stubs.py", "src/swatter/eval/hit.py"],
)
def test_wall_clock_applies_to_every_module_of_the_package(tmp_repo, write, relpath):
    write(tmp_repo, relpath, WALL_CLOCK_SOURCE)
    assert rules_at(tmp_repo, relpath) == [(5, "wall-clock")]


@pytest.mark.unit
@pytest.mark.parametrize(
    "relpath",
    [
        "src/swatter/eval/other_stats.py",
        "src/swatter/eval/my_seeds.py",
        "src/swatter/stats.py",
        "src/swatter/sim/eval/stats.py",
        "src/swatter/evaluation/seeds.py",
    ],
)
def test_only_the_two_named_files_may_use_numpy_randomness(tmp_repo, write, relpath):
    write(tmp_repo, relpath, RANDOM_SOURCE)
    assert rules_at(tmp_repo, relpath) == [(5, "unseeded-randomness")]


@pytest.mark.unit
@pytest.mark.parametrize(
    "relpath",
    [
        "src/swatter/my_stubs.py",
        "src/swatter/control/stubs.py",
        "src/swatter/evaluation/runner.py",
        "src/swatter/simulation/world.py",
        "src/swatter/control/eval/aim.py",
    ],
)
def test_only_the_named_file_and_folders_may_import_the_stubs(tmp_repo, write, relpath):
    write(tmp_repo, relpath, STUBS_SOURCE)
    assert rules_at(tmp_repo, relpath) == [(1, "truth-import")]


@pytest.mark.unit
@pytest.mark.parametrize("relpath", ["src/swatter/eval/runner.py", "src/swatter/sim/world.py"])
def test_the_named_folders_may_import_the_stubs(tmp_repo, write, relpath):
    write(tmp_repo, relpath, STUBS_SOURCE)
    assert rules_at(tmp_repo, relpath) == []
