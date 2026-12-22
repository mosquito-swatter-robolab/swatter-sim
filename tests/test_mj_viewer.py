import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import mj_viewer
import mujoco
import numpy as np
import pytest

TOOL = Path(mj_viewer.__file__)

SCENE_XML = """<mujoco>
  <option timestep="0.01"/>
  <worldbody>
    <geom name="floor" type="plane" size="1 1 0.1"/>
    <body name="ball" pos="0 0 0.05">
      <freejoint/>
      <geom type="sphere" size="0.05"/>
    </body>
    <body name="arm" pos="0.5 0 0.5">
      <joint name="hinge" type="hinge" axis="0 1 0"/>
      <geom type="capsule" fromto="0 0 0 0.2 0 0" size="0.02"/>
    </body>
  </worldbody>
  <actuator>
    <motor joint="hinge"/>
  </actuator>
</mujoco>"""

NQ = 8
TIMES = [0.5, 0.0, 0.25, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0]

MAIN_FOLDER = Path(__file__).resolve().parents[1]
DOCS_FOLDER = Path(os.environ.get("SWATTER_DOCS_DIR", MAIN_FOLDER.parent / "docs"))
FLY_RUN = MAIN_FOLDER / "reports/landing-flip-32/exp13_holdctrl"
FLY_MODEL = FLY_RUN / "model/landed_fly_apple.mjb"
FLY_RECORD = FLY_RUN / "pose104/brain104_env000/labrum_zero/qpos_100hz.csv"
BEDROOM_CANDIDATES = [
    MAIN_FOLDER / "scenes/bedroom-v0.xml",
    DOCS_FOLDER / "scenes/bedroom-v0.xml",
]
BEDROOM = [path for path in BEDROOM_CANDIDATES if path.is_file()][:1]
FLY = [(FLY_MODEL, FLY_RECORD)] if FLY_MODEL.is_file() and FLY_RECORD.is_file() else []


def _qpos(time_value: float) -> list[float]:
    height = 0.045 + 0.1 * time_value
    return [0.0, 0.0, height, 1.0, 0.0, 0.0, 0.0, time_value]


@pytest.fixture
def scene(tmp_path: Path) -> Path:
    path = tmp_path / "scene.xml"
    path.write_text(SCENE_XML, encoding="utf-8")
    return path


@pytest.fixture
def wide_record(tmp_path: Path) -> Path:
    path = tmp_path / "wide.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["time", *[f"qpos_{index}" for index in range(NQ)]])
        for value in TIMES:
            writer.writerow([value, *_qpos(value)])
    return path


@pytest.fixture
def json_record(tmp_path: Path) -> Path:
    path = tmp_path / "json.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["sim_time_s", "elapsed_s", "full_qpos_json"])
        for value in TIMES:
            writer.writerow([10.0 + value, value, json.dumps(_qpos(value))])
    return path


def _player(scene: Path, record: Path) -> mj_viewer.RecordPlayer:
    model = mj_viewer.load_model(scene)
    return mj_viewer.RecordPlayer(model, mujoco.MjData(model), mj_viewer.read_record(record, model.nq))


def test_wide_record_is_sorted_by_time(scene: Path, wide_record: Path) -> None:
    record = mj_viewer.read_record(wide_record, NQ)
    assert record.rows == len(TIMES)
    assert list(record.times) == sorted(TIMES)
    assert record.qpos[:, 7].tolist() == sorted(TIMES)
    assert record.time_column == "time"


def test_json_record_uses_sim_time(json_record: Path) -> None:
    record = mj_viewer.read_record(json_record, NQ)
    assert record.time_column == "sim_time_s"
    assert record.offset == pytest.approx(10.0)
    assert record.span == pytest.approx(3.0)
    assert record.qpos_layout == "json column full_qpos_json"


def test_record_width_must_match_nq(wide_record: Path) -> None:
    with pytest.raises(mj_viewer.RecordError, match="nq=9"):
        mj_viewer.read_record(wide_record, NQ + 1)


def test_playback_keys(scene: Path, wide_record: Path) -> None:
    player = _player(scene, wide_record)
    player.advance(0.6)
    assert player.frame == 2
    assert player.handle_key(mj_viewer.KEY_RIGHT)
    assert player.frame == 2
    assert player.handle_key(mj_viewer.KEY_SPACE)
    assert player.transport.paused
    player.advance(5.0)
    assert player.frame == 2
    player.handle_key(mj_viewer.KEY_RIGHT)
    assert player.frame == 3 and player.clock == pytest.approx(0.75)
    player.handle_key(mj_viewer.KEY_LEFT)
    player.handle_key(mj_viewer.KEY_LEFT)
    assert player.frame == 1
    player.handle_key(mj_viewer.KEY_PAGE_DOWN)
    assert player.clock == pytest.approx(1.25) and player.frame == 4
    player.handle_key(mj_viewer.KEY_PAGE_UP)
    player.handle_key(mj_viewer.KEY_PAGE_UP)
    assert player.clock == 0.0
    player.handle_key(mj_viewer.KEY_PAGE_DOWN)
    player.handle_key(mj_viewer.KEY_HOME)
    assert player.clock == 0.0 and player.frame == 0
    assert not player.handle_key(ord("Q"))


def test_speed_ladder(scene: Path, wide_record: Path) -> None:
    player = _player(scene, wide_record)
    seen = [player.transport.speed]
    for _ in range(6):
        player.handle_key(mj_viewer.KEY_EQUAL)
        seen.append(player.transport.speed)
    for _ in range(6):
        player.handle_key(mj_viewer.KEY_MINUS)
        seen.append(player.transport.speed)
    assert seen == [1.0, 2.0, 4.0, 4.0, 4.0, 4.0, 4.0, 2.0, 1.0, 0.5, 0.25, 0.25, 0.25]
    player.handle_key(mj_viewer.KEY_EQUAL)
    player.advance(1.0)
    assert player.clock == pytest.approx(0.5)


def test_playback_stops_at_the_end(scene: Path, wide_record: Path) -> None:
    player = _player(scene, wide_record)
    player.advance(100.0)
    assert player.frame == len(TIMES) - 1 and player.clock == pytest.approx(3.0)


def test_apply_writes_qpos_and_record_time(scene: Path, json_record: Path) -> None:
    player = _player(scene, json_record)
    player.seek(1.6)
    player.apply()
    assert player.data.time == pytest.approx(11.5)
    assert np.allclose(player.data.qpos, _qpos(1.5))
    left, right = player.label()
    assert "frame" in left and "6 / 9" in right


def test_contact_flags_toggle() -> None:
    options = mujoco.MjvOption()
    point = mujoco.mjtVisFlag.mjVIS_CONTACTPOINT
    force = mujoco.mjtVisFlag.mjVIS_CONTACTFORCE
    before = (options.flags[point], options.flags[force])
    assert mj_viewer.toggle_contact_flag(options, mj_viewer.KEY_F9) == f"contact points {'off' if before[0] else 'on'}"
    assert mj_viewer.toggle_contact_flag(options, mj_viewer.KEY_F10) == f"contact forces {'off' if before[1] else 'on'}"
    assert (options.flags[point], options.flags[force]) == (1 - before[0], 1 - before[1])
    assert mj_viewer.toggle_contact_flag(options, mj_viewer.KEY_SPACE) is None


def test_headless_record_summary(scene: Path, wide_record: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code = mj_viewer.main([str(scene), "--headless", "--record", str(wide_record), "--start", "0.0", "--frames", "3"])
    lines = capsys.readouterr().out.splitlines()
    assert code == 0
    assert "nq=8" in lines and "nu=1" in lines
    assert "frames_played=3" in lines
    assert "time_reached_s=0.500000" in lines
    assert "max_contacts=1" in lines


def test_headless_without_record_steps_physics(scene: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert mj_viewer.main([str(scene), "--headless", "--frames", "10"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert "frames_played=10" in lines and "time_reached_s=0.100000" in lines


def test_bad_record_exits_nonzero(scene: Path, wide_record: Path, tmp_path: Path) -> None:
    other = tmp_path / "other.xml"
    other.write_text("<mujoco><worldbody><body><joint/><geom size='0.1'/></body></worldbody></mujoco>")
    assert mj_viewer.main([str(other), "--headless", "--record", str(wide_record)]) == 4


def test_missing_scene_prints_usage_and_fails() -> None:
    result = subprocess.run([sys.executable, str(TOOL)], capture_output=True, text=True, check=False, timeout=120)
    assert result.returncode != 0
    assert "usage: mj_viewer" in result.stderr


def test_cli_headless_process(scene: Path, json_record: Path) -> None:
    result = subprocess.run(
        [sys.executable, str(TOOL), str(scene), "--headless", "--record", str(json_record)],
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    assert "frames_played=9" in result.stdout and "time_reached_s=3.000000" in result.stdout


@pytest.mark.parametrize("bedroom", BEDROOM)
def test_real_bedroom_scene(bedroom: Path, capsys: pytest.CaptureFixture[str]) -> None:
    try:
        expected = mujoco.MjModel.from_xml_path(str(bedroom))
    except ValueError:
        assert mj_viewer.main([str(bedroom), "--headless"]) == 3
        assert "failed to load" in capsys.readouterr().err
        return
    assert mj_viewer.main([str(bedroom), "--headless", "--frames", "5"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert f"nq={expected.nq}" in lines and f"nu={expected.nu}" in lines and "frames_played=5" in lines


@pytest.mark.parametrize(("model_path", "record_path"), FLY)
def test_real_fly_record(model_path: Path, record_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    try:
        model = mj_viewer.load_model(model_path)
    except ValueError:
        assert mj_viewer.main([str(model_path), "--headless"]) == 3
        return
    record = mj_viewer.read_record(record_path, model.nq)
    assert record.time_column == "sim_time_s"
    assert record.rows > 1 and record.span > 0.0
    assert mj_viewer.main([str(model_path), "--headless", "--record", str(record_path), "--frames", "50"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert f"nq={model.nq}" in lines and "frames_played=50" in lines


def test_camera_selection(tmp_path: Path) -> None:
    path = tmp_path / "camera.xml"
    path.write_text("<mujoco><worldbody><camera name='top' pos='0 0 1'/><geom size='0.1'/></worldbody></mujoco>")
    model = mj_viewer.load_model(path)
    assert mj_viewer.camera_id(model, None) == -1
    assert mj_viewer.camera_id(model, "top") == 0
    assert mj_viewer.camera_id(model, "0") == 0
    with pytest.raises(ValueError, match="cameras: top"):
        mj_viewer.camera_id(model, "side")
    with pytest.raises(ValueError, match="outside"):
        mj_viewer.camera_id(model, "3")
    assert mj_viewer.main([str(path), "--headless", "--camera", "side"]) == 2
