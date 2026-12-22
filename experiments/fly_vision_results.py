"""Build the frozen six-trial fly-vision evidence report after all runs finish.

This command never starts a trial or render. It writes the Markdown report only
when all trial, audit, media, calibration, and baseline evidence is present.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FLIGHT = ROOT / "reports" / "fly-vision" / "flight"
BASELINE = ROOT / "reports" / "radial-fixed-multiseed"
RETINA = ROOT / "reports" / "fly-vision" / "retina-validation-v2"
PREFLIGHT = ROOT / "reports" / "fly-vision" / "retina-spatial-preflight-v2.json"
COLUMN_MAP = ROOT / "reports" / "fly-vision" / "retina-column-map-v2.json"
EYE_MANIFEST = ROOT / "reports" / "fly-vision" / "eye-check-daylit" / "eye-check.json"
OUTPUT = ROOT / "docs" / "experiment-records" / "fly-vision-results.md"
CONDITIONS = ("left", "right", "blank")
MODES = ("uniform", "vision")
EXPECTED_AUDIT_ID = "fly-vision-flight-independent-evidence"
EXPECTED_TRIAL_FILES = ("json", "log", "render_log", "mp4", "npz", "audit")


class EvidenceError(RuntimeError):
    pass


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _relative(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def _link(path: Path, label: str) -> str:
    return f"[{label}](../../{_relative(path)})"


def _fail(errors: list[str], message: str) -> None:
    errors.append(message)


def _read_json(path: Path, errors: list[str]) -> dict[str, Any] | None:
    if not path.is_file():
        _fail(errors, f"missing { _relative(path) }")
        return None
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        _fail(errors, f"invalid JSON {_relative(path)}: {type(exc).__name__}: {exc}")
        return None
    if not isinstance(value, dict):
        _fail(errors, f"JSON root is not an object: {_relative(path)}")
        return None
    return value


def _compare_optional_time(a: Any, b: Any, tolerance: float = 1e-9) -> bool:
    if a is None or b is None:
        return a is None and b is None
    try:
        return abs(float(a) - float(b)) <= tolerance
    except (TypeError, ValueError):
        return False


def _probe_video(path: Path) -> dict[str, Any]:
    executable = shutil.which("ffprobe")
    if not executable:
        raise EvidenceError("ffprobe is required to verify decoded MP4 frames")
    proc = subprocess.run(
        [executable, "-v", "error", "-count_frames", "-select_streams", "v:0",
         "-show_entries", "stream=codec_name,width,height,nb_read_frames", "-of", "json", str(path)],
        capture_output=True, text=True, timeout=120, check=False)
    if proc.returncode != 0:
        raise EvidenceError(f"ffprobe failed for {path.name}: {proc.stderr.strip()}")
    try:
        streams = json.loads(proc.stdout).get("streams", [])
    except json.JSONDecodeError as exc:
        raise EvidenceError(f"ffprobe emitted invalid JSON for {path.name}: {exc}") from exc
    if len(streams) != 1:
        raise EvidenceError(f"expected one video stream in {path.name}, found {len(streams)}")
    return streams[0]


def _validate_trial(condition: str, mode: str, errors: list[str]) -> dict[str, Any] | None:
    stem = f"s227-{condition}-{mode}"
    paths = {
        "json": FLIGHT / f"{stem}.json",
        "log": FLIGHT / f"{stem}.log",
        "render_log": FLIGHT / f"{stem}.render.log",
        "mp4": FLIGHT / f"{stem}.mp4",
        "npz": FLIGHT / f"{stem}-eyes.npz",
        "audit": FLIGHT / f"{stem}-audit.json",
    }
    missing = [key for key, path in paths.items() if not path.is_file()]
    for key in missing:
        _fail(errors, f"missing {key}: {_relative(paths[key])}")
    doc = _read_json(paths["json"], errors) if paths["json"].is_file() else None
    audit = _read_json(paths["audit"], errors) if paths["audit"].is_file() else None
    if doc is None:
        return None
    frames = doc.get("frames", [])
    result = doc.get("result", {})
    metadata = doc.get("metadata", {})
    if doc.get("experiment_id") != "fly-vision-radial-flight":
        _fail(errors, f"{stem}: unexpected experiment_id")
    if (doc.get("seed"), doc.get("condition"), doc.get("mode")) != (227, condition, mode):
        _fail(errors, f"{stem}: seed/condition/mode mismatch")
    if doc.get("status") != "duration_reached" or result.get("complete") is not True:
        _fail(errors, f"{stem}: trial did not complete normally ({doc.get('status')})")
    if len(frames) != 501 or result.get("expected_frames") != 501 or result.get("recorded_frames") != 501:
        _fail(errors, f"{stem}: expected 501 JSON frames, got {len(frames)}")
    if frames:
        times = np.asarray([frame.get("t_s", math.nan) for frame in frames], dtype=float)
        if times.shape != (501,) or not np.allclose(times, np.arange(501) * 0.01, atol=1e-9, rtol=0):
            _fail(errors, f"{stem}: decoded JSON timestamps are not 0..5 s in 10 ms steps")
    vision = metadata.get("vision", {})
    if vision.get("mode") != mode or vision.get("mode_semantics") is None:
        _fail(errors, f"{stem}: missing or mismatched mode metadata")
    if Path(str(vision.get("column_map_cache", ""))).name != COLUMN_MAP.name:
        _fail(errors, f"{stem}: metadata does not reference the v2 column map")
    if audit is not None:
        if audit.get("audit_id") != EXPECTED_AUDIT_ID or audit.get("schema_version") != 1:
            _fail(errors, f"{stem}: unsupported audit JSON format")
        if audit.get("passed") is not True or audit.get("issues") != []:
            _fail(errors, f"{stem}: independent audit did not pass cleanly")
        if (audit.get("trial_id"), audit.get("condition"), audit.get("mode")) != (doc.get("trial_id"), condition, mode):
            _fail(errors, f"{stem}: audit does not match trial identity")
        if audit.get("status") != "duration_reached" or audit.get("frame_count") != 501:
            _fail(errors, f"{stem}: audit did not verify all 501 successful frames")
        if audit.get("column_map_sha256") != metadata.get("vision", {}).get("column_map_sha256"):
            _fail(errors, f"{stem}: audit/map digest differs from trial metadata")
        reconstructed_entries = audit.get("reconstructed_entry_time_s_by_side", {})
        recorded_entries = result.get("entry_time_s_by_side", {})
        for side in ("left", "right"):
            if not _compare_optional_time(reconstructed_entries.get(side), recorded_entries.get(side)):
                _fail(errors, f"{stem}: audited {side} entry time differs from trial record")
            audited_min = audit.get("reconstructed_surface_minima_m", {}).get(side)
            record_min = result.get("minimum_gap_m", {}).get(side)
            if audited_min is None or record_min is None or abs(float(audited_min) - float(record_min)) > 1e-9:
                _fail(errors, f"{stem}: audited {side} minimum gap differs from trial record")
    if paths["log"].is_file():
        log_text = paths["log"].read_text(encoding="utf-8", errors="replace")
        if f"finished status=duration_reached frames=501/501" not in log_text:
            _fail(errors, f"{stem}: run log lacks successful 501-frame completion")
    if paths["render_log"].is_file():
        render_text = paths["render_log"].read_text(encoding="utf-8", errors="replace")
        if not re.search(r"GL_VENDOR=NVIDIA(?: Corporation)?\b", render_text, re.IGNORECASE):
            _fail(errors, f"{stem}: render log does not verify NVIDIA GL_VENDOR")
        if not re.search(r"GL_RENDERER=NVIDIA\b", render_text, re.IGNORECASE):
            _fail(errors, f"{stem}: render log does not verify NVIDIA GL_RENDERER")
        if "encoder probe: h264_nvenc" not in render_text or "passed on this machine" not in render_text:
            _fail(errors, f"{stem}: render log lacks a successful NVIDIA NVENC probe")
        if not re.search(r"rendered .*\(501 frames, 25 fps, encoder=h264_nvenc\)", render_text):
            _fail(errors, f"{stem}: render log does not confirm 501-frame h264_nvenc output")
    if paths["mp4"].is_file():
        try:
            stream = _probe_video(paths["mp4"])
            if stream.get("codec_name") != "h264" or int(stream.get("nb_read_frames", -1)) != 501:
                _fail(errors, f"{stem}: decoded MP4 is not 501-frame H.264")
            if int(stream.get("width", 0)) != 1440 or int(stream.get("height", 0)) != 900:
                _fail(errors, f"{stem}: MP4 dimensions differ from 1440x900 renderer")
        except Exception as exc:
            _fail(errors, f"{stem}: MP4 decode verification failed: {exc}")
    if paths["npz"].is_file():
        try:
            with np.load(paths["npz"]) as archive:
                expected_keys = {"left", "right", "capture_pose_xyz_m", "capture_pose_yaw_rad", "t_s"}
                if not expected_keys.issubset(archive.files):
                    _fail(errors, f"{stem}: NPZ lacks required eye/frame data arrays")
                else:
                    for side in ("left", "right"):
                        image = archive[side]
                        if image.shape != (501, 120, 160, 3) or image.dtype != np.uint8:
                            _fail(errors, f"{stem}: {side} NPZ eye frames are not 501 lossless 160x120 RGB uint8")
                    if archive["capture_pose_xyz_m"].shape != (501, 3) or archive["capture_pose_yaw_rad"].shape != (501,):
                        _fail(errors, f"{stem}: NPZ pose arrays do not cover 501 frames")
                    if not np.allclose(archive["t_s"], np.arange(501) * 0.01, atol=1e-9, rtol=0):
                        _fail(errors, f"{stem}: NPZ timestamps do not cover 0..5 s")
        except Exception as exc:
            _fail(errors, f"{stem}: cannot decode eye NPZ: {exc}")
    links = {key: _link(path, {"json": "trial JSON", "log": "run log", "render_log": "render log",
                                "mp4": "MP4", "npz": "eye NPZ", "audit": "audit"}[key])
             for key, path in paths.items() if path.is_file()}
    hashes = {key: _sha256(path) for key, path in paths.items() if path.is_file()}
    return {"condition": condition, "mode": mode, "stem": stem, "doc": doc,
            "audit": audit, "paths": paths, "links": links, "hashes": hashes}


def _validate_baseline(condition: str, errors: list[str]) -> dict[str, Any] | None:
    stem = f"s227-{condition}"
    json_path = BASELINE / f"{stem}.json"
    log_path = BASELINE / f"{stem}.log"
    render_log_path = BASELINE / f"{stem}.render.log"
    mp4_path = BASELINE / f"{stem}.mp4"
    doc = _read_json(json_path, errors)
    if doc is None:
        return None
    if doc.get("seed") != 227 or doc.get("condition") != condition:
        _fail(errors, f"no-eye baseline {stem}: identity mismatch")
    if doc.get("status") != "duration_reached" or doc.get("result", {}).get("complete") is not True or len(doc.get("frames", [])) != 501:
        _fail(errors, f"no-eye baseline {stem}: incomplete 501-frame run")
    if log_path.is_file():
        text = log_path.read_text(encoding="utf-8", errors="replace")
        if "finished status=duration_reached frames=501/501" not in text:
            _fail(errors, f"no-eye baseline {stem}: run log does not confirm completion")
    else:
        _fail(errors, f"missing no-eye baseline log: {_relative(log_path)}")
    for required in (render_log_path, mp4_path):
        if not required.is_file():
            _fail(errors, f"missing no-eye baseline artifact: {_relative(required)}")
    links = {"json": _link(json_path, "trial JSON"), "log": _link(log_path, "run log"),
             "render_log": _link(render_log_path, "render log"), "mp4": _link(mp4_path, "MP4")}
    return {"condition": condition, "doc": doc, "links": links}


def _validate_calibrations(errors: list[str]) -> dict[tuple[str, str], dict[str, Any]]:
    result: dict[tuple[str, str], dict[str, Any]] = {}
    map_doc = _read_json(COLUMN_MAP, errors)
    preflight = _read_json(PREFLIGHT, errors)
    eye_manifest = _read_json(EYE_MANIFEST, errors)
    if map_doc is not None:
        if map_doc.get("format_version") != 2:
            _fail(errors, "column map is not format v2")
        counts = map_doc.get("counts", {})
        if counts.get("total") != 7938 or counts.get("mapped") != 6220:
            _fail(errors, "v2 map counts do not match 6,220 mapped / 7,938 total")
        map_sha = _sha256(COLUMN_MAP)
    else:
        map_sha = None
    if preflight is not None:
        if preflight.get("format_version") != 2 or preflight.get("column_map_sha256") != map_sha:
            _fail(errors, "spatial preflight does not bind to current v2 column map")
        expected = {"left": {"left": 61, "right": 0}, "right": {"left": 0, "right": 54},
                    "both": {"left": 61, "right": 54}}
        scenes = preflight.get("scenes", {})
        for scene, sides in expected.items():
            for side, count in sides.items():
                actual = scenes.get(scene, {}).get("sides", {}).get(side, {}).get("mapped_cells_with_changed_local_input")
                if actual != count:
                    _fail(errors, f"v2 spatial preflight {scene}/{side} mapped-cell count mismatch")
    if eye_manifest is not None:
        expected_eye_checks = ("left_eye_sees_left_target", "right_eye_sees_right_target",
                               "both_eyes_see_fruit", "anatomical_pair_order")
        if not all(eye_manifest.get("checks", {}).get(name) is True for name in expected_eye_checks):
            _fail(errors, "daylit eye-check manifest contains a failed check")
        for side in ("left", "right"):
            eye = eye_manifest.get("eyes", {}).get(side, {})
            if eye.get("visible_target_pixels") != 76 or eye.get("shape") != [120, 160, 3]:
                _fail(errors, f"daylit {side} eye calibration is not the expected 76-pixel 160x120 image")
    for condition in ("none", "left", "right", "both"):
        for mode in MODES:
            path = RETINA / f"{condition}-{mode}.json"
            doc = _read_json(path, errors)
            if doc is None:
                continue
            key = (condition, mode)
            if doc.get("seed") != 7 or doc.get("condition") != condition or doc.get("mode") != mode:
                _fail(errors, f"retina calibration {condition}-{mode}: identity mismatch")
            if abs(float(doc.get("duration_s", -1)) - 0.2) > 1e-12 or abs(float(doc.get("step_s", -1)) - 0.01) > 1e-12:
                _fail(errors, f"retina calibration {condition}-{mode}: expected twenty 10 ms steps")
            if doc.get("mapping_provenance", {}).get("cache_sha256") != map_sha:
                _fail(errors, f"retina calibration {condition}-{mode}: v2 column map hash mismatch")
            if doc.get("daylit_eye_manifest_sha256") != _sha256(EYE_MANIFEST):
                _fail(errors, f"retina calibration {condition}-{mode}: daylit eye manifest hash mismatch")
            image_dir = ROOT / "reports" / "fly-vision" / "eye-check-daylit"
            for image_name, expected_hash in doc.get("daylit_image_set_sha256", {}).items():
                image_path = image_dir / image_name
                if not image_path.is_file() or _sha256(image_path) != expected_hash:
                    _fail(errors, f"retina calibration {condition}-{mode}: daylit image hash mismatch for {image_name}")
            for image_name, expected_hash in doc.get("image_sha256", {}).items():
                image_path = image_dir / image_name
                if not image_path.is_file() or _sha256(image_path) != expected_hash:
                    _fail(errors, f"retina calibration {condition}-{mode}: condition image hash mismatch for {image_name}")
            traces = doc.get("traces", [])
            if len(traces) != 20:
                _fail(errors, f"retina calibration {condition}-{mode}: expected 20 measured records, got {len(traces)}")
            population_counts = {}
            for population in ("R1-6", "L1", "L2"):
                for side in ("left", "right"):
                    name = f"{population}_{side}"
                    values = []
                    for frame in traces:
                        value = frame.get("mean_spikes_per_cell", {}).get(name)
                        if not isinstance(value, (int, float)) or not math.isfinite(value):
                            _fail(errors, f"retina calibration {condition}-{mode}: missing measured count {name}")
                            break
                        values.append(float(value))
                    if len(values) == 20:
                        # Per-bin values are measured mean spikes/cell/10 ms; sum gives the 0.2 s count.
                        population_counts[name] = sum(values)
            result[key] = {"doc": doc, "path": path, "counts_per_cell_0_2s": population_counts}
    return result


def _format_time(value: Any) -> str:
    return "—" if value is None else f"{float(value):.3f} s"


def _format_gap(value: Any) -> str:
    return "—" if value is None else f"{float(value):.3f} m"


def _matched_trajectory_summary(vision: dict[str, Any], uniform: dict[str, Any]) -> dict[str, Any]:
    """Compare same-condition/same-time pose and command series across modes."""
    vf, uf = vision.get("frames", []), uniform.get("frames", [])
    if len(vf) != 501 or len(uf) != 501:
        raise EvidenceError("matched trajectory comparison requires exactly 501 frames per mode")
    vt = np.asarray([frame["t_s"] for frame in vf], dtype=float)
    ut = np.asarray([frame["t_s"] for frame in uf], dtype=float)
    if not np.allclose(vt, ut, atol=1e-10, rtol=0):
        raise EvidenceError("vision/uniform frame timestamps are not paired")
    vcmd = np.asarray([frame["cmd_yaw_rate_rad_s"] for frame in vf], dtype=float)
    ucmd = np.asarray([frame["cmd_yaw_rate_rad_s"] for frame in uf], dtype=float)
    command_delta = np.abs(vcmd - ucmd)
    yaw_delta_rad = np.arctan2(np.sin(np.asarray([a["yaw_rad"] - b["yaw_rad"] for a, b in zip(vf, uf)])),
                               np.cos(np.asarray([a["yaw_rad"] - b["yaw_rad"] for a, b in zip(vf, uf)])))
    yaw_delta_deg = np.abs(np.degrees(yaw_delta_rad))
    vxyz = np.asarray([frame["xyz_m"] for frame in vf], dtype=float)
    uxyz = np.asarray([frame["xyz_m"] for frame in uf], dtype=float)
    xyz_delta_mm = np.linalg.norm(vxyz - uxyz, axis=1) * 1000.0
    command_ix = np.flatnonzero(command_delta > 1e-8)
    yaw_ix = np.flatnonzero(yaw_delta_deg > 1.0)
    command_time = None if command_ix.size == 0 else float(vt[int(command_ix[0])])
    yaw_time = None if yaw_ix.size == 0 else float(vt[int(yaw_ix[0])])
    vision_entry = vision.get("result", {}).get("entry_time_s")
    uniform_entry = uniform.get("result", {}).get("entry_time_s")
    if vision_entry is None or uniform_entry is None:
        before_both = "판정 불가: 둘 중 한 시행에서 2 cm 진입 없음"
    elif command_time is None:
        before_both = "아니오: 명령 차이 없음"
    else:
        before_both = "예" if command_time < min(float(vision_entry), float(uniform_entry)) else "아니오"
    return {"first_command_difference_s": command_time,
            "first_wrapped_yaw_difference_over_1deg_s": yaw_time,
            "maximum_xyz_difference_mm": float(np.max(xyz_delta_mm)),
            "command_difference_before_both_entries": before_both}


def _report_text(trials: dict[tuple[str, str], dict[str, Any]],
                 baselines: dict[str, dict[str, Any]],
                 calibrations: dict[tuple[str, str], dict[str, Any]],
                 preflight: dict[str, Any], map_doc: dict[str, Any],
                 eye_manifest: dict[str, Any]) -> str:
    r1_cells_by_eye = {
        side: sum(int(map_doc["counts"]["by_side"][side].get(state, 0))
                  for state in ("mapped", "tie", "unmapped"))
        for side in ("left", "right")
    }
    lines = ["# 초파리 시각·후각 폐루프 결과", "",
             f"생성일: {dt.date.today().isoformat()}. 시드 227 한 번씩의 행동 기록이며, 각 결과는 관측된 모형 출력만 기술한다.", "",
             "## 행동 결과", "",
             "각 조건에서 시각 입력 없음, 양안 grand-mean 균일 입력, v2 공간 시각 입력을 나란히 둔다. 첫 진입은 2 cm scoring surface 기준이며, 최소 간격은 각 바나나 표면까지의 signed distance다.", ""]
    for condition in CONDITIONS:
        lines.extend([f"### {condition}", "",
                      "| 입력 조건 | 첫 진입 면 / 판정 | 첫 진입 시각 | 좌측 최소 간격 | 우측 최소 간격 | 기록 |",
                      "|---|---|---:|---:|---:|---|"])
        baseline_doc = baselines[condition]["doc"]
        baseline_result = baseline_doc.get("result", {})
        base_gaps = baseline_result.get("minimum_gap_m", {})
        base_links = ", ".join(baselines[condition]["links"][key] for key in ("json", "mp4", "log", "render_log"))
        lines.append(f"| 시각 없음 | {baseline_result.get('first_entry_side') or '없음'} / {baseline_result.get('outcome', '미기록')} | "
                     f"{_format_time(baseline_result.get('entry_time_s'))} | {_format_gap(base_gaps.get('left'))} | {_format_gap(base_gaps.get('right'))} | "
                     f"{base_links} |")
        for mode, label in (("uniform", "균일 밝기"), ("vision", "공간 시각")):
            trial = trials[(condition, mode)]
            result = trial["doc"].get("result", {})
            gaps = result.get("minimum_gap_m", {})
            file_links = ", ".join(trial["links"][key] for key in EXPECTED_TRIAL_FILES if key in trial["links"])
            lines.append(f"| {label} | {result.get('first_entry_side') or '없음'} / {result.get('outcome', '미기록')} | "
                         f"{_format_time(result.get('entry_time_s'))} | {_format_gap(gaps.get('left'))} | {_format_gap(gaps.get('right'))} | {file_links} |")
        lines.append("")

    lines.extend(["## 같은 조건에서의 trajectory 차이", "",
                  "시각/균일 pair는 같은 seed 227과 condition이며 동일한 501 timestamp를 비교한다. 이 표는 첫 진입 결과가 같아도 조향 또는 위치 궤적이 달라졌는지 보여준다. 명령 차이는 `|Δ yaw command| > 1e-8 rad/s`, heading 차이는 wrapped yaw 차이 `> 1°`의 첫 timestamp다.", "",
                  "| 조건 | 첫 yaw 명령 차이 | 첫 heading 차이 >1° | 최대 위치 분리 | 명령 차이가 두 시행의 첫 2 cm 진입보다 먼저였나? |",
                  "|---|---:|---:|---:|---|"])
    for condition in CONDITIONS:
        metrics = _matched_trajectory_summary(trials[(condition, "vision")]["doc"],
                                              trials[(condition, "uniform")]["doc"])
        lines.append(f"| {condition} | {_format_time(metrics['first_command_difference_s'])} | "
                     f"{_format_time(metrics['first_wrapped_yaw_difference_over_1deg_s'])} | "
                     f"{metrics['maximum_xyz_difference_mm']:.3f} mm | {metrics['command_difference_before_both_entries']} |")
    lines.append("")

    lines.extend(["## 0.2초 망막 검증의 세포당 spike 수", "",
                  "각 값은 20개의 10 ms SpikeMonitor count delta를 합산한 평균 spikes/cell/0.2 s다. `none`은 과일 없는 장면이고 `left`, `right`, `both`는 해당 과일 배치다. `vision`은 v2 Voronoi 국소 밝기 입력, `uniform`은 실제 양안 전체 평균을 모든 세포에 동일하게 적용한 대조다. 실제 관측된 0도 그대로 표시한다.", ""])
    for mode, mode_label in (("vision", "전체 장면의 공간 입력"), ("uniform", "균일 grand-mean 입력")):
        lines.extend([f"### {mode_label}", "",
                      "| 세포 집단 | 과일 없음 | 좌측 과일 | 좌측−없음 | 우측 과일 | 우측−없음 | 양쪽 과일 | 양쪽−없음 |",
                      "|---|---:|---:|---:|---:|---:|---:|---:|"])
        for pop, side in (("R1-6", "left"), ("R1-6", "right"), ("L1", "left"), ("L1", "right"),
                          ("L2", "left"), ("L2", "right")):
            key = f"{pop}_{side}"
            values = {scene: calibrations[(scene, mode)]["counts_per_cell_0_2s"][key]
                      for scene in ("none", "left", "right", "both")}
            lines.append(f"| {pop} {side[0].upper()} | {values['none']:.4f} | {values['left']:.4f} | {values['left']-values['none']:+.4f} | "
                         f"{values['right']:.4f} | {values['right']-values['none']:+.4f} | "
                         f"{values['both']:.4f} | {values['both']-values['none']:+.4f} |")
        r1_totals = {
            scene: {side: calibrations[(scene, mode)]["counts_per_cell_0_2s"][f"R1-6_{side}"] * r1_cells_by_eye[side]
                    for side in ("left", "right")}
            for scene in ("none", "left", "right", "both")
        }
        deltas = {scene: {side: r1_totals[scene][side] - r1_totals["none"][side]
                          for side in ("left", "right")}
                  for scene in ("left", "right", "both")}
        changed = any(abs(value) > 1e-9 for per_eye in deltas.values() for value in per_eye.values())
        change_text = "변했다" if changed else "변하지 않았다(각 눈의 차이는 모두 0)"
        lines.append(f"R1-6 양안 집단 전체의 0.2초 누적 spike 총량은 정적 표적 위치에 따라 {change_text}. "
                     f"mapped/tie/unmapped를 합친 눈별 기록 세포 수는 좌 {r1_cells_by_eye['left']:,}, 우 {r1_cells_by_eye['right']:,}다.")
        lines.append("")
        lines.append("| 정적 장면 − 과일 없음 | 좌측 눈 Δ spikes/0.2 s | 우측 눈 Δ spikes/0.2 s |")
        lines.append("|---|---:|---:|")
        for scene, label in (("left", "좌측 표적"), ("right", "우측 표적"), ("both", "양쪽 표적")):
            lines.append(f"| {label} | {deltas[scene]['left']:+.3f} | {deltas[scene]['right']:+.3f} |")
        lines.append("")

    counts = map_doc["counts"]
    lines.extend(["## 사전 입력 검증과 회로 증거", "",
                  f"v2 시각열 맵은 R1-6 {counts['total']:,}개 중 {counts['mapped']:,}개를 열에 매핑했다. 묶임(tie) {counts.get('ties', 0):,}개와 비매핑 {counts.get('unmapped', 0):,}개는 fallback을 사용한다.",
                  f"공간 사전 검증(`{preflight.get('column_map_sha256')}`)에서 좌측 장면은 좌/우 mapped 수용기 {preflight['scenes']['left']['sides']['left']['mapped_cells_with_changed_local_input']}/{preflight['scenes']['left']['sides']['right']['mapped_cells_with_changed_local_input']}개, 우측 장면은 {preflight['scenes']['right']['sides']['left']['mapped_cells_with_changed_local_input']}/{preflight['scenes']['right']['sides']['right']['mapped_cells_with_changed_local_input']}개, 양쪽 장면은 {preflight['scenes']['both']['sides']['left']['mapped_cells_with_changed_local_input']}/{preflight['scenes']['both']['sides']['right']['mapped_cells_with_changed_local_input']}개가 과일 없는 장면과 달라졌다.",
                  f"고정 자세 카메라 점검에서 각 눈의 바나나 표적은 {eye_manifest['eyes']['left']['visible_target_pixels']} pixels로 관측됐다. 이 표적 픽셀 수는 160×120 전체 RGB 프레임을 Voronoi receptive field로 나누는 망막 입력 해상도와 구분한다.", "",
                  "## 검증 범위", "",
                  "- 눈 영상, spatial/uniform 망막 입력, 10 ms spike count, ORN rates, frozen-DN decoder, pose-aligned entry와 2 cm surface minima는 여섯 flight audit에서 각각 확인했다.",
                  "- `R1-6`, `L1`, `L2` spike 수는 별도의 0.2초 신경망 calibration에서 실제 기록했다. 이는 입력 및 모형 신경 반응 확인이지 주관적 지각 증명은 아니다.",
                  "- 지각 자체는 직접 측정하지 않았다. 눈 영상, 시각 입력 벡터, 신경 spike 기록과 행동 결과를 별도 측정으로 구분한다.",
                  "- 행동은 seed 227의 시뮬레이션에서 측정한 surface-entry 결과다. seed 한 개로 일반화할 수 없고, 로봇 접촉/물리 포획은 없었다.",
                  "- 76 target pixels와 optical-column Voronoi는 카메라/인코더 사전 검증이다. 생물학적으로 보정된 ommatidia 광학이나 색 처리로 해석하지 않는다.", "",
                  "## 재현 기록 및 SHA-256", "",
                  "각 새 조건의 JSON, run log, NVIDIA render log, MP4, 양안 NPZ, audit를 연결하고 원본 파일의 SHA-256을 기록했다.", ""])
    for condition in CONDITIONS:
        for mode in MODES:
            trial = trials[(condition, mode)]
            lines.append(f"### `{trial['stem']}`")
            for key in EXPECTED_TRIAL_FILES:
                if key in trial["paths"] and trial["paths"][key].is_file():
                    lines.append(f"- {trial['links'][key]} — SHA-256 `{trial['hashes'][key]}`")
            lines.append("")
    lines.extend(["## 기존 시각 없음 기준", "",
                  "기존 seed 227 후각 비행 기록은 변경하지 않고 위 비교에 링크했다. 위 새 시각 실험 산출물은 조건별 파일로 보존된다.", ""])
    return "\n".join(lines)


def build_report(check_only: bool = False, force: bool = False, output: Path = OUTPUT) -> tuple[bool, list[str]]:
    errors: list[str] = []
    trials: dict[tuple[str, str], dict[str, Any]] = {}
    for condition in CONDITIONS:
        for mode in MODES:
            trial = _validate_trial(condition, mode, errors)
            if trial is not None:
                trials[(condition, mode)] = trial
    baselines = {condition: baseline for condition in CONDITIONS
                 if (baseline := _validate_baseline(condition, errors)) is not None}
    calibrations = _validate_calibrations(errors)
    map_doc = _read_json(COLUMN_MAP, errors)
    preflight = _read_json(PREFLIGHT, errors)
    eye_manifest = _read_json(EYE_MANIFEST, errors)
    if errors:
        return False, errors
    if output.exists() and not force and not check_only:
        return False, [f"refusing to overwrite existing report without --force: {_relative(output)}"]
    if check_only:
        return True, []
    assert map_doc is not None and preflight is not None and eye_manifest is not None
    content = _report_text(trials, baselines, calibrations, preflight, map_doc, eye_manifest)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(content, encoding="utf-8")
    temporary.replace(output)
    return True, []


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    parser.add_argument("--check-only", action="store_true", help="validate all evidence without writing the report")
    parser.add_argument("--force", action="store_true", help="replace the report after all evidence validates")
    args = parser.parse_args(argv)
    output = args.out if args.out.is_absolute() else ROOT / args.out
    ready, errors = build_report(check_only=args.check_only, force=args.force, output=output)
    if not ready:
        print(json.dumps({"ready": False, "report_written": False, "errors": errors}, ensure_ascii=False, indent=2))
        return 1
    if args.check_only:
        print(json.dumps({"ready": True, "report_written": False, "report": str(output)}, ensure_ascii=False, indent=2))
    else:
        print(json.dumps({"ready": True, "report_written": True, "report": str(output)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
