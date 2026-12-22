"""Run and audit the fixed three-seed radial DN flight set."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments"
for _path in (ROOT, EXP):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

SEEDS = (227, 239, 251)
CONDITIONS = ("left", "right", "blank")
OUT = ROOT / "reports" / "radial-fixed-multiseed"
MANIFEST_SHA256 = "3f7a5f95c3461bcea40fd3e026cb6cca2d0d8b168b9de6901be0d925c1554511"
SELECTED_TYPES = ("DNbe001", "DNge133")


def _require_frozen_selection() -> dict[str, Any]:
    import radial_blank_flight

    manifest = radial_blank_flight._read_manifest()
    if manifest.get("manifest_sha256") != MANIFEST_SHA256:
        raise ValueError("frozen manifest does not match the precommitted SHA-256")
    if tuple(manifest.get("selected_types", ())) != SELECTED_TYPES:
        raise ValueError(f"frozen selected types must be {SELECTED_TYPES}")
    return manifest


def cmd_trial(args: argparse.Namespace) -> int:
    import radial_blank_flight as flight

    _require_frozen_selection()
    previous_out = flight.OUT
    try:
        flight.OUT = OUT
        return int(flight.cmd_trial(args))
    finally:
        flight.OUT = previous_out


def cmd_render(args: argparse.Namespace) -> int:
    import radial_blank_flight as flight

    previous_out = flight.OUT
    try:
        flight.OUT = OUT
        return int(flight.cmd_render(args))
    finally:
        flight.OUT = previous_out


def _first_entry(doc: dict[str, Any]) -> tuple[str | None, float | None, bool]:
    times = doc.get("result", {}).get("entry_time_s_by_side", {})
    entered = [(side, time) for side, time in times.items() if time is not None]
    if not entered:
        return None, None, False
    earliest = min(float(time) for _, time in entered)
    first = [side for side, time in entered if abs(float(time) - earliest) <= 1e-12]
    return (first[0] if len(first) == 1 else None), earliest, len(first) != 1


def audit() -> dict[str, Any]:
    import radial_blank_flight_audit as base_audit

    manifest = _require_frozen_selection()
    previous_out, previous_seed = base_audit.OUT, base_audit.SEED
    trials: list[dict[str, Any]] = []
    docs: dict[tuple[int, str], dict[str, Any]] = {}
    try:
        base_audit.OUT = OUT
        for seed in SEEDS:
            base_audit.SEED = seed
            for condition in CONDITIONS:
                result = base_audit._audit_trial(condition, manifest)
                path = OUT / f"s{seed}-{condition}.json"
                doc = json.loads(path.read_text(encoding="utf-8"))
                docs[(seed, condition)] = doc
                choice, entry_time, tie = _first_entry(doc)
                result["first_entry_side"] = choice
                result["first_entry_time_s"] = entry_time
                result["choice_class"] = ("tie" if tie else "no_entry" if choice is None else
                                           "target_first" if choice == condition else
                                           "wrong_first" if condition != "blank" else "neutral_choice")
                if tie:
                    result.setdefault("issues", []).append("nonunique first surface entry (tie)")
                    result["passed"] = False
                trials.append(result)
    finally:
        base_audit.OUT, base_audit.SEED = previous_out, previous_seed

    paired = []
    for seed in SEEDS:
        by_condition = {t["condition"]: t for t in trials if t.get("path", "").endswith(f"s{seed}-{t['condition']}.json")}
        # The per-trial path is repository-relative and includes the seed.
        left, right, blank = (by_condition[name] for name in CONDITIONS)
        blank_choice = blank["first_entry_side"]
        opposite_odor = None if blank_choice is None else ("right" if blank_choice == "left" else "left")
        opposite_result = by_condition.get(opposite_odor) if opposite_odor else None
        reversal = None if opposite_result is None or opposite_result["first_entry_side"] is None else (
            opposite_result["first_entry_side"] != blank_choice)
        paired.append({
            "seed": seed,
            "left_odor": {"first_choice": left["first_entry_side"], "entry_time_s": left["first_entry_time_s"], "classification": left["choice_class"]},
            "right_odor": {"first_choice": right["first_entry_side"], "entry_time_s": right["first_entry_time_s"], "classification": right["choice_class"]},
            "both_odor_targets_first": left["choice_class"] == "target_first" and right["choice_class"] == "target_first",
            "blank": {"first_choice": blank_choice, "entry_time_s": blank["first_entry_time_s"], "classification": blank["choice_class"]},
            "neutral_choice_reversal_under_opposite_odor": reversal,
        })

    document = {
        "schema_version": 1,
        "audit_id": "radial-fixed-multiseed-independent-audit",
        "seeds": list(SEEDS), "conditions": list(CONDITIONS),
        "manifest_sha256": manifest["manifest_sha256"],
        "trials": trials, "seed_paired_choices": paired,
        "passed": len(trials) == 9 and all(t.get("passed", False) for t in trials),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    target = OUT / "audit.json"
    temporary = target.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(document, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(target)
    return document


def cmd_audit(_args: argparse.Namespace) -> int:
    result = audit()
    print(json.dumps({"audit": str(OUT / "audit.json"), "passed": result["passed"],
                      "trial_count": len(result["trials"])}, indent=2))
    return 0 if result["passed"] else 1


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _decoded_frame_count(video: Path) -> int:
    ffprobe = shutil.which("ffprobe")
    if ffprobe is None:
        raise RuntimeError("ffprobe is required to verify decoded video frame counts")
    completed = subprocess.run(
        [ffprobe, "-v", "error", "-select_streams", "v:0", "-count_frames",
         "-show_entries", "stream=nb_read_frames", "-of", "default=noprint_wrappers=1:nokey=1", str(video)],
        check=True, capture_output=True, text=True,
    )
    value = completed.stdout.strip().splitlines()
    if not value or not value[0].isdigit():
        raise ValueError(f"ffprobe did not return a decoded frame count for {video}")
    return int(value[0])


def _md_link(path: Path, from_dir: Path) -> str:
    return Path(__import__("os").path.relpath(path, from_dir)).as_posix()


def _write_report() -> dict[str, Any]:
    audit_path = OUT / "audit.json"
    if not audit_path.is_file():
        raise FileNotFoundError(f"run audit first: {audit_path}")
    audit_doc = json.loads(audit_path.read_text(encoding="utf-8"))
    if (audit_doc.get("passed") is not True or len(audit_doc.get("trials", [])) != 9
            or not all(item.get("passed") is True for item in audit_doc["trials"])):
        raise ValueError("report requires a passed audit containing exactly nine trials")
    if audit_doc.get("manifest_sha256") != MANIFEST_SHA256:
        raise ValueError("audit manifest hash does not match the precommitted selection")

    records: dict[tuple[int, str], dict[str, Any]] = {}
    file_rows: list[dict[str, str | int]] = []
    for seed in SEEDS:
        for condition in CONDITIONS:
            stem = f"s{seed}-{condition}"
            raw, video = OUT / f"{stem}.json", OUT / f"{stem}.mp4"
            log, render_log = OUT / f"{stem}.log", OUT / f"{stem}.render.log"
            for required in (raw, video, log, render_log):
                if not required.is_file():
                    raise FileNotFoundError(f"report evidence missing: {required}")
            render_text = render_log.read_text(encoding="utf-8", errors="replace")
            if not re.search(r"nvidia|nvenc", render_text, re.IGNORECASE):
                raise ValueError(f"render log does not document NVIDIA/NVENC: {render_log}")
            doc = json.loads(raw.read_text(encoding="utf-8"))
            if doc.get("seed") != seed or doc.get("condition") != condition:
                raise ValueError(f"seed/condition mismatch in {raw}")
            if len(doc.get("frames", [])) != 501 or doc.get("result", {}).get("complete") is not True:
                raise ValueError(f"raw record is not a complete 501-frame trial: {raw}")
            decoded = _decoded_frame_count(video)
            if decoded != 501:
                raise ValueError(f"video does not decode to 501 frames ({decoded}): {video}")
            records[(seed, condition)] = doc
            for artifact in (raw, video, log):
                file_rows.append({"seed": seed, "condition": condition,
                                  "kind": artifact.suffix.lstrip("."),
                                  "path": artifact.relative_to(ROOT).as_posix(),
                                  "sha256": _sha256(artifact), "bytes": artifact.stat().st_size})

    if len(file_rows) != 27:
        raise AssertionError(f"expected 27 hashed raw/video/log artifacts, got {len(file_rows)}")
    OUT.mkdir(parents=True, exist_ok=True)
    csv_path = OUT / "artifacts.sha256.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=("seed", "condition", "kind", "path", "sha256", "bytes"))
        writer.writeheader()
        writer.writerows(file_rows)

    audited = {}
    for item in audit_doc["trials"]:
        trial_stem = Path(item["path"]).stem
        seed = int(trial_stem.split("-", 1)[0][1:])
        audited[(seed, item["condition"])] = item
    doc_dir = ROOT / "docs" / "experiment-records"
    lines = [
        "# DNbe001·DNge133 고정 조합의 새 시드 방사형 비행 결과", "",
        "시드 227·239·251에 좌향 향, 우향 향, 무향 조건을 각 한 번씩 적용했다. 각 행은 5초 비행 원본, 렌더 영상, 실행 로그에 연결한다. 표면 진입은 기록된 비행 구간을 2 ms 간격으로 보간해 표면 거리 2 cm 이내에 처음 도달한 시각으로 판정했다.", "",
        "| 시드 | 조건 | 최초 선택 | 최초 진입 (초) | 왼쪽 최소 표면 간격 (m) | 오른쪽 최소 표면 간격 (m) | 원본 | 영상 | 실행 로그 | 렌더 로그 |",
        "|---:|---|---|---:|---:|---:|---|---|---|---|",
    ]
    choice_labels = {"left": "왼쪽", "right": "오른쪽", None: "미진입"}
    for seed in SEEDS:
        for condition in CONDITIONS:
            doc = records[(seed, condition)]
            report_trial = audited[(seed, condition)]
            choice = report_trial.get("first_entry_side")
            when = report_trial.get("first_entry_time_s")
            minima = doc["result"]["minimum_gap_m"]
            stem = f"s{seed}-{condition}"
            paths = [OUT / f"{stem}.json", OUT / f"{stem}.mp4", OUT / f"{stem}.log", OUT / f"{stem}.render.log"]
            links = [f"[{label}]({_md_link(path, doc_dir)})" for label, path in zip(("JSON", "MP4", "로그", "NVIDIA"), paths)]
            lines.append(f"| {seed} | {condition} | {choice_labels.get(choice, '동시 진입')} | "
                         f"{'—' if when is None else f'{when:.3f}'} | {minima['left']:.6f} | {minima['right']:.6f} | "
                         + " | ".join(links) + " |")

    paired = audit_doc["seed_paired_choices"]
    left_targets = sum(records[(s, "left")]["result"]["outcome"] == "target_first" for s in SEEDS)
    right_targets = sum(records[(s, "right")]["result"]["outcome"] == "target_first" for s in SEEDS)
    both = sum(bool(row["both_odor_targets_first"]) for row in paired)
    blank_choices = sum(row["blank"]["first_choice"] is not None for row in paired)
    no_entries = {condition: sum(audited[(seed, condition)]["choice_class"] == "no_entry" for seed in SEEDS)
                  for condition in CONDITIONS}
    switches = [row["neutral_choice_reversal_under_opposite_odor"] for row in paired]
    switch_n = sum(value is True for value in switches)
    switch_den = sum(value is not None for value in switches)
    lines += [
        "", "## 시드 짝 비교", "",
        f"- 두 향 조건에서 모두 향 쪽 과일이 먼저 선택된 시드: **{both}/3**.",
        f"- 좌향 향의 목표 선진입: **{left_targets}/3**; 우향 향의 목표 선진입: **{right_targets}/3**.",
        f"- 무향에서 최초 진입이 있었던 시드: **{blank_choices}/3**. 각 무향 선택과 반대편 향 조건에서 선택이 반대쪽으로 전환된 경우: **{switch_n}/{switch_den}** (전환 판정 가능한 시드 기준).",
        f"- 미진입은 별도로 집계했다: 좌향 향 {no_entries['left']}/3, 우향 향 {no_entries['right']}/3, 무향 {no_entries['blank']}/3. 반대 과일 선진입은 목표 오선택으로 분류하며 동시 진입은 동률로 분류한다.",
        "", "## 증거와 해석 범위", "",
        "기존 파일럿 시드 211은 사전 계획대로 새 시드 결과의 분모에서 제외했다. 세 시드 모두 같은 속도와 초기 몸 위치·자세를 사용했고, 향 입력을 조향 명령으로 바꾸는 외부 DN decoder를 사용했다. 기록된 조건에는 충돌이나 착지가 없다. 이 자료는 고정된 세 시드의 시뮬레이션 결과이며, 실제 로봇 성능이나 더 넓은 시드 집단으로 일반화하지 않는다.",
        "", f"고정 선택 manifest SHA-256: `{audit_doc['manifest_sha256']}`. 독립 감사: [audit.json]({_md_link(audit_path, doc_dir)}). 원본·영상·시행 로그 SHA-256 목록: [artifacts.sha256.csv]({_md_link(csv_path, doc_dir)}).", "",
    ]
    report_path = doc_dir / "radial-fixed-multiseed-results.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return {"report": str(report_path), "artifact_hashes": str(csv_path),
            "hashed_files": len(file_rows), "trials": len(records)}


def cmd_report(_args: argparse.Namespace) -> int:
    result = _write_report()
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    for command in ("trial", "render"):
        sub = subs.add_parser(command)
        sub.add_argument("--seed", type=int, choices=SEEDS, required=True)
        sub.add_argument("--condition", choices=CONDITIONS, required=True)
        sub.set_defaults(func=cmd_trial if command == "trial" else cmd_render)
    subs.add_parser("audit").set_defaults(func=cmd_audit)
    subs.add_parser("report").set_defaults(func=cmd_report)
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
