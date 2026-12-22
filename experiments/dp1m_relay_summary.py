"""Summarize only verified DP1m neural replay reports (standard library only)."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = ROOT / "reports"
DEFAULT_OUTPUT = ROOT / "reports"
EXPECTED = {(31, "left"), (31, "right"), (43, "left"), (43, "right")}
CHECKS = ("rates", "counts", "dp", "orn")


def _load_verified(path: Path) -> dict:
    doc = json.loads(path.read_text(encoding="utf-8"))
    if doc.get("status") != "verified":
        raise ValueError(f"{path.name}: status is not verified")
    checks = doc.get("framewise_checks")
    if not isinstance(checks, dict):
        raise ValueError(f"{path.name}: missing framewise_checks")
    for name in CHECKS:
        check = checks.get(name)
        if not isinstance(check, dict) or check.get("exact") is not True:
            raise ValueError(f"{path.name}: {name} exact match did not pass")
        if check.get("matching_frames") != 200 or check.get("total_frames") != 200:
            raise ValueError(f"{path.name}: {name} must match all 200 bins")
    bins = doc.get("spike_counts_per_10ms_bin")
    if not isinstance(bins, list) or len(bins) != 200:
        raise ValueError(f"{path.name}: expected exactly 200 spike bins")
    if doc.get("bin_ms") != 10:
        raise ValueError(f"{path.name}: expected 10 ms bins")
    if doc.get("replay_kind") != "archived_odor_rate_neural_replay_only":
        raise ValueError(f"{path.name}: unexpected replay kind")
    if doc.get("trajectory_status") != "archived_only_no_flight_rerun":
        raise ValueError(f"{path.name}: trajectory was not marked archived-only")
    for i, frame in enumerate(bins):
        cells = frame.get("cells")
        if not isinstance(cells, dict):
            raise ValueError(f"{path.name}: bin {i} has no cell counts")
        for rid, count in cells.items():
            if not isinstance(rid, str) or isinstance(count, bool) or not isinstance(count, int) or count < 0:
                raise ValueError(f"{path.name}: invalid count for cell {rid!r} in bin {i}")
    return doc


def assemble(input_dir: Path, output_dir: Path) -> tuple[Path, Path]:
    reports = sorted(input_dir.glob("dp1m-relay-*.json"))
    if len(reports) != 4:
        raise ValueError(f"expected exactly four relay reports in {input_dir}, found {len(reports)}")
    records: dict[tuple[int, str], dict] = {}
    for path in reports:
        doc = _load_verified(path)
        seed, side = doc.get("seed"), doc.get("odor_side")
        if isinstance(seed, bool) or not isinstance(seed, int) or side not in ("left", "right"):
            raise ValueError(f"{path.name}: invalid seed/odor_side")
        key = (seed, side)
        if key in records:
            raise ValueError(f"duplicate seed/stimulus archive: {key}")
        records[key] = doc
    if set(records) != EXPECTED:
        raise ValueError(f"reports must cover exactly seed 31/43 × left/right; found {sorted(records)}")

    # Sum every 10 ms bin for each cell in each archived stimulus condition.
    sums: dict[tuple[int, str, str], dict] = {}
    for (seed, stimulus), doc in sorted(records.items()):
        metadata_by_id: dict[str, dict] = {}
        for cell in doc.get("path_cells", []):
            rid = cell.get("root_id")
            if not isinstance(rid, str) or not rid:
                raise ValueError(f"seed {seed}/{stimulus}: invalid path cell id")
            metadata = {"primary_type": str(cell.get("type", "")),
                        "anatomical_side": str(cell.get("anatomical_side", ""))}
            previous = metadata_by_id.setdefault(rid, metadata)
            if previous != metadata:
                raise ValueError(f"seed {seed}/{stimulus}: inconsistent metadata for cell {rid}")
        if not metadata_by_id:
            raise ValueError(f"seed {seed}/{stimulus}: empty pathway cell list")
        totals = {rid: 0 for rid in metadata_by_id}
        for frame in doc["spike_counts_per_10ms_bin"]:
            observed = frame["cells"]
            if set(observed) != set(metadata_by_id):
                raise ValueError(f"seed {seed}/{stimulus}: pathway cells vary across bins")
            for rid, value in observed.items():
                totals[rid] += value
        for rid, total in totals.items():
            rowkey = (seed, rid, metadata_by_id[rid]["primary_type"], metadata_by_id[rid]["anatomical_side"])
            if rowkey not in sums:
                sums[rowkey] = {"left": None, "right": None,
                                "left_bins": None, "right_bins": None}
            sums[rowkey][stimulus] = total
            sums[rowkey][f"{stimulus}_bins"] = [frame["cells"][rid]
                                                 for frame in doc["spike_counts_per_10ms_bin"]]

    output_dir.mkdir(parents=True, exist_ok=True)
    md_path = output_dir / "dp1m-relay-summary.md"
    csv_path = output_dir / "dp1m-relay-summary.csv"
    ordered = sorted(sums.items(), key=lambda item: (item[0][0], item[0][2], item[0][3], item[0][1]))
    with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("seed", "root_id", "primary_type", "anatomical_side",
                         "left_odor_spikes", "right_odor_spikes", "left_odor_bins", "right_odor_bins",
                         "different_10ms_bins"))
        for (seed, rid, typ, anatomical_side), values in ordered:
            if values["left"] is None or values["right"] is None:
                raise ValueError(f"seed {seed}: cell {rid} absent from one stimulus condition")
            changed = sum(a != b for a, b in zip(values["left_bins"], values["right_bins"]))
            writer.writerow((seed, rid, typ, anatomical_side, values["left"], values["right"], 200, 200, changed))

    with md_path.open("w", encoding="utf-8") as handle:
        handle.write("# DP1m 릴레이 신경 재생 요약\n\n")
        handle.write("검증 상태가 `verified`이고 입력률, ORN, DP, 선택 DN 수가 각각 200/200개 10 ms 구간에서 정확히 일치한 네 기록만 집계했습니다. 값은 각 2초 조건에서 세포별로 센 스파이크 총합입니다.\n\n")
        handle.write("| 시드 | 세포 ID | 세포 유형 | 해부학적 측 | 왼쪽 냄새 스파이크 | 오른쪽 냄새 스파이크 | 값이 다른 10 ms 구간 |\n")
        handle.write("|---:|---|---|---|---:|---:|---:|\n")
        for (seed, rid, typ, anatomical_side), values in ordered:
            if values["left"] is None or values["right"] is None:
                raise ValueError(f"seed {seed}: cell {rid} absent from one stimulus condition")
            changed = sum(a != b for a, b in zip(values["left_bins"], values["right_bins"]))
            handle.write(f"| {seed} | `{rid}` | {typ or '미상'} | {anatomical_side or '미상'} | {values['left']} | {values['right']} | {changed}/200 |\n")
        handle.write("\n**해석 범위:** 표는 아카이브된 좌·우 냄새 입력을 사용한 기술적 스파이크 합계입니다. 두 입력 조건의 공간 배치 오프셋은 원 실험에 포함된 채 유지되며 여기서 보정하지 않았습니다. 신경 지연을 추정하거나 정렬하지 않았고, 누적 합계만으로 어느 입력이 차이를 만들었는지 또는 생물학적 기능을 단정할 수 없습니다. 비행 궤적은 아카이브 기록만 참조했으며 다시 계산하지 않았습니다.\n")
    return md_path, csv_path


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    try:
        md_path, csv_path = assemble(args.input_dir, args.output_dir)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        parser.error(str(exc))
    print(f"wrote {md_path}")
    print(f"wrote {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
