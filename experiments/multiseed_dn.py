"""Multi-seed descending output screen and frozen-winner flight validation.

Stage 1 (``screen``) replays the four archived intact seed-31/43 odor inputs
through the existing :class:`flywire783.Brain` at 10 ms, reuses the archived
seed-19 whole-brain totals, and then tests every annotated bilateral
descending primary type for an ipsilateral > contralateral mean spike count in
all six seed/odor conditions.  The best-ranked qualifying type is frozen.

Stage 2 (``flight``) is allowed only after a winner is frozen.  It runs four
fresh closed-loop Flybody trials on untouched seeds 53 and 67, both odor sides,
using the existing decoder, speed, duration and fruit geometry.  The robot is
off and no neuron is forced.

Stage 3 (``render`` / ``score``) renders one light-background video per trial
with the frozen candidate name taken from the trial record, and summarizes
first side, signed yaw, minimum surface gaps and success fractions.

Importing this module does not launch a simulation. The screen stage
requires the archived input records described above.
"""
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import math
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
OUT = REPORTS / "multiseed-dn"
EXPERIMENTS = ROOT / "experiments"
if str(EXPERIMENTS) not in sys.path:
    sys.path.insert(0, str(EXPERIMENTS))

SCREEN_SEEDS = (19, 31, 43)
FLIGHT_SEEDS = (53, 67)
SIDES = ("left", "right")
CONDITIONS = tuple(f"s{seed}-{side}" for seed in SCREEN_SEEDS for side in SIDES)
ORN_TYPES = ("ORN_DM1", "ORN_DM4", "ORN_DP1m", "ORN_DM2", "ORN_VA2", "ORN_VM2")
DP_TYPE = "DP1m_adPN"
EXCLUDED_TYPE = "DNge065"
BIN_MS = 10
STEPS = 200
DURATION_S = 2.0
FLIGHT_START_OFFSET = np.array([0.18, 0.0, 0.0], dtype=float)
FLIGHT_INITIAL_YAW = math.pi
EXPECTED_NEURONS = 138639
UNKNOWN_TYPE_NAMES = {"", "nan", "none", "unknown"}


# ---------------------------------------------------------------------------
# Small I/O helpers
# ---------------------------------------------------------------------------
def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _rel(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT)).replace("\\", "/")
    except ValueError:
        return str(path)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_array(array: np.ndarray) -> str:
    value = np.ascontiguousarray(array)
    digest = hashlib.sha256()
    digest.update(str(value.dtype).encode("ascii"))
    digest.update(str(value.shape).encode("ascii"))
    digest.update(value.tobytes())
    return digest.hexdigest()


def _sha256_json(value: Any) -> str:
    text = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return _sha256_bytes(text.encode("utf-8"))


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def _atomic_write_json(path: Path, value: Any) -> None:
    _atomic_write_text(path, json.dumps(value, indent=2, allow_nan=False) + "\n")


def _atomic_save_npz(path: Path, **arrays: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(temporary, **arrays)
    os.replace(temporary, path)


def _read_json(path: Path) -> Any:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _read_counts(path: Path) -> np.ndarray | None:
    if not path.is_file():
        return None
    try:
        with np.load(path) as archive:
            key = next((name for name in archive.files if "count" in name.lower()), archive.files[0])
            array = np.asarray(archive[key])
    except Exception:
        return None
    if array.shape != (EXPECTED_NEURONS,):
        return None
    return array.astype(np.int64, copy=False)


class Logger:
    """Write the same line to stdout and to a UTF-8 log file."""

    def __init__(self, path: Path, mode: str = "w") -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self._handle = path.open(mode, encoding="utf-8")

    def write(self, message: str) -> None:
        line = f"[{_now()}] {message}"
        print(line)
        self._handle.write(line + "\n")
        self._handle.flush()

    def close(self) -> None:
        self._handle.close()

    def __enter__(self) -> "Logger":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


def _write_csv(path: Path, fields: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


# ---------------------------------------------------------------------------
# Metadata and screening inputs
# ---------------------------------------------------------------------------
def _load_metadata() -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray]:
    import pandas as pd

    base = REPORTS / "Drosophila_brain_model-main"
    ids = pd.read_csv(base / "Completeness_783.csv", index_col=0).index.astype(str).tolist()
    if len(ids) != EXPECTED_NEURONS:
        raise ValueError(f"expected {EXPECTED_NEURONS} connectome cells, found {len(ids)}")
    types_frame = pd.read_csv(REPORTS / "codex783-types.csv.gz", dtype=str).set_index("root_id")
    sides_frame = pd.read_csv(REPORTS / "codex783-sides.csv.gz", dtype=str).set_index("root_id")
    types = types_frame["primary_type"].reindex(ids).fillna("").astype(str).to_numpy()
    sides = sides_frame["side"].reindex(ids).fillna("").astype(str).to_numpy()
    super_class = sides_frame["super_class"].reindex(ids).fillna("").astype(str).to_numpy()
    return ids, types, sides, super_class


def _source_paths(seed: int, side: str) -> dict[str, Path]:
    if seed == 19:
        stem = f"lateral-cider-baseline-s19-{side}"
        return {"counts": REPORTS / f"{stem}.npz", "trial": REPORTS / f"{stem}.json"}
    if seed in (31, 43):
        return {"trial": REPORTS / f"dp1m-intact-s{seed}-{side}.json"}
    raise ValueError(f"unsupported screen seed {seed}")


def _counts_path(key: str) -> Path:
    return OUT / "counts" / f"{key}.npz"


def _sidecar_path(key: str) -> Path:
    return OUT / "counts" / f"{key}.json"


def _replay_path(key: str) -> Path:
    return OUT / "replay" / f"{key}.json"


def _condition_log_path(key: str) -> Path:
    return OUT / "logs" / f"{key}.log"


def _condition_key(seed: int, side: str) -> str:
    return f"s{seed}-{side}"


def _split_condition(key: str) -> tuple[int, str]:
    seed_text, side = key.rsplit("-", 1)
    return int(seed_text[1:]), side


def _status_accepted(status: object) -> bool:
    return status in ("accepted", "verified")


def _validate_seed19(seed: int, side: str, source: dict[str, Path], log: Logger) -> tuple[np.ndarray, dict[str, Any]]:
    if not source["counts"].is_file():
        raise FileNotFoundError(source["counts"])
    if not source["trial"].is_file():
        raise FileNotFoundError(source["trial"])
    counts_sha = _sha256_file(source["counts"])
    trial_sha = _sha256_file(source["trial"])
    trial = json.loads(source["trial"].read_text(encoding="utf-8"))
    if trial.get("seed") != seed or trial.get("side") != side:
        raise ValueError(f"{source['trial'].name}: seed/side metadata mismatch")
    if trial.get("profile") != "cider":
        raise ValueError(f"{source['trial'].name}: expected cider profile")
    if set(trial.get("orn_types", [])) != set(ORN_TYPES):
        raise ValueError(f"{source['trial'].name}: unexpected ORN type set")
    if trial.get("ended") is not False:
        raise ValueError(f"{source['trial'].name}: ended is not false")
    frames = trial.get("frames")
    if not isinstance(frames, list) or len(frames) != STEPS + 1:
        raise ValueError(f"{source['trial'].name}: expected {STEPS + 1} frames")

    with np.load(source["counts"]) as archive:
        key = next((name for name in archive.files if "count" in name.lower()), archive.files[0])
        array = np.asarray(archive[key])
    if array.shape != (EXPECTED_NEURONS,):
        raise ValueError(f"{source['counts'].name}: counts shape {array.shape}")
    if np.issubdtype(array.dtype, np.integer):
        counts = array.astype(np.int64, copy=False)
    else:
        counts = np.rint(array).astype(np.int64)
    if np.any(counts < 0):
        raise ValueError(f"{source['counts'].name}: negative spike count")

    validation = {
        "frame_count": len(frames),
        "ended_false": True,
        "profile": "cider",
        "orn_types": list(ORN_TYPES),
        "counts_shape": list(counts.shape),
        "counts_dtype": str(counts.dtype),
    }
    log.write(f"accepted archived seed 19 {side}: total spikes={int(counts.sum())}")
    log.write(f"  source counts sha256={counts_sha}")
    log.write(f"  source trial sha256={trial_sha}")
    return counts, {
        "source_counts_sha256": counts_sha,
        "source_trial_sha256": trial_sha,
        "validation": validation,
    }


def _replay_condition(seed: int, side: str, source: dict[str, Path], log: Logger) -> tuple[np.ndarray, dict[str, Any]]:
    import dp1m_relay
    import flywire783

    trial_path = source["trial"]
    if not trial_path.is_file():
        raise FileNotFoundError(trial_path)
    trial_sha = _sha256_file(trial_path)
    trial = json.loads(trial_path.read_text(encoding="utf-8"))
    if trial.get("mode") != "intact":
        raise ValueError(f"{trial_path.name}: expected intact archive")
    if trial.get("seed") != seed or trial.get("side") != side:
        raise ValueError(f"{trial_path.name}: seed/side metadata mismatch")
    frames = trial.get("frames")
    if not isinstance(frames, list) or len(frames) != STEPS + 1:
        raise ValueError(f"{trial_path.name}: expected {STEPS + 1} archived frames")

    trace_path = REPORTS / "dp1m-trace.json"
    selected_type, selected_ids, _paths = dp1m_relay.selected_paths(trace_path)
    ids, types, sides = dp1m_relay._cell_metadata()
    index = {root_id: i for i, root_id in enumerate(ids)}
    if any(root_id not in index for root_id in selected_ids):
        raise ValueError("selected DN ids are missing from the connectome")
    for root_id, expected_side in zip(selected_ids, SIDES):
        i = index[root_id]
        if str(types[i]) != selected_type or str(sides[i]) != expected_side:
            raise ValueError(f"selected id {root_id} is {types[i]!r}/{sides[i]!r}")
    dn_indices = np.asarray([index[root_id] for root_id in selected_ids], dtype=int)

    np.random.seed(seed)
    brain = flywire783.Brain(str(ROOT), seed, orn_types=dp1m_relay.ORN_TYPES)
    orn_idx = {
        current: np.concatenate(
            [brain.type_indices[name][brain.sides[brain.type_indices[name]] == current]
             for name in dp1m_relay.ORN_TYPES]
        )
        for current in SIDES
    }
    dp_idx = {
        current: brain.type_indices[dp1m_relay.DP_TYPE][brain.sides[brain.type_indices[dp1m_relay.DP_TYPE]] == current]
        for current in SIDES
    }
    if any(len(value) != 1 for value in dp_idx.values()):
        raise ValueError("expected one bilateral DP1m_adPN cell")

    checks: dict[str, list[bool]] = {"rates": [], "counts": [], "dp": [], "orn": []}
    mismatches: list[dict[str, Any]] = []
    log.write(f"start neural replay {trial_path.name}: seed={seed} side={side}")
    log.write(f"  source trial sha256={trial_sha}")
    log.write(f"  selected type={selected_type} ids={selected_ids} bin_ms={dp1m_relay.BIN_MS}")

    for step, frame in enumerate(frames[1:], start=1):
        rates = [float(value) for value in frame["rates"]]
        if len(rates) != 2:
            raise ValueError(f"{trial_path.name}: frame {step} has invalid odor rates")
        before = np.asarray(brain.monitor.count, dtype=np.int64).copy()
        brain.step(*rates, ms=dp1m_relay.BIN_MS)
        delta = np.asarray(brain.monitor.count, dtype=np.int64) - before
        if delta.size != before.size:
            raise RuntimeError("brain monitor population size changed")
        replayed = {
            "rates": rates,
            "counts": [int(delta[dn_indices[0]]), int(delta[dn_indices[1]])],
            "dp": [int(delta[dp_idx[current][0]]) for current in SIDES],
            "orn": [int(delta[orn_idx[current]].sum()) for current in SIDES],
        }
        archived = {
            "rates": [float(value) for value in frame["rates"]],
            "counts": [int(value) for value in frame["counts"]],
            "dp": [int(value) for value in frame["dp"]],
            "orn": [int(value) for value in frame["orn"]],
        }
        for key in checks:
            matches = replayed[key] == archived[key]
            checks[key].append(matches)
            if not matches:
                mismatches.append({
                    "step": step, "key": key,
                    "replayed": replayed[key], "archived": archived[key],
                })
        if step % 20 == 0 or step == STEPS:
            log.write(
                f"  step {step:3d}/{STEPS} rates={rates} dn={replayed['counts']} "
                f"dp={replayed['dp']} orn={replayed['orn']} "
                f"match={all(checks[key][-1] for key in checks)}"
            )

    whole = np.asarray(brain.monitor.count, dtype=np.int64).copy()
    brain = None
    gc.collect()
    if whole.shape != (EXPECTED_NEURONS,):
        raise RuntimeError(f"whole-brain monitor shape {whole.shape}, expected {(EXPECTED_NEURONS,)}")
    summary = {
        key: {
            "matching_frames": int(sum(values)),
            "total_frames": len(values),
            "exact": bool(all(values)),
        }
        for key, values in checks.items()
    }
    status = "verified" if all(value["exact"] for value in summary.values()) else "failed_reproduction"
    log.write(f"finished replay {trial_path.name}: status={status}")
    log.write(f"  whole-brain total spikes={int(whole.sum())}")
    for key, value in summary.items():
        log.write(f"  {key}: {value['matching_frames']}/{value['total_frames']} exact")
    if mismatches:
        log.write(f"  first mismatches={json.dumps(mismatches[:10], allow_nan=False)}")
    return whole, {
        "status": status,
        "source_trial_sha256": trial_sha,
        "selected_type": selected_type,
        "selected_ids": selected_ids,
        "framewise_checks": summary,
        "mismatches": mismatches[:50],
        "steps": STEPS,
        "bin_ms": dp1m_relay.BIN_MS,
        "whole_brain_total_spikes": int(whole.sum()),
    }


def _ensure_seed19(seed: int, side: str, log: Logger, force: bool) -> tuple[np.ndarray, dict[str, Any]]:
    key = _condition_key(seed, side)
    source = _source_paths(seed, side)
    if not force and _sidecar_path(key).is_file() and _counts_path(key).is_file():
        sidecar = _read_json(_sidecar_path(key))
        if isinstance(sidecar, dict) and sidecar.get("status") == "accepted":
            counts = _read_counts(_counts_path(key))
            if (
                counts is not None
                and source["counts"].is_file()
                and source["trial"].is_file()
                and sidecar.get("source_counts_sha256") == _sha256_file(source["counts"])
                and sidecar.get("source_trial_sha256") == _sha256_file(source["trial"])
                and sidecar.get("counts_content_sha256") == _sha256_array(counts)
            ):
                log.write(f"resume: archived {key} already accepted")
                return counts, sidecar

    counts, info = _validate_seed19(seed, side, source, log)
    content_sha = _sha256_array(counts)
    _atomic_save_npz(_counts_path(key), counts=counts)
    document = {
        "seed": seed,
        "odor_side": side,
        "kind": "archived_npz",
        "status": "accepted",
        "source_counts": _rel(source["counts"]),
        "source_trial": _rel(source["trial"]),
        "counts_file": _rel(_counts_path(key)),
        "counts_content_sha256": content_sha,
        "whole_brain_total_spikes": int(counts.sum()),
        "updated_at": _now(),
        **info,
    }
    _atomic_write_json(_sidecar_path(key), document)
    return counts, document


def _ensure_replay(seed: int, side: str, log: Logger, force: bool) -> tuple[np.ndarray, dict[str, Any]]:
    key = _condition_key(seed, side)
    source = _source_paths(seed, side)
    if not force and _replay_path(key).is_file() and _counts_path(key).is_file():
        replay = _read_json(_replay_path(key))
        if isinstance(replay, dict) and replay.get("status") == "verified":
            counts = _read_counts(_counts_path(key))
            if (
                counts is not None
                and source["trial"].is_file()
                and replay.get("source_trial_sha256") == _sha256_file(source["trial"])
                and replay.get("counts_content_sha256") == _sha256_array(counts)
            ):
                log.write(f"resume: replay {key} already verified")
                return counts, replay

    counts, info = _replay_condition(seed, side, source, log)
    content_sha = _sha256_array(counts)
    _atomic_save_npz(_counts_path(key), counts=counts)
    document = {
        "seed": seed,
        "odor_side": side,
        "kind": "neural_replay",
        "source_trial": _rel(source["trial"]),
        "counts_file": _rel(_counts_path(key)),
        "counts_content_sha256": content_sha,
        "updated_at": _now(),
        **info,
    }
    _atomic_write_json(_replay_path(key), document)
    return counts, document


def _ensure_condition(seed: int, side: str, log: Logger, force: bool) -> tuple[np.ndarray, dict[str, Any]]:
    if seed == 19:
        return _ensure_seed19(seed, side, log, force)
    return _ensure_replay(seed, side, log, force)


# ---------------------------------------------------------------------------
# Screening analysis
# ---------------------------------------------------------------------------
def _unknown_type(name: str) -> bool:
    return str(name).strip().lower() in UNKNOWN_TYPE_NAMES


def _screen_types(
    ids: list[str],
    types: np.ndarray,
    sides: np.ndarray,
    super_class: np.ndarray,
    counts: dict[str, np.ndarray],
) -> tuple[list[dict[str, Any]], dict[str, Any], int, dict[str, Any] | None]:
    descending = super_class == "descending"
    known_side = np.isin(sides, SIDES)
    known_type = np.asarray([not _unknown_type(value) for value in types], dtype=bool)
    eligible = descending & known_side & known_type

    groups: dict[str, dict[str, list[int]]] = {}
    for i in np.flatnonzero(eligible):
        groups.setdefault(str(types[i]), {"left": [], "right": []})[str(sides[i])].append(int(i))
    bilateral = {name: group for name, group in groups.items() if group["left"] and group["right"]}

    excluded_dn = groups.get(EXCLUDED_TYPE, {"left": [], "right": []})
    excluded_cells = len(excluded_dn["left"]) + len(excluded_dn["right"])
    filter_info = {
        "total_connectome_cells": int(len(ids)),
        "descending_cells": int(descending.sum()),
        "descending_with_unknown_side": int((descending & ~known_side).sum()),
        "descending_with_unknown_type": int((descending & known_side & ~known_type).sum()),
        "descending_known_type_and_side": int(eligible.sum()),
        "non_descending_cells_excluded": int((~descending).sum()),
        "unilateral_type_count_excluded": int(len(groups) - len(bilateral)),
        "excluded_type": EXCLUDED_TYPE,
        "excluded_type_cell_count": int(excluded_cells),
        "bilateral_type_count_before_exclusion": int(len(bilateral)),
        "bilateral_type_count_after_exclusion": int(len(bilateral) - (1 if EXCLUDED_TYPE in bilateral else 0)),
    }

    results: list[dict[str, Any]] = []
    for name, group in bilateral.items():
        if name == EXCLUDED_TYPE:
            continue
        left_indices = group["left"]
        right_indices = group["right"]
        n_left = len(left_indices)
        n_right = len(right_indices)
        cells = []
        for cell_side, indices in (("left", left_indices), ("right", right_indices)):
            for i in indices:
                cells.append({
                    "root_id": str(ids[i]),
                    "side": cell_side,
                    "spike_counts": {condition: int(counts[condition][i]) for condition in CONDITIONS},
                })

        evidence: dict[str, Any] = {}
        margins: list[float] = []
        for condition in CONDITIONS:
            odor_side = condition.rsplit("-", 1)[1]
            contra_side = "right" if odor_side == "left" else "left"
            ipsi_indices = left_indices if odor_side == "left" else right_indices
            contra_indices = right_indices if odor_side == "left" else left_indices
            ipsi_sum = float(counts[condition][ipsi_indices].sum())
            contra_sum = float(counts[condition][contra_indices].sum())
            ipsi_mean = ipsi_sum / len(ipsi_indices)
            contra_mean = contra_sum / len(contra_indices)
            margin = (ipsi_mean - contra_mean) / max(ipsi_mean + contra_mean, 1.0)
            margins.append(margin)
            evidence[condition] = {
                "ipsilateral_side": odor_side,
                "contralateral_side": contra_side,
                "ipsi_cell_count": len(ipsi_indices),
                "contra_cell_count": len(contra_indices),
                "ipsi_total_spikes": ipsi_sum,
                "contra_total_spikes": contra_sum,
                "ipsi_mean_spikes_per_neuron": ipsi_mean,
                "contra_mean_spikes_per_neuron": contra_mean,
                "ipsi_mean_rate_hz": ipsi_mean / DURATION_S,
                "contra_mean_rate_hz": contra_mean / DURATION_S,
                "normalized_margin": margin,
                "ipsi_strictly_greater": bool(ipsi_mean > contra_mean),
            }

        min_margin = float(min(margins))
        qualified = bool(all(item["ipsi_strictly_greater"] for item in evidence.values()))
        results.append({
            "type": name,
            "n_left": n_left,
            "n_right": n_right,
            "multicell": bool(n_left > 1 or n_right > 1),
            "single_pair": bool(n_left == 1 and n_right == 1),
            "cells": cells,
            "conditions": evidence,
            "min_normalized_margin": min_margin,
            "qualified": qualified,
            "rank": None,
        })

    qualified_types = sorted(
        [item for item in results if item["qualified"]],
        key=lambda item: (-item["min_normalized_margin"], item["type"]),
    )
    failed_types = sorted([item for item in results if not item["qualified"]], key=lambda item: item["type"])
    for rank, item in enumerate(qualified_types, start=1):
        item["rank"] = rank
    ordered = qualified_types + failed_types
    winner = qualified_types[0] if qualified_types else None
    return ordered, filter_info, len(qualified_types), winner


def _screen_csv_rows(types: list[dict[str, Any]]) -> tuple[list[str], list[dict[str, Any]]]:
    fields = ["type", "n_left", "n_right", "multicell", "single_pair",
              "min_normalized_margin", "qualified", "rank"]
    for condition in CONDITIONS:
        fields.extend([
            f"{condition}_ipsi_mean", f"{condition}_contra_mean",
            f"{condition}_margin", f"{condition}_ipsi_gt_contra",
        ])
    rows = []
    for item in types:
        row = {
            "type": item["type"], "n_left": item["n_left"], "n_right": item["n_right"],
            "multicell": item["multicell"], "single_pair": item["single_pair"],
            "min_normalized_margin": item["min_normalized_margin"],
            "qualified": item["qualified"], "rank": item["rank"],
        }
        for condition in CONDITIONS:
            evidence = item["conditions"][condition]
            row[f"{condition}_ipsi_mean"] = evidence["ipsi_mean_spikes_per_neuron"]
            row[f"{condition}_contra_mean"] = evidence["contra_mean_spikes_per_neuron"]
            row[f"{condition}_margin"] = evidence["normalized_margin"]
            row[f"{condition}_ipsi_gt_contra"] = evidence["ipsi_strictly_greater"]
        rows.append(row)
    return fields, rows


def _selection_payload(
    counts_sha: dict[str, str],
    types: list[dict[str, Any]],
    winner_type: str | None,
    qualified_count: int,
) -> dict[str, Any]:
    return {
        "conditions": list(CONDITIONS),
        "counts_sha256": counts_sha,
        "types": types,
        "winner_type": winner_type,
        "qualified_count": qualified_count,
    }


def _freeze_winner(screen: dict[str, Any], screen_sha: str) -> dict[str, Any]:
    path = OUT / "frozen-winner.json"
    existing = _read_json(path)
    flight_outputs = sorted((OUT / "flight").glob("s*-*.json"))

    if screen["qualified_count"] == 0:
        if isinstance(existing, dict) and existing.get("status") == "frozen" and flight_outputs:
            raise RuntimeError("refusing to replace a frozen winner after flight outputs exist")
        reason = "screen_inputs_not_accepted" if screen.get("status") == "failed_inputs" else "no_qualified_candidate"
        document = {
            "status": "not_performed",
            "reason": reason,
            "qualified_count": 0,
            "screen_sha256": screen_sha,
            "screen_file": _rel(OUT / "screen.json"),
            "conditions": list(CONDITIONS),
            "excluded_type": EXCLUDED_TYPE,
            "selection_rule": "ipsi_mean > contra_mean in all six conditions; rank by largest min normalized margin then type",
            "holdout_used_for_selection": False,
            "frozen_at": _now(),
        }
        _atomic_write_json(path, document)
        return document

    winner = screen["types"][0]
    if winner.get("rank") != 1:
        raise RuntimeError("internal error: first screened type is not rank 1")
    candidate_ids = {
        side: [cell["root_id"] for cell in winner["cells"] if cell["side"] == side]
        for side in SIDES
    }
    document = {
        "status": "frozen",
        "candidate_type": winner["type"],
        "candidate_ids": candidate_ids,
        "candidate_cell_count": {"left": winner["n_left"], "right": winner["n_right"]},
        "multicell": winner["multicell"],
        "single_pair": winner["single_pair"],
        "rank": 1,
        "qualified_count": screen["qualified_count"],
        "min_normalized_margin": winner["min_normalized_margin"],
        "condition_evidence": winner["conditions"],
        "screen_sha256": screen_sha,
        "screen_file": _rel(OUT / "screen.json"),
        "excluded_type": EXCLUDED_TYPE,
        "selection_rule": "ipsi_mean > contra_mean in all six conditions; rank by largest min normalized margin then type",
        "holdout_used_for_selection": False,
        "frozen_at": _now(),
    }
    if isinstance(existing, dict) and existing.get("status") == "frozen":
        same = (
            existing.get("candidate_type") == document["candidate_type"]
            and existing.get("candidate_ids") == document["candidate_ids"]
            and existing.get("screen_sha256") == document["screen_sha256"]
        )
        if same:
            # Keep the original frozen document byte-for-byte so the winner hash
            # used by already-completed flight trials cannot drift on a re-screen.
            return existing
        if flight_outputs:
            raise RuntimeError("refusing to change a frozen winner after flight outputs exist")
    _atomic_write_json(path, document)
    return document


def _winner_hash(document: dict[str, Any]) -> str:
    payload = {key: value for key, value in document.items() if key not in ("winner_sha256", "frozen_at")}
    return _sha256_json(payload)


def _write_flight_status(status: str, reason: str | None = None, winner: dict[str, Any] | None = None) -> dict[str, Any]:
    document = {
        "status": status,
        "reason": reason,
        "candidate_type": None if winner is None else winner.get("candidate_type"),
        "winner_sha256": None if winner is None else _winner_hash(winner),
        "trials_expected": len(FLIGHT_SEEDS) * len(SIDES),
        "flight_started": status in ("completed", "incomplete"),
        "updated_at": _now(),
        "summary": _rel(OUT / "flight-summary.json"),
    }
    _atomic_write_json(OUT / "flight-status.json", document)
    return document


# ---------------------------------------------------------------------------
# Screen command
# ---------------------------------------------------------------------------
def cmd_screen(args: argparse.Namespace) -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    started = _now()
    with Logger(OUT / "screen.log", mode="a") as log:
        log.write("screen start")
        manifest = _read_json(OUT / "screen-manifest.json")
        if not isinstance(manifest, dict) or not isinstance(manifest.get("conditions"), dict):
            manifest = {"version": 1, "conditions": {}}
        counts: dict[str, np.ndarray] = {}

        for condition in CONDITIONS:
            seed, side = _split_condition(condition)
            try:
                with Logger(_condition_log_path(condition), mode="w") as condition_log:
                    array, entry = _ensure_condition(seed, side, condition_log, force=bool(args.force))
                counts[condition] = array
                entry = dict(entry)
                entry.setdefault("seed", seed)
                entry.setdefault("odor_side", side)
                entry["status"] = entry.get("status", "accepted")
                entry["updated_at"] = _now()
                manifest["conditions"][condition] = entry
                log.write(f"{condition}: {entry['status']} total spikes={int(array.sum())}")
            except Exception as exc:  # noqa: BLE001 - record every input failure
                log.write(f"{condition}: ERROR {type(exc).__name__}: {exc}")
                manifest["conditions"][condition] = {
                    "seed": seed,
                    "odor_side": side,
                    "status": "error",
                    "error": f"{type(exc).__name__}: {exc}",
                    "updated_at": _now(),
                }
            manifest["updated_at"] = _now()
            _atomic_write_json(OUT / "screen-manifest.json", manifest)

        condition_status = {
            condition: manifest["conditions"].get(condition, {}).get("status")
            for condition in CONDITIONS
        }
        all_accepted = all(_status_accepted(status) for status in condition_status.values())
        if not all_accepted:
            screen = {
                "status": "failed_inputs",
                "started_at": started,
                "finished_at": _now(),
                "conditions": list(CONDITIONS),
                "condition_status": condition_status,
                "types_analyzed": 0,
                "qualified_count": 0,
                "winner_type": None,
                "types": [],
                "holdout_used_for_selection": False,
                "note": "At least one screening input was not accepted; no type was ranked and flight was not started.",
            }
            _atomic_write_json(OUT / "screen.json", screen)
            _write_csv(OUT / "screen.csv", ["type", "n_left", "n_right", "multicell", "single_pair",
                                            "min_normalized_margin", "qualified", "rank"], [])
            _atomic_write_text(OUT / "screen-types.jsonl", "")
            _freeze_winner(screen, _sha256_json(screen))
            _write_flight_status("not_performed", "screen_inputs_not_accepted")
            log.write("screen stopped: inputs not accepted; flight recorded not_performed")
            return 1

        ids, types, sides, super_class = _load_metadata()
        ordered, filter_info, qualified_count, winner = _screen_types(ids, types, sides, super_class, counts)
        counts_sha = {condition: _sha256_array(counts[condition]) for condition in CONDITIONS}
        winner_type = None if winner is None else winner["type"]
        selection = _selection_payload(counts_sha, ordered, winner_type, qualified_count)
        screen_sha = _sha256_json(selection)
        multicell_count = sum(1 for item in ordered if item["multicell"])
        single_pair_count = sum(1 for item in ordered if item["single_pair"])
        screen = {
            "status": "completed",
            "started_at": started,
            "finished_at": _now(),
            "conditions": list(CONDITIONS),
            "condition_status": condition_status,
            "counts_sha256": counts_sha,
            "normalized_margin_definition": "(ipsi_mean - contra_mean) / max(ipsi_mean + contra_mean, 1.0)",
            "rate_definition": "mean spike count per neuron on one anatomical side over the 200 x 10 ms (2 s) trial; Hz values divide by 2 s",
            "ranking_rule": "require ipsi_mean > contra_mean in all six conditions; rank qualified types by largest minimum normalized margin, then alphabetically by type",
            "path_length_filter": False,
            "holdout_used_for_selection": False,
            "excluded_type": EXCLUDED_TYPE,
            "cell_filter": filter_info,
            "types_analyzed": len(ordered),
            "multicell_type_count": multicell_count,
            "single_pair_type_count": single_pair_count,
            "qualified_count": qualified_count,
            "winner_type": winner_type,
            "winner_root_ids": None if winner is None else {
                side: [cell["root_id"] for cell in winner["cells"] if cell["side"] == side]
                for side in SIDES
            },
            "screen_sha256": screen_sha,
            "types": ordered,
        }
        _atomic_write_json(OUT / "screen.json", screen)
        fields, rows = _screen_csv_rows(ordered)
        _write_csv(OUT / "screen.csv", fields, rows)
        with (OUT / "screen-types.jsonl").open("w", encoding="utf-8") as handle:
            for item in ordered:
                handle.write(json.dumps(item, allow_nan=False) + "\n")
        frozen = _freeze_winner(screen, screen_sha)
        if frozen["status"] == "frozen":
            _write_flight_status("ready", "frozen_winner_ready", frozen)
            margin = frozen.get("min_normalized_margin")
            margin_text = "n/a" if margin is None else f"{float(margin):.6f}"
            log.write(
                f"screen completed: {len(ordered)} types, {qualified_count} qualified, "
                f"frozen winner={frozen['candidate_type']} "
                f"({frozen['candidate_cell_count']['left']}L/{frozen['candidate_cell_count']['right']}R) "
                f"min_margin={margin_text}"
            )
        else:
            _write_flight_status("not_performed", "no_qualified_candidate")
            log.write("screen completed: no type qualified; flight recorded not_performed")
        return 0


# ---------------------------------------------------------------------------
# Flight command
# ---------------------------------------------------------------------------
def _load_frozen_winner() -> dict[str, Any] | None:
    document = _read_json(OUT / "frozen-winner.json")
    if isinstance(document, dict) and document.get("status") == "frozen":
        return document
    return None


def _winner_indices(
    winner: dict[str, Any],
    ids: list[str],
    types: np.ndarray,
    sides: np.ndarray,
) -> dict[str, list[int]]:
    candidate_type = winner.get("candidate_type")
    if not isinstance(candidate_type, str) or not candidate_type:
        raise ValueError("frozen winner has no candidate_type")
    if candidate_type == EXCLUDED_TYPE:
        raise ValueError(f"frozen winner {EXCLUDED_TYPE} is excluded by the screen protocol")
    index = {root_id: i for i, root_id in enumerate(ids)}
    selected: dict[str, list[int]] = {}
    for side in SIDES:
        root_ids = winner.get("candidate_ids", {}).get(side)
        if not isinstance(root_ids, list) or not root_ids:
            raise ValueError(f"frozen winner has no {side} cells")
        selected[side] = []
        for root_id in root_ids:
            if root_id not in index:
                raise ValueError(f"winner cell {root_id} is absent from the connectome")
            i = index[root_id]
            if str(types[i]) != candidate_type or str(sides[i]) != side:
                raise ValueError(
                    f"winner cell {root_id} is {types[i]!r}/{sides[i]!r}, expected {candidate_type}/{side}"
                )
            selected[side].append(i)
    return selected


def _flight_frame(
    t: float,
    fly: Any,
    cmd: float,
    rates: list[float],
    left_counts: list[int],
    right_counts: list[int],
    dp: list[int],
    orn: list[int],
) -> dict[str, Any]:
    return {
        "t": float(t),
        "xyz": np.asarray(fly.pos(), dtype=float).reshape(-1).tolist(),
        "yaw": float(fly.yaw()),
        "cmd": float(cmd),
        "qpos": np.asarray(fly.data.qpos, dtype=float).reshape(-1).tolist(),
        "rates": [float(value) for value in rates],
        "counts": [
            float(sum(left_counts) / len(left_counts)),
            float(sum(right_counts) / len(right_counts)),
        ],
        "totals": [int(sum(left_counts)), int(sum(right_counts))],
        "n_cells": [len(left_counts), len(right_counts)],
        "spikes_left": [int(value) for value in left_counts],
        "spikes_right": [int(value) for value in right_counts],
        "dp": [int(value) for value in dp],
        "orn": [int(value) for value in orn],
    }


def _close_fly(fly: Any) -> None:
    """Release the Flybody environment between trials; cleanup errors are non-fatal."""
    owner = getattr(fly, "env", None)
    if owner is None:
        owner = getattr(fly, "_env", None)
    close = getattr(owner, "close", None)
    if not callable(close):
        return
    try:
        close()
    except Exception:  # noqa: BLE001 - cleanup must not mask the trial result
        pass


def _flight_metrics(frames: list[dict[str, Any]], side: str) -> dict[str, Any]:
    import dp1m_trial

    gap = dp1m_trial._gap_metrics(frames, side)
    t = np.asarray([frame["t"] for frame in frames], dtype=float)
    xyz = np.asarray([frame["xyz"] for frame in frames], dtype=float)
    yaw = np.asarray([frame["yaw"] for frame in frames], dtype=float)
    cmd = np.asarray([frame["cmd"] for frame in frames], dtype=float)
    yaw_unwrapped = np.unwrap(yaw)
    signed_yaw_change_deg = float(np.rad2deg(yaw_unwrapped[-1] - yaw_unwrapped[0]))
    integrated_cmd_deg = float(np.rad2deg(np.sum(cmd[1:] * np.diff(t))))
    lateral_axis = np.array([-math.sin(yaw[0]), math.cos(yaw[0]), 0.0])
    signed_lateral_displacement_m = float(np.dot(xyz[-1] - xyz[0], lateral_axis))
    totals = np.asarray([frame["totals"] for frame in frames[1:]], dtype=np.int64)
    return {
        "first_entry_side": gap["first_entry_side"],
        "first_entry_s": gap["first_entry_s"],
        "minimum_surface_gap_m": gap["minimum_surface_gap_m"],
        "result": gap["result"],
        "success": bool(gap["result"] == "correct_side_first"),
        "entry": bool(gap["first_entry_side"] is not None),
        "signed_yaw_change_deg": signed_yaw_change_deg,
        "integrated_cmd_deg": integrated_cmd_deg,
        "signed_lateral_displacement_m": signed_lateral_displacement_m,
        "candidate_total_spikes": [int(totals[:, 0].sum()), int(totals[:, 1].sum())],
        "gap": gap,
    }


def _run_flight_trial(
    seed: int,
    side: str,
    winner: dict[str, Any],
    ids: list[str],
    types: np.ndarray,
    sides: np.ndarray,
    log: Logger,
) -> dict[str, Any]:
    import banana_connectome as connectome
    import banana_guard as guard
    import dp1m_trial
    import flybody_wing
    import flywire783
    from antenna_steering import AntennaSteering

    selected = _winner_indices(winner, ids, types, sides)
    candidate_type = str(winner["candidate_type"])
    candidate_counts = {
        "left": len(selected["left"]),
        "right": len(selected["right"]),
    }

    np.random.seed(seed)
    brain = flywire783.Brain(str(ROOT), seed, orn_types=ORN_TYPES)
    start = guard.FRUIT + FLIGHT_START_OFFSET
    source = guard.FRUIT + dp1m_trial.FRUIT_OFFSETS[side]
    fly = flybody_wing.Fly(str(ROOT), start, FLIGHT_INITIAL_YAW)
    decoder = AntennaSteering()

    orn_l = np.concatenate(
        [brain.type_indices[name][brain.sides[brain.type_indices[name]] == "left"]
         for name in ORN_TYPES]
    )
    orn_r = np.concatenate(
        [brain.type_indices[name][brain.sides[brain.type_indices[name]] == "right"]
         for name in ORN_TYPES]
    )
    dp_l = brain.type_indices[dp1m_trial.DP_TYPE][brain.sides[brain.type_indices[dp1m_trial.DP_TYPE]] == "left"]
    dp_r = brain.type_indices[dp1m_trial.DP_TYPE][brain.sides[brain.type_indices[dp1m_trial.DP_TYPE]] == "right"]
    if dp_l.size != 1 or dp_r.size != 1:
        raise ValueError("expected one bilateral DP1m_adPN cell")

    log.write(f"start flight seed={seed} side={side} candidate={candidate_type}")
    log.write(
        f"  candidate cells L={candidate_counts['left']} R={candidate_counts['right']} "
        f"decoder=AntennaSteering tau={decoder.tau} gain={decoder.gain} limit={decoder.limit} "
        f"speed={dp1m_trial.SPEED} duration={dp1m_trial.DURATION}"
    )
    log.write(f"  robot=off forced_activation=false start={start.tolist()} source={source.tolist()}")

    started_at = _now()
    frames = [_flight_frame(0.0, fly, 0.0, [0.0, 0.0], [0] * candidate_counts["left"],
                            [0] * candidate_counts["right"], [0, 0], [0, 0])]
    ended_early = False
    total_steps = int(round(dp1m_trial.DURATION / dp1m_trial.DT))
    try:
        for step in range(total_steps):
            rates = connectome._firing_rates(
                np.asarray(fly.pos(), dtype=float), fly.yaw(), source, "upwind"
            )
            before = np.asarray(brain.monitor.count, dtype=np.int64).copy()
            brain.step(*rates, ms=BIN_MS)
            delta = np.asarray(brain.monitor.count, dtype=np.int64) - before
            left_counts = [int(delta[i]) for i in selected["left"]]
            right_counts = [int(delta[i]) for i in selected["right"]]
            cmd = float(np.asarray(decoder.step(left_counts, right_counts, 1.0, dp1m_trial.DT)).reshape(-1)[0])
            dp = [int(delta[dp_l[0]]), int(delta[dp_r[0]])]
            orn = [int(delta[orn_l].sum()), int(delta[orn_r].sum())]
            fly.advance(dp1m_trial.SPEED, cmd, dp1m_trial.DT)
            frames.append(_flight_frame(
                (step + 1) * dp1m_trial.DT, fly, cmd, rates, left_counts, right_counts, dp, orn
            ))
            if step % 10 == 9 or step == total_steps - 1:
                log.write(
                    f"  step {step + 1:3d} cmd={cmd:+.4f} yaw={math.degrees(fly.yaw()):+.2f} "
                    f"pos={np.round(np.asarray(fly.pos(), float), 4).tolist()} "
                    f"spikes L={sum(left_counts)} R={sum(right_counts)}"
                )
            if getattr(fly, "ended", False):
                ended_early = True
                log.write(f"  flight ended early at step {step + 1}")
                break
    finally:
        _close_fly(fly)
        brain = None
        gc.collect()

    metrics = _flight_metrics(frames, side)
    status = "completed" if len(frames) == STEPS + 1 and not ended_early else "failed_ended_early"
    payload = {
        "status": status,
        "experiment": "multiseed-dn-flight",
        "candidate_type": candidate_type,
        "candidate_ids": winner["candidate_ids"],
        "candidate_cell_count": candidate_counts,
        "seed": int(seed),
        "odor_side": side,
        "mode": "intact_odor_driven_closed_loop",
        "robot": "off",
        "forced_activation": False,
        "decoder": {
            "class": "AntennaSteering",
            "tau_s": float(decoder.tau),
            "gain": float(decoder.gain),
            "limit": float(decoder.limit),
            "input": "mean spike count per candidate neuron per 10 ms side",
        },
        "speed_m_s": float(dp1m_trial.SPEED),
        "duration_s": float(dp1m_trial.DURATION),
        "dt_s": float(dp1m_trial.DT),
        "geometry": {
            "fruit_center": [float(value) for value in guard.FRUIT],
            "fruit_offsets_m": {key: [float(value) for value in value] for key, value in dp1m_trial.FRUIT_OFFSETS.items()},
            "start_xyz_m": [float(value) for value in start],
            "source_xyz_m": [float(value) for value in source],
            "initial_yaw_rad": float(FLIGHT_INITIAL_YAW),
            "entry_gap_m": float(dp1m_trial.ENTRY_GAP_M),
        },
        "winner_sha256": _winner_hash(winner),
        "screen_sha256": winner.get("screen_sha256"),
        "started_at": started_at,
        "finished_at": _now(),
        "frames": frames,
        "fruit_gap": metrics["gap"],
        "metrics": {key: value for key, value in metrics.items() if key != "gap"},
    }
    payload["trial_sha256"] = _sha256_json(payload)
    out = OUT / "flight" / f"s{seed}-{side}.json"
    _atomic_write_json(out, payload)
    log.write(
        f"finished flight seed={seed} side={side}: status={status} result={metrics['result']} "
        f"first_side={metrics['first_entry_side']} signed_yaw_deg={metrics['signed_yaw_change_deg']:+.3f} "
        f"min_gaps={metrics['minimum_surface_gap_m']}"
    )
    return payload


def _trial_path(seed: int, side: str) -> Path:
    return OUT / "flight" / f"s{seed}-{side}.json"


def _trial_log_path(seed: int, side: str) -> Path:
    return OUT / "flight" / f"s{seed}-{side}.log"


def _video_path(seed: int, side: str) -> Path:
    return OUT / "video" / f"s{seed}-{side}.mp4"


def cmd_flight(args: argparse.Namespace) -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    winner = _load_frozen_winner()
    if winner is None:
        document = _read_json(OUT / "frozen-winner.json")
        reason = "no_frozen_winner"
        if isinstance(document, dict) and document.get("reason"):
            reason = str(document["reason"])
        _write_flight_status("not_performed", reason)
        print(json.dumps({"status": "not_performed", "reason": reason}, indent=2))
        return 0

    with Logger(OUT / "flight.log", mode="a") as log:
        ids, types, sides, _super_class = _load_metadata()
        _winner_indices(winner, ids, types, sides)  # validate before any slow trial
        winner_hash = _winner_hash(winner)
        log.write(
            f"flight start candidate={winner['candidate_type']} winner_sha256={winner_hash} "
            f"seeds={list(FLIGHT_SEEDS)} sides={list(SIDES)}"
        )
        failed = False
        for seed in FLIGHT_SEEDS:
            for side in SIDES:
                trial_path = _trial_path(seed, side)
                existing = _read_json(trial_path)
                if (
                    not args.force
                    and isinstance(existing, dict)
                    and existing.get("status") == "completed"
                    and existing.get("winner_sha256") == winner_hash
                    and existing.get("candidate_type") == winner["candidate_type"]
                    and len(existing.get("frames", [])) == STEPS + 1
                ):
                    log.write(f"resume: flight s{seed}-{side} already completed")
                    continue
                if isinstance(existing, dict) and existing.get("status") == "completed":
                    if existing.get("winner_sha256") != winner_hash:
                        raise RuntimeError(
                            f"refusing to overwrite completed s{seed}-{side} with a different frozen winner"
                        )
                try:
                    with Logger(_trial_log_path(seed, side), mode="w") as trial_log:
                        payload = _run_flight_trial(seed, side, winner, ids, types, sides, trial_log)
                    if payload["status"] != "completed":
                        failed = True
                except Exception as exc:  # noqa: BLE001 - record and continue the remaining trials
                    failed = True
                    log.write(f"flight s{seed}-{side}: ERROR {type(exc).__name__}: {exc}")
        summary = _write_flight_summary(winner, write_status=True)
        log.write(
            f"flight finished: status={summary['status']} "
            f"completed={summary['completed_trials']}/{summary['expected_trials']}"
        )
        return 1 if failed or summary["status"] != "completed" else 0


# ---------------------------------------------------------------------------
# Flight summary
# ---------------------------------------------------------------------------
def _trial_summary(seed: int, side: str, document: dict[str, Any]) -> dict[str, Any]:
    metrics = document.get("metrics", {})
    gap = document.get("fruit_gap", {})
    video = _video_path(seed, side)
    return {
        "seed": seed,
        "odor_side": side,
        "status": document.get("status"),
        "candidate_type": document.get("candidate_type"),
        "first_entry_side": metrics.get("first_entry_side"),
        "first_entry_s": metrics.get("first_entry_s"),
        "minimum_surface_gap_m": metrics.get("minimum_surface_gap_m"),
        "result": metrics.get("result"),
        "success": bool(metrics.get("success", False)),
        "entry": bool(metrics.get("entry", False)),
        "signed_yaw_change_deg": metrics.get("signed_yaw_change_deg"),
        "integrated_cmd_deg": metrics.get("integrated_cmd_deg"),
        "signed_lateral_displacement_m": metrics.get("signed_lateral_displacement_m"),
        "candidate_total_spikes": metrics.get("candidate_total_spikes"),
        "trial_sha256": document.get("trial_sha256"),
        "gap": gap,
        "json": _rel(_trial_path(seed, side)),
        "log": _rel(_trial_log_path(seed, side)),
        "video": _rel(video) if video.is_file() else None,
    }


def _write_flight_summary(winner: dict[str, Any] | None, write_status: bool) -> dict[str, Any]:
    expected = [(seed, side) for seed in FLIGHT_SEEDS for side in SIDES]
    winner_hash = None if winner is None else _winner_hash(winner)
    trials: list[dict[str, Any]] = []
    missing: list[str] = []
    invalid: list[str] = []

    for seed, side in expected:
        path = _trial_path(seed, side)
        document = _read_json(path)
        if not isinstance(document, dict):
            missing.append(f"s{seed}-{side}")
            continue
        if winner is not None:
            if document.get("winner_sha256") != winner_hash:
                invalid.append(f"s{seed}-{side}: winner hash mismatch")
                continue
            if document.get("candidate_type") != winner.get("candidate_type"):
                invalid.append(f"s{seed}-{side}: candidate type mismatch")
                continue
        if document.get("status") != "completed":
            invalid.append(f"s{seed}-{side}: status {document.get('status')!r}")
            continue
        if len(document.get("frames", [])) != STEPS + 1:
            invalid.append(f"s{seed}-{side}: frame count {len(document.get('frames', []))}")
            continue
        stored = document.get("trial_sha256")
        recomputed = _sha256_json({key: value for key, value in document.items() if key != "trial_sha256"})
        if stored != recomputed:
            invalid.append(f"s{seed}-{side}: trial hash mismatch")
            continue
        trials.append(_trial_summary(seed, side, document))

    complete = len(trials) == len(expected) and not missing and not invalid
    status = "completed" if complete else ("not_performed" if winner is None else "incomplete")
    successes = sum(1 for trial in trials if trial["success"])
    results = [trial["result"] for trial in trials]
    summary = {
        "status": status,
        "candidate_type": None if winner is None else winner.get("candidate_type"),
        "candidate_ids": None if winner is None else winner.get("candidate_ids"),
        "winner_sha256": winner_hash,
        "screen_sha256": None if winner is None else winner.get("screen_sha256"),
        "expected_trials": len(expected),
        "completed_trials": len(trials),
        "missing_trials": missing,
        "invalid_trials": invalid,
        "success_fraction": {
            "overall": (successes / len(expected)) if complete else None,
            "correct_side_first_count": successes if complete else None,
            "by_seed": (
                {str(seed): sum(1 for trial in trials if trial["seed"] == seed and trial["success"]) / len(SIDES)
                 for seed in FLIGHT_SEEDS} if complete else None
            ),
            "by_side": (
                {side: sum(1 for trial in trials if trial["odor_side"] == side and trial["success"]) / len(FLIGHT_SEEDS)
                 for side in SIDES} if complete else None
            ),
        },
        "result_counts": {
            "correct_side_first": results.count("correct_side_first"),
            "other_side_first": results.count("other_side_first"),
            "no_entry": results.count("no_entry"),
            "tie": results.count("tie"),
        },
        "trials": trials,
        "holdout_used_for_selection": False,
        "selection_changed_after_holdout": False,
        "notes": [
            "Flight seeds 53 and 67 were not used for candidate selection.",
            "The frozen winner was fixed before any seed-53/67 outcome was observed.",
            "The robot arm was off and no neuron was forced in any trial.",
        ],
        "updated_at": _now(),
    }
    _atomic_write_json(OUT / "flight-summary.json", summary)

    fields = [
        "seed", "odor_side", "status", "result", "success", "entry",
        "first_entry_side", "first_entry_left_s", "first_entry_right_s",
        "min_gap_left_m", "min_gap_right_m",
        "signed_yaw_change_deg", "integrated_cmd_deg", "signed_lateral_displacement_m",
        "candidate_spikes_left", "candidate_spikes_right",
        "trial_sha256",
        "json", "log", "video",
    ]
    rows = []
    for trial in trials:
        first = trial["first_entry_s"] or {}
        gaps = trial["minimum_surface_gap_m"] or {}
        spikes = trial["candidate_total_spikes"] or [None, None]
        rows.append({
            "seed": trial["seed"], "odor_side": trial["odor_side"], "status": trial["status"],
            "result": trial["result"], "success": trial["success"], "entry": trial["entry"],
            "first_entry_side": trial["first_entry_side"],
            "first_entry_left_s": first.get("left"), "first_entry_right_s": first.get("right"),
            "min_gap_left_m": gaps.get("left"), "min_gap_right_m": gaps.get("right"),
            "signed_yaw_change_deg": trial["signed_yaw_change_deg"],
            "integrated_cmd_deg": trial["integrated_cmd_deg"],
            "signed_lateral_displacement_m": trial["signed_lateral_displacement_m"],
            "candidate_spikes_left": spikes[0], "candidate_spikes_right": spikes[1],
            "trial_sha256": trial["trial_sha256"],
            "json": trial["json"], "log": trial["log"], "video": trial["video"],
        })
    _write_csv(OUT / "flight-summary.csv", fields, rows)

    if write_status:
        _write_flight_status(status, None if status == "completed" else "flight_incomplete", winner)
    return summary


def cmd_score(_args: argparse.Namespace) -> int:
    winner = _load_frozen_winner()
    summary = _write_flight_summary(winner, write_status=True)
    print(json.dumps({
        "status": summary["status"],
        "candidate_type": summary["candidate_type"],
        "completed_trials": summary["completed_trials"],
        "success_fraction": summary["success_fraction"],
        "summary": _rel(OUT / "flight-summary.json"),
    }, indent=2))
    return 0 if summary["status"] in ("completed", "not_performed") else 1


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------
_NVENC_AVAILABLE: bool | None = None


def _mujoco_gl_strings(fly: Any) -> tuple[dict[str, str | None], str | None]:
    """Read GL_VENDOR and GL_RENDERER from the fly renderer's live MuJoCo context."""
    info: dict[str, str | None] = {"GL_VENDOR": None, "GL_RENDERER": None}
    renderer = getattr(fly, "renderer", None)
    context = getattr(renderer, "_gl_context", None)
    if context is None:
        return info, "MuJoCo renderer has no OpenGL context"
    try:
        make_current = getattr(context, "make_current", None)
        if callable(make_current):
            make_current()
        from OpenGL import GL
        for name, enum in (("GL_VENDOR", GL.GL_VENDOR), ("GL_RENDERER", GL.GL_RENDERER)):
            raw = GL.glGetString(enum)
            if raw:
                info[name] = raw.decode("utf-8", "replace") if isinstance(raw, bytes) else str(raw)
    except Exception as exc:  # noqa: BLE001 - logging only; encoding fallback stays valid
        return info, f"{type(exc).__name__}: {exc}"
    return info, None


def _probe_nvenc(log: Logger) -> bool:
    """Probe the project's h264_nvenc settings once per process."""
    global _NVENC_AVAILABLE
    if _NVENC_AVAILABLE is not None:
        return _NVENC_AVAILABLE
    command = [
        "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
        "-f", "lavfi", "-i", "color=c=white:s=1440x900:r=25", "-frames:v", "1",
        "-c:v", "h264_nvenc", "-gpu", "0", "-preset", "p4", "-rc", "vbr",
        "-cq", "19", "-b:v", "0", "-pix_fmt", "yuv420p", "-f", "null", "-",
    ]
    detail = ""
    try:
        result = subprocess.run(command, capture_output=True, timeout=30)
        _NVENC_AVAILABLE = result.returncode == 0
        if not _NVENC_AVAILABLE:
            stderr = result.stderr.decode("utf-8", "replace").strip()
            detail = " | ".join(stderr.splitlines()[-2:]) if stderr else f"exit {result.returncode}"
    except (OSError, subprocess.SubprocessError) as exc:
        _NVENC_AVAILABLE = False
        detail = f"{type(exc).__name__}: {exc}"
    if _NVENC_AVAILABLE:
        log.write("encoder probe: h264_nvenc -gpu 0 passed on this machine")
    else:
        log.write(f"encoder probe: h264_nvenc -gpu 0 unavailable ({detail}); using portable libx264")
    return _NVENC_AVAILABLE


def _encoder_args(codec: str) -> list[str]:
    if codec == "h264_nvenc":
        return [
            "-c:v", "h264_nvenc", "-gpu", "0", "-preset", "p4",
            "-rc", "vbr", "-cq", "19", "-b:v", "0", "-pix_fmt", "yuv420p",
        ]
    return ["-c:v", "libx264", "-threads", "2", "-pix_fmt", "yuv420p", "-crf", "19"]


def _make_frame(raw: dict[str, Any], arrays: dict[str, Any], index: int, fly: Any, candidate_type: str) -> Any:
    import dp1m_movie as movie
    from PIL import Image, ImageDraw

    width, height = movie.W, movie.H
    background, panel, grid, ink, muted = movie.BG, movie.PANEL, movie.GRID, movie.INK, movie.MUTED
    blue, orange, green, purple = movie.BLUE, movie.ORANGE, movie.GREEN, movie.PURPLE
    fonts = movie.F
    image = Image.new("RGB", (width, height), background)
    draw = ImageDraw.Draw(image)
    side = str(raw.get("odor_side", raw.get("side", "?")))
    seed = raw.get("seed", "?")
    title = f"{candidate_type} 실험 기록 | {side} | seed {seed}"
    draw.text((24, 15), title, font=fonts[23], fill=ink)
    draw.text((width - 24, 22), "새 폐루프 시뮬레이션 기록  |  로봇 꺼짐", font=fonts[13], fill=muted, anchor="ra")
    draw.rounded_rectangle((22, 58, 1020, 650), radius=10, fill=panel, outline=grid, width=2)
    draw.rounded_rectangle((1035, 58, 1418, 385), radius=10, fill=panel, outline=grid, width=2)
    draw.text((40, 70), "XY 궤적과 실제 yaw (고정된 위쪽 시점)", font=fonts[15], fill=ink)
    xy = arrays["xyz"][:, :2]
    px, py, scale, box = movie.world_mapper(xy)
    for xx in np.linspace(box[0], box[2], 7):
        draw.line((xx, box[1], xx, box[3]), fill=grid)
    for yy in np.linspace(box[1], box[3], 7):
        draw.line((box[0], yy, box[2], yy), fill=grid)
    ox, oy = 950, 145
    draw.line((ox, oy, ox + 25, oy), fill=ink, width=2)
    draw.polygon([(ox + 25, oy), (ox + 18, oy - 4), (ox + 18, oy + 4)], fill=ink)
    draw.line((ox, oy, ox, oy - 25), fill=ink, width=2)
    draw.polygon([(ox, oy - 25), (ox - 4, oy - 18), (ox + 4, oy - 18)], fill=ink)
    draw.text((ox + 29, oy - 7), "+X", font=fonts[11], fill=ink)
    draw.text((ox + 4, oy - 39), "+Y", font=fonts[11], fill=ink)
    try:
        import banana_guard
        base = np.asarray(banana_guard._banana_pts(), float)[:, :2]
        odor = side
        for label, offset in (("L", -0.10), ("R", 0.10)):
            points = base + np.array([0.0, offset])
            highlighted = (odor.endswith("left") and label == "L") or (odor.endswith("right") and label == "R")
            color = orange if highlighted else (125, 145, 155)
            coords = [(px(x), py(y)) for x, y in points]
            halo = max(5, int(0.02 * scale))
            draw.line(coords, fill=(242, 220, 188) if highlighted else (220, 228, 228), width=halo, joint="curve")
            draw.line(coords, fill=color, width=4, joint="curve")
            if coords:
                draw.text((coords[len(coords) // 2][0] + 4, coords[len(coords) // 2][1] - 13),
                          f"과일 {label}" + (" · 향" if highlighted else ""), font=fonts[11], fill=color)
    except (ImportError, AttributeError):
        pass
    trail = [(px(x), py(y)) for x, y in xy[:index + 1]]
    if len(trail) > 1:
        draw.line(trail, fill=blue, width=4)
    point = xy[index]
    theta = arrays["yaw"][index]
    draw.line((px(point[0]), py(point[1]),
               px(point[0] + 0.018 * math.cos(theta)), py(point[1] + 0.018 * math.sin(theta))),
              fill=orange, width=5)
    draw.ellipse((px(point[0]) - 7, py(point[1]) - 7, px(point[0]) + 7, py(point[1]) + 7), fill=orange)
    start = xy[0]
    start_theta = arrays["yaw"][0]
    draw.line((px(start[0]), py(start[1]),
               px(start[0] + 0.023 * math.cos(start_theta)), py(start[1] + 0.023 * math.sin(start_theta))),
              fill=green, width=3)
    draw.text((px(start[0]) + 8, py(start[1]) + 6), "시작 방향", font=fonts[11], fill=green)
    draw.text((42, 620),
              f"t {arrays['t'][index]:.2f} s   위치 ({point[0]:+.3f}, {point[1]:+.3f}) m   "
              f"yaw {math.degrees(theta):+.1f}°   변화 {arrays['yaw_rel'][index]:+.1f}°",
              font=fonts[15], fill=ink)
    if fly is not None:
        image.paste(fly, (1049, 76))
    draw = ImageDraw.Draw(image)
    draw.text((1050, 61), "Flybody 실제 3D 포즈 (qpos)", font=fonts[15], fill=ink)
    draw.text((1050, 382), "색상 배경은 분할 마스크 합성", font=fonts[11], fill=muted)
    draw.rounded_rectangle((22, 668, 1418, 879), radius=10, fill=panel, outline=grid, width=2)
    draw.text((40, 679), f"좌우 누적 activity / spike counts · {candidate_type}", font=fonts[15], fill=ink)
    counts = arrays["counts"]
    dp = arrays["dp"]
    if index:
        cumulative = np.cumsum(counts[:index + 1, :2], axis=0)
        cumulative_dp = np.cumsum(dp[:index + 1], axis=0)
    else:
        cumulative = np.zeros((1, 2))
        cumulative_dp = np.zeros((1, 2))
    gx0, gx1, gy0, gy1 = 78, 1365, 716, 828
    max_value = max(1.0, float(cumulative.max()), float(cumulative_dp.max()))
    draw.rectangle((gx0, gy0, gx1, gy1), outline=grid)
    for tick in np.linspace(0, arrays["t"][-1] or 1, 6):
        xx = gx0 + tick / (arrays["t"][-1] or 1) * (gx1 - gx0)
        draw.line((xx, gy0, xx, gy1), fill=grid)
        draw.text((xx, gy1 + 5), f"{tick:.1f}", font=fonts[11], fill=muted, anchor="ma")
    for values, color, dashed in ((cumulative[:, 0], blue, False), (cumulative[:, 1], blue, True),
                                  (cumulative_dp[:, 0], purple, False), (cumulative_dp[:, 1], purple, True)):
        coords = []
        for k, value in enumerate(values):
            idx = min(k, index)
            xx = gx0 + arrays["t"][idx] / (arrays["t"][-1] or 1) * (gx1 - gx0)
            yy = gy1 - value / max_value * (gy1 - gy0 - 8)
            coords.append((xx, yy))
        if len(coords) > 1:
            if dashed:
                for q in range(len(coords) - 1):
                    if q % 3:
                        continue
                    draw.line((coords[q], coords[q + 1]), fill=color, width=2)
            else:
                draw.line(coords, fill=color, width=3)
    n_left = int(raw.get("candidate_cell_count", {}).get("left", 0))
    n_right = int(raw.get("candidate_cell_count", {}).get("right", 0))
    draw.text((80, 845),
              f"{candidate_type} L {cumulative[-1, 0]:.1f} / R {cumulative[-1, 1]:.1f} "
              f"({n_left}L/{n_right}R)",
              font=fonts[11], fill=blue)
    draw.text((560, 845),
              f"DP1m adPN L {cumulative_dp[-1, 0]:.0f} / R {cumulative_dp[-1, 1]:.0f}",
              font=fonts[13], fill=purple)
    draw.text((980, 845), f"시각 {arrays['t'][index]:.2f} s  |  yaw {math.degrees(theta):+.1f}°",
              font=fonts[11], fill=orange)
    entry = raw.get("fruit_gap")
    if isinstance(entry, dict):
        times = entry.get("first_entry_s")
        result = entry.get("result", "미기록")
        threshold = float(entry.get("entry_threshold_m", 0.02))
        gaps = entry.get("minimum_surface_gap_m", {})
        found = ([(float(t), s) for s, t in times.items() if t is not None]
                 if isinstance(times, dict)
                 else ([(float(times), str(entry.get("first_entry_side") or "?"))] if times is not None else []))
        found.sort()
        if found and arrays["t"][index] >= found[0][0]:
            status = f"목표 구역 진입 {found[0][0]:.2f}s · {found[0][1]} · {result}"
        elif found:
            status = f"목표 구역 진입 예정 {found[0][0]:.2f}s · 경계 {threshold * 100:.0f} cm"
        else:
            status = (
                f"목표 구역 미진입 · 최소 간격 L {float(gaps.get('left', float('nan'))) * 100:.1f} / "
                f"R {float(gaps.get('right', float('nan'))) * 100:.1f} cm · {result}"
            )
    else:
        status = "목표 구역 진입: 이 기록에는 fruit_gap 정보 없음"
    draw.text((760, 865), status, font=fonts[11], fill=muted)
    return image


def _render_one(trial_path: Path, output: Path, candidate_type: str, log: Logger) -> None:
    global _NVENC_AVAILABLE
    import dp1m_movie as movie
    from PIL import Image, ImageDraw

    raw, arrays = movie.load(trial_path)
    if raw.get("candidate_type") != candidate_type:
        raise ValueError(f"{trial_path.name}: candidate_type does not match frozen winner")
    if len(arrays["t"]) != STEPS + 1:
        raise ValueError(f"{trial_path.name}: expected {STEPS + 1} frames")
    qpos0 = next((value for value in arrays["qpos"] if value is not None), None)
    fly = movie.FlyRenderer(qpos0, arrays["yaw"][0]) if qpos0 is not None else None
    try:
        gl_info, gl_error = _mujoco_gl_strings(fly)
        log.write(
            f"render {trial_path.name}: GL_VENDOR={gl_info['GL_VENDOR'] or 'unavailable'} "
            f"GL_RENDERER={gl_info['GL_RENDERER'] or 'unavailable'}"
        )
        if gl_error:
            log.write(f"  GL context probe unavailable: {gl_error}")
        vendor = gl_info["GL_VENDOR"]
        if fly is not None and vendor and "nvidia" not in vendor.lower():
            log.write("  warning: MuJoCo OpenGL context is not an NVIDIA renderer; it is never used for encoding")
        use_nvenc = _probe_nvenc(log)
        codecs = ["h264_nvenc", "libx264"] if use_nvenc else ["libx264"]
        last_error: Exception | None = None
        for position, codec in enumerate(codecs):
            log.write(
                f"encoding {_rel(output)} with {codec}"
                + (" (CPU fallback)" if codec == "libx264" and use_nvenc else "")
            )
            command = [
                "ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                "-s", f"{movie.W}x{movie.H}", "-r", str(movie.FPS), "-i", "-",
                *_encoder_args(codec), str(output),
            ]
            output.parent.mkdir(parents=True, exist_ok=True)
            process = subprocess.Popen(command, stdin=subprocess.PIPE)
            returncode = None
            try:
                for index in range(len(arrays["t"])):
                    qpos = arrays["qpos"][index]
                    inset = fly.render(qpos, arrays["yaw"][index]) if fly and qpos is not None else None
                    frame = _make_frame(raw, arrays, index, inset, candidate_type)
                    if fly and qpos is not None:
                        top = fly.render(qpos, arrays["yaw"][index], topdown=True)
                        xy = arrays["xyz"][:, :2]
                        px, py, _scale, _box = movie.world_mapper(xy)
                        point = xy[index]
                        top = top.resize((170, 132), Image.Resampling.LANCZOS)
                        frame.paste(top, (int(px(point[0]) - 85), int(py(point[1]) - 66)))
                        ImageDraw.Draw(frame).text(
                            (40, 92), "실제 qpos 파리의 위쪽 시점 (이동·자세 동기화)", font=movie.F[11], fill=movie.MUTED
                        )
                    process.stdin.write(frame.tobytes())
                process.stdin.close()
                returncode = process.wait()
            except Exception:
                if process.poll() is None:
                    raise
                returncode = process.wait()
            finally:
                if process.poll() is None:
                    process.kill()
                    process.wait()
            if not returncode:
                log.write(f"rendered {_rel(output)} ({len(arrays['t'])} frames, {movie.FPS} fps, encoder={codec})")
                return
            last_error = RuntimeError(f"ffmpeg {codec} failed ({returncode}) for {output}")
            log.write(f"render {trial_path.name}: {last_error}")
            if codec == "h264_nvenc" and position + 1 < len(codecs):
                _NVENC_AVAILABLE = False
                output.unlink(missing_ok=True)
                continue
        raise last_error or RuntimeError(f"ffmpeg failed for {output}")
    finally:
        if fly is not None:
            fly.close()


def cmd_render(args: argparse.Namespace) -> int:
    winner = _load_frozen_winner()
    if winner is None:
        document = {
            "status": "not_performed",
            "reason": "no_frozen_winner",
            "videos": [],
            "updated_at": _now(),
        }
        _atomic_write_json(OUT / "render-status.json", document)
        print(json.dumps(document, indent=2))
        return 0
    candidate_type = str(winner["candidate_type"])
    OUT.mkdir(parents=True, exist_ok=True)
    rendered: list[dict[str, Any]] = []
    missing: list[str] = []
    failed: list[str] = []
    with Logger(OUT / "render.log", mode="a") as log:
        for seed in FLIGHT_SEEDS:
            for side in SIDES:
                trial = _read_json(_trial_path(seed, side))
                if not isinstance(trial, dict) or trial.get("status") != "completed":
                    missing.append(f"s{seed}-{side}")
                    continue
                output = _video_path(seed, side)
                if output.is_file() and not args.force:
                    log.write(f"resume: video {_rel(output)} already exists")
                    rendered.append({"trial": _rel(_trial_path(seed, side)), "video": _rel(output), "status": "existing"})
                    continue
                try:
                    _render_one(_trial_path(seed, side), output, candidate_type, log)
                    rendered.append({"trial": _rel(_trial_path(seed, side)), "video": _rel(output), "status": "rendered"})
                except Exception as exc:  # noqa: BLE001 - report every failed render
                    failed.append(f"s{seed}-{side}: {type(exc).__name__}: {exc}")
                    log.write(f"render s{seed}-{side}: ERROR {type(exc).__name__}: {exc}")
    status = "completed" if len(rendered) == len(FLIGHT_SEEDS) * len(SIDES) and not failed else "incomplete"
    document = {
        "status": status,
        "candidate_type": candidate_type,
        "winner_sha256": _winner_hash(winner),
        "videos": rendered,
        "missing_trials": missing,
        "failed_renders": failed,
        "updated_at": _now(),
    }
    _atomic_write_json(OUT / "render-status.json", document)
    # Refresh the trial summary so rendered video paths appear without a separate score run.
    try:
        _write_flight_summary(winner, write_status=False)
    except Exception as exc:  # noqa: BLE001 - render results stay valid even if the summary refresh fails
        print(f"warning: could not refresh flight summary: {type(exc).__name__}: {exc}")
    print(json.dumps(document, indent=2))
    return 0 if status == "completed" else 1


# ---------------------------------------------------------------------------
# Status command
# ---------------------------------------------------------------------------
def cmd_status(_args: argparse.Namespace) -> int:
    manifest = _read_json(OUT / "screen-manifest.json")
    screen = _read_json(OUT / "screen.json")
    frozen = _read_json(OUT / "frozen-winner.json")
    summary = _read_json(OUT / "flight-summary.json")
    render = _read_json(OUT / "render-status.json")
    document = {
        "screen": None if not isinstance(screen, dict) else {
            "status": screen.get("status"),
            "types_analyzed": screen.get("types_analyzed"),
            "qualified_count": screen.get("qualified_count"),
            "winner_type": screen.get("winner_type"),
            "screen_sha256": screen.get("screen_sha256"),
        },
        "condition_status": (
            None if not isinstance(manifest, dict)
            else {key: value.get("status") for key, value in manifest.get("conditions", {}).items()}
        ),
        "frozen_winner": None if not isinstance(frozen, dict) else {
            "status": frozen.get("status"),
            "candidate_type": frozen.get("candidate_type"),
            "candidate_cell_count": frozen.get("candidate_cell_count"),
            "min_normalized_margin": frozen.get("min_normalized_margin"),
            "winner_sha256": _winner_hash(frozen) if frozen.get("status") == "frozen" else None,
        },
        "flight": None if not isinstance(summary, dict) else {
            "status": summary.get("status"),
            "completed_trials": summary.get("completed_trials"),
            "success_fraction": summary.get("success_fraction"),
        },
        "render": None if not isinstance(render, dict) else {
            "status": render.get("status"),
            "video_count": len(render.get("videos", [])),
        },
    }
    print(json.dumps(document, indent=2, allow_nan=False))
    return 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    screen = subparsers.add_parser(
        "screen",
        help="replay archived screen inputs, rank descending types and freeze the winner",
    )
    screen.add_argument("--force", action="store_true", help="recompute even when verified outputs already exist")
    screen.set_defaults(func=cmd_screen)

    flight = subparsers.add_parser(
        "flight",
        help="run the four fresh seed-53/67 closed-loop Flybody trials (requires a frozen winner)",
    )
    flight.add_argument("--force", action="store_true", help="rerun trials even when completed outputs already exist")
    flight.set_defaults(func=cmd_flight)

    render = subparsers.add_parser(
        "render",
        help="render one light-background video per completed flight trial",
    )
    render.add_argument("--force", action="store_true", help="re-render videos that already exist")
    render.set_defaults(func=cmd_render)

    score = subparsers.add_parser(
        "score",
        help="summarize first side, signed yaw, minimum gaps and success fractions",
    )
    score.set_defaults(func=cmd_score)

    status = subparsers.add_parser("status", help="print the current screen/flight/render status")
    status.set_defaults(func=cmd_status)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
