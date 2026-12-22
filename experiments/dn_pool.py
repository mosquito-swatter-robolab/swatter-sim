"""Freeze and run the pre-registered bilateral descending-neuron pool experiment.

The module has no simulation side effects when imported.  Freeze reads only the
archived screen inputs; run performs actual closed-loop trials only when invoked.
"""
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import math
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT / "experiments"
OUT = ROOT / "reports" / "dn-pool"
SCREEN_DIR = ROOT / "reports" / "multiseed-dn"
SCREEN_SEEDS = (19, 31, 43)
TRIAL_SEEDS = (79, 97)
SIDES = ("left", "right")
CONDITIONS = ("ORN", "DN_pool")
SCREEN_KEYS = tuple(f"s{s}-{side}" for s in SCREEN_SEEDS for side in SIDES)
EXPECTED_ORDER = ("DNa01", "DNde005", "DNb09", "DNg31", "DNge041")
ORN_TYPES = ("ORN_DM1", "ORN_DM4", "ORN_DP1m", "ORN_DM2", "ORN_VA2", "ORN_VM2")
DP_TYPE = "DP1m_adPN"
BIN_MS = 10

if str(EXPERIMENTS) not in sys.path:
    sys.path.insert(0, str(EXPERIMENTS))


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _sha_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sha_json(value: Any) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _sha_array(value: Any) -> str:
    import numpy as np

    array = np.ascontiguousarray(value)
    digest = hashlib.sha256()
    digest.update(str(array.dtype).encode("ascii"))
    digest.update(str(array.shape).encode("ascii"))
    digest.update(array.tobytes())
    return digest.hexdigest()


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _metadata() -> tuple[list[str], list[str], list[str], list[str]]:
    import pandas as pd

    ids = pd.read_csv(ROOT / "reports" / "Drosophila_brain_model-main" / "Completeness_783.csv",
                      index_col=0).index.astype(str).tolist()
    type_frame = pd.read_csv(ROOT / "reports" / "codex783-types.csv.gz", dtype=str).set_index("root_id")
    side_frame = pd.read_csv(ROOT / "reports" / "codex783-sides.csv.gz", dtype=str).set_index("root_id")
    types = type_frame["primary_type"].reindex(ids).fillna("").astype(str).tolist()
    sides = side_frame["side"].reindex(ids).fillna("").astype(str).tolist()
    classes = side_frame["super_class"].reindex(ids).fillna("").astype(str).tolist()
    return ids, types, sides, classes


def _freeze() -> dict[str, Any]:
    """Recompute candidate statistics from accepted raw count snapshots."""
    import numpy as np

    screen_json_path = SCREEN_DIR / "screen.json"
    screen_csv_path = SCREEN_DIR / "screen.csv"
    manifest_path = SCREEN_DIR / "screen-manifest.json"
    screen = _read_json(screen_json_path)
    screen_csv_sha = _sha_file(screen_csv_path)
    screen_json_sha = _sha_file(screen_json_path)
    source_manifest = _read_json(manifest_path)
    if screen.get("status") != "completed" or source_manifest.get("version") != 1:
        raise ValueError("multiseed screen and manifest must be completed version 1 inputs")
    if screen.get("conditions") != list(SCREEN_KEYS):
        raise ValueError("screen condition order/content does not match the registered six conditions")
    screen_selection = {
        "conditions": screen["conditions"],
        "counts_sha256": screen.get("counts_sha256"),
        "types": screen.get("types"),
        "winner_type": screen.get("winner_type"),
        "qualified_count": screen.get("qualified_count"),
    }
    if _sha_json(screen_selection) != screen.get("screen_sha256"):
        raise ValueError("screen.json internal selection hash mismatch")

    ids, types, sides, super_classes = _metadata()
    if len(ids) != 138639:
        raise ValueError(f"expected 138639 connectome cells, found {len(ids)}")
    id_to_index = {root_id: i for i, root_id in enumerate(ids)}
    eligible_indices: dict[str, dict[str, list[int]]] = {}
    for index, (name, side, super_class) in enumerate(zip(types, sides, super_classes)):
        if name and side in SIDES and super_class == "descending":
            eligible_indices.setdefault(name, {"left": [], "right": []})[side].append(index)

    counts: dict[str, np.ndarray] = {}
    input_hashes: dict[str, str] = {}
    input_evidence: dict[str, Any] = {}
    for key in SCREEN_KEYS:
        record = source_manifest.get("conditions", {}).get(key)
        if not isinstance(record, dict) or record.get("status") not in ("accepted", "verified"):
            raise ValueError(f"screen input {key} is not accepted/verified")
        path = ROOT / record.get("counts_file", "")
        if not path.is_file():
            raise FileNotFoundError(path)
        file_digest = _sha_file(path)
        if file_digest != record.get("counts_file_sha256", file_digest):
            raise ValueError(f"counts archive hash mismatch against screen-manifest.json for {key}")
        with np.load(path) as archive:
            count_key = next((k for k in archive.files if "count" in k.lower()), archive.files[0])
            vector = np.asarray(archive[count_key])
        if vector.shape != (len(ids),) or not np.issubdtype(vector.dtype, np.integer):
            raise ValueError(f"{key} must contain an integer count vector of length {len(ids)}")
        digest = _sha_array(vector)
        if digest != screen.get("counts_sha256", {}).get(key):
            raise ValueError(f"counts hash mismatch against screen.json for {key}")
        if digest != record.get("counts_content_sha256"):
            raise ValueError(f"counts hash mismatch against screen-manifest.json for {key}")
        counts[key] = vector.astype(np.int64, copy=False)
        input_hashes[key] = digest
        input_evidence[key] = {
            "path": str(path.relative_to(ROOT)).replace("\\", "/"),
            "sha256": digest,
            "array_sha256": digest,
            "archive_sha256": file_digest,
            "kind": record.get("kind"),
            "status": record.get("status"),
            "source_trial": record.get("source_trial"),
            "source_trial_sha256": record.get("source_trial_sha256"),
        }

    # screen.json/csv are also checked against actual annotations and count sums.
    screen_types = {item["type"]: item for item in screen.get("types", [])}
    with screen_csv_path.open("r", newline="", encoding="utf-8") as handle:
        csv_rows = {row["type"]: row for row in csv.DictReader(handle)}
    if set(screen_types) != set(csv_rows):
        raise ValueError("screen.json and screen.csv contain different type sets")
    for name, entry in screen_types.items():
        ann = eligible_indices.get(name, {"left": [], "right": []})
        if len(ann["left"]) != entry.get("n_left") or len(ann["right"]) != entry.get("n_right"):
            raise ValueError(f"screen annotation counts disagree with current metadata for {name}")
        for cell in entry.get("cells", []):
            rid = str(cell.get("root_id"))
            index = id_to_index.get(rid)
            if index is None or types[index] != name or sides[index] != cell.get("side") or super_classes[index] != "descending":
                raise ValueError(f"screen cell ID {rid} does not validate as {name}/{cell.get('side')}/descending")
            for key in SCREEN_KEYS:
                actual = int(counts[key][index])
                if actual != int(cell.get("spike_counts", {}).get(key, -1)):
                    raise ValueError(f"screen.json spike count mismatch for {name}/{rid}/{key}")
        for key in SCREEN_KEYS:
            left_n, right_n = len(ann["left"]), len(ann["right"])
            left_mean = float(counts[key][ann["left"]].mean()) if left_n else 0.0
            right_mean = float(counts[key][ann["right"]].mean()) if right_n else 0.0
            condition = entry.get("conditions", {}).get(key, {})
            odor_side = key.rsplit("-", 1)[1]
            ipsi_mean = left_mean if odor_side == "left" else right_mean
            contra_mean = right_mean if odor_side == "left" else left_mean
            if not math.isclose(ipsi_mean, float(condition.get("ipsi_mean_spikes_per_neuron", math.nan)), rel_tol=0, abs_tol=1e-12):
                raise ValueError(f"screen.json aggregate mismatch for {name}/{key}")
            if not math.isclose(contra_mean, float(condition.get("contra_mean_spikes_per_neuron", math.nan)), rel_tol=0, abs_tol=1e-12):
                raise ValueError(f"screen.json contralateral aggregate mismatch for {name}/{key}")
            row = csv_rows[name]
            for column, expected_value in ((f"{key}_ipsi_mean", ipsi_mean),
                                           (f"{key}_contra_mean", contra_mean),
                                           (f"{key}_margin", float(condition.get("normalized_margin")))):
                if not math.isclose(float(row[column]), expected_value, rel_tol=0, abs_tol=1e-12):
                    raise ValueError(f"screen.csv {column} mismatch for {name}/{key}")

    results: list[dict[str, Any]] = []
    for name, side_indices in eligible_indices.items():
        if not side_indices["left"] or not side_indices["right"]:
            continue
        per_condition: dict[str, Any] = {}
        d_by_seed: dict[int, dict[str, float]] = {seed: {} for seed in SCREEN_SEEDS}
        qualifies_by_activity = True
        for key in SCREEN_KEYS:
            left = float(counts[key][side_indices["left"]].mean())
            right = float(counts[key][side_indices["right"]].mean())
            denominator = left + right
            d = (left - right) / denominator if denominator > 0 else 0.0
            seed_text, odor_side = key.split("-")
            d_by_seed[int(seed_text[1:])][odor_side] = d
            activity_sum = left + right
            qualifies_by_activity &= activity_sum >= 10.0
            per_condition[key] = {
                "left_mean_spikes": left,
                "right_mean_spikes": right,
                "left_right_signed_margin": d,
                "mean_spike_sum": activity_sum,
            }
        deltas = {str(seed): d_by_seed[seed]["left"] - d_by_seed[seed]["right"] for seed in SCREEN_SEEDS}
        values = list(deltas.values())
        cells = {side: [ids[i] for i in side_indices[side]] for side in SIDES}
        results.append({
            "type": name,
            "ids": cells,
            "per_condition": per_condition,
            "d_left_odor_minus_d_right_odor_by_seed": deltas,
            "worst_seed_delta": min(values),
            "mean_delta": sum(values) / len(values),
            "activity_qualified": bool(qualifies_by_activity),
        })

    ranked = sorted((item for item in results if item["activity_qualified"]),
                    key=lambda item: (-item["worst_seed_delta"], -item["mean_delta"], item["type"]))
    order = [item["type"] for item in ranked[:5]]
    if tuple(order) != EXPECTED_ORDER:
        raise ValueError(f"recomputed top-five changed: expected {EXPECTED_ORDER}, got {tuple(order)}")
    selection = [next(item for item in ranked if item["type"] == name) for name in order]
    scales: dict[str, float] = {}
    for item in selection:
        scale = sum(item["per_condition"][key]["mean_spike_sum"] for key in SCREEN_KEYS) / len(SCREEN_KEYS)
        if not math.isfinite(scale) or scale <= 0:
            raise ValueError(f"invalid normalization scale for {item['type']}: {scale}")
        scales[item["type"]] = scale
    selection_payload: dict[str, Any] = {
        "status": "frozen",
        "experiment": "dn-pool-cider-approach",
        "frozen_at": _now(),
        "selection_rule": {
            "eligibility": "annotated descending primary types with at least one cell on each side",
            "activity": "left and right per-cell mean spike counts sum to >= 10 in each of six conditions",
            "d": "(left_mean - right_mean) / (left_mean + right_mean), or 0 when denominator is 0",
            "delta": "d(left-odor) - d(right-odor)",
            "sort": "worst seed delta descending, mean seed delta descending, type ascending",
            "scale": "mean over six conditions of left and right per-cell mean spike counts summed",
            "pool": "sum of five types' separately normalized left and right per-cell means",
        },
        "candidate_order": order,
        "candidate_ids": {item["type"]: item["ids"] for item in selection},
        "scales": scales,
        "candidates": selection,
        "ranked_activity_candidates": ranked,
        "input_files": {
            "screen_json": {"path": str(screen_json_path.relative_to(ROOT)).replace("\\", "/"), "sha256": screen_json_sha},
            "screen_csv": {"path": str(screen_csv_path.relative_to(ROOT)).replace("\\", "/"), "sha256": screen_csv_sha},
            "screen_manifest": {"path": str(manifest_path.relative_to(ROOT)).replace("\\", "/"), "sha256": _sha_file(manifest_path)},
            "condition_counts": input_evidence,
            "metadata": {
                "completeness": _sha_file(ROOT / "reports" / "Drosophila_brain_model-main" / "Completeness_783.csv"),
                "types": _sha_file(ROOT / "reports" / "codex783-types.csv.gz"),
                "sides": _sha_file(ROOT / "reports" / "codex783-sides.csv.gz"),
            },
        },
        "selection_sha256": None,
    }
    selection_payload["selection_sha256"] = _sha_json({k: v for k, v in selection_payload.items() if k != "selection_sha256"})
    selection_payload["manifest_sha256"] = _sha_json(selection_payload)
    path = OUT / "frozen-selection.json"
    if path.exists():
        prior = _read_json(path)
        stable_fields = ("selection_rule", "candidate_order", "candidate_ids", "scales", "candidates",
                         "ranked_activity_candidates", "input_files")
        if any(prior.get(field) != selection_payload.get(field) for field in stable_fields):
            raise RuntimeError("an existing frozen selection differs; create a new experiment output directory to preserve it")
        print(json.dumps({"status": "already_frozen", "path": str(path.relative_to(ROOT)),
                          "candidate_order": prior["candidate_order"], "manifest_sha256": prior["manifest_sha256"]}, indent=2))
        return prior
    _write_json(path, selection_payload)
    print(json.dumps({"status": "frozen", "path": str(path.relative_to(ROOT)), "candidate_order": order,
                      "selection_sha256": selection_payload["selection_sha256"], "scales": scales}, indent=2))
    return selection_payload


class TrialLog:
    _open_handles: dict[str, Any] = {}

    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.handle = path.open("a", encoding="utf-8")
        self._open_handles[str(path.resolve())] = self.handle

    def write(self, message: str) -> None:
        line = f"[{_now()}] {message}"
        print(line, flush=True)
        self.handle.write(line + "\n")
        self.handle.flush()

    def close(self) -> None:
        if not self.handle.closed:
            self.handle.close()
        self._open_handles.pop(str(self.path.resolve()), None)

    @classmethod
    def close_path(cls, path: Path) -> None:
        handle = cls._open_handles.pop(str(path.resolve()), None)
        if handle is not None and not handle.closed:
            handle.close()


def _close_fly(fly: Any) -> None:
    owner = getattr(fly, "env", getattr(fly, "_env", None))
    close = getattr(owner, "close", None)
    if callable(close):
        try:
            close()
        except Exception:
            pass


def _read_frozen() -> dict[str, Any]:
    frozen = _read_json(OUT / "frozen-selection.json")
    if frozen.get("status") != "frozen" or tuple(frozen.get("candidate_order", ())) != EXPECTED_ORDER:
        raise ValueError("missing or unexpected frozen candidate selection; run freeze first")
    expected = _sha_json({k: v for k, v in frozen.items() if k != "manifest_sha256"})
    if frozen.get("manifest_sha256") != expected:
        raise ValueError("frozen selection manifest hash mismatch")
    return frozen


def _run_trial(seed: int, side: str, condition: str, frozen: dict[str, Any], run_id: str) -> dict[str, Any]:
    import numpy as np
    import banana_connectome as connectome
    import banana_guard as guard
    import dp1m_trial
    import flybody_wing
    import flywire783
    from antenna_steering import AntennaSteering
    from multiseed_dn import _flight_frame

    run_dir = OUT / "trials" / run_id / condition
    log = TrialLog(OUT / "logs" / run_id / condition / f"s{seed}-{side}.log")
    out = run_dir / f"s{seed}-{side}.json"
    log.write(f"starting condition={condition} seed={seed} odor={side} run_id={run_id}")
    np.random.seed(seed)
    brain = flywire783.Brain(str(ROOT), seed, orn_types=ORN_TYPES)
    start = guard.FRUIT + np.array([0.18, 0.0, 0.0])
    source = guard.FRUIT + dp1m_trial.FRUIT_OFFSETS[side]
    fly = flybody_wing.Fly(str(ROOT), start, math.pi)
    decoder = AntennaSteering()
    type_indices: dict[str, dict[str, np.ndarray]] = {}
    ids, _types, _sides, _classes = _metadata()
    id_to_index = {root_id: i for i, root_id in enumerate(ids)}
    for name in frozen["candidate_order"]:
        type_indices[name] = {}
        for anatomical_side in SIDES:
            ids = frozen["candidate_ids"][name][anatomical_side]
            indices = np.asarray([id_to_index[rid] for rid in ids], dtype=int)
            if indices.size == 0:
                raise ValueError(f"frozen candidate {name} has no {anatomical_side} cells")
            type_indices[name][anatomical_side] = indices
    orn_l = np.concatenate([brain.type_indices[name][brain.sides[brain.type_indices[name]] == "left"] for name in ORN_TYPES])
    orn_r = np.concatenate([brain.type_indices[name][brain.sides[brain.type_indices[name]] == "right"] for name in ORN_TYPES])
    dp_l = brain.type_indices[DP_TYPE][brain.sides[brain.type_indices[DP_TYPE]] == "left"]
    dp_r = brain.type_indices[DP_TYPE][brain.sides[brain.type_indices[DP_TYPE]] == "right"]
    if dp_l.size != 1 or dp_r.size != 1:
        raise ValueError("expected one bilateral DP1m_adPN cell")
    candidate_counts = {name: {anatomical_side: len(type_indices[name][anatomical_side]) for anatomical_side in SIDES}
                        for name in frozen["candidate_order"]}
    initial_qpos = np.asarray(fly.data.qpos, dtype=float).reshape(-1).tolist()
    zero_dn = {name: {"left": [0] * candidate_counts[name]["left"], "right": [0] * candidate_counts[name]["right"]}
               for name in frozen["candidate_order"]}
    first = _flight_frame(0.0, fly, 0.0, [0.0, 0.0], [0] * len(orn_l), [0] * len(orn_r), [0, 0], [0, 0])
    first.update({"orn_counts": [0.0, 0.0], "orn_totals": [0, 0], "orn_spikes_left": [0] * len(orn_l),
                  "orn_spikes_right": [0] * len(orn_r), "dn_spikes": zero_dn,
                  "dn_type_means": {name: [0.0, 0.0] for name in frozen["candidate_order"]},
                  "dn_type_scaled": {name: [0.0, 0.0] for name in frozen["candidate_order"]},
                  "decoder_input": [0.0, 0.0]})
    frames = [first]
    started_at = _now()
    ended_early = False
    log.write(f"decoder={condition}; tau={decoder.tau} gain={decoder.gain} limit={decoder.limit}; pool={frozen['candidate_order']}")
    try:
        for step in range(int(round(dp1m_trial.DURATION / dp1m_trial.DT))):
            rates = connectome._firing_rates(np.asarray(fly.pos(), dtype=float), fly.yaw(), source, "upwind")
            before = np.asarray(brain.monitor.count, dtype=np.int64).copy()
            brain.step(*rates, ms=BIN_MS)
            delta = np.asarray(brain.monitor.count, dtype=np.int64) - before
            ol = [int(delta[i]) for i in orn_l]
            or_ = [int(delta[i]) for i in orn_r]
            type_spikes: dict[str, dict[str, list[int]]] = {}
            type_means: dict[str, list[float]] = {}
            type_scaled: dict[str, list[float]] = {}
            scaled_sides = [0.0, 0.0]
            for name in frozen["candidate_order"]:
                left = [int(delta[i]) for i in type_indices[name]["left"]]
                right = [int(delta[i]) for i in type_indices[name]["right"]]
                means = [sum(left) / len(left), sum(right) / len(right)]
                scaled = [means[0] / float(frozen["scales"][name]), means[1] / float(frozen["scales"][name])]
                type_spikes[name] = {"left": left, "right": right}
                type_means[name] = means
                type_scaled[name] = scaled
                scaled_sides[0] += scaled[0]
                scaled_sides[1] += scaled[1]
            pooled = scaled_sides
            decoder_input = [sum(ol) / len(ol), sum(or_) / len(or_)] if condition == "ORN" else pooled
            cmd = float(np.asarray(decoder.step([decoder_input[0]], [decoder_input[1]], 1.0, dp1m_trial.DT)).reshape(-1)[0])
            dp = [int(delta[dp_l[0]]), int(delta[dp_r[0]])]
            fly.advance(dp1m_trial.SPEED, cmd, dp1m_trial.DT)
            frame = _flight_frame((step + 1) * dp1m_trial.DT, fly, cmd, rates, ol, or_, dp, [sum(ol), sum(or_)])
            frame.update({"orn_counts": [sum(ol) / len(ol), sum(or_) / len(or_)], "orn_totals": [sum(ol), sum(or_)],
                          "orn_spikes_left": ol, "orn_spikes_right": or_, "dn_spikes": type_spikes,
                          "dn_type_means": type_means, "dn_type_scaled": type_scaled, "decoder_input": decoder_input})
            frames.append(frame)
            if (step + 1) % 20 == 0 or step == 0 or step == int(round(dp1m_trial.DURATION / dp1m_trial.DT)) - 1:
                log.write(f"step={step+1}/200 cmd={cmd:+.5f} input={decoder_input} yaw={fly.yaw():+.5f} xyz={np.round(fly.pos(), 4).tolist()}")
            if getattr(fly, "ended", False):
                ended_early = True
                break
    finally:
        _close_fly(fly)
        brain = None
        gc.collect()
    status = "completed" if len(frames) == 201 and not ended_early else "failed_ended_early"
    payload = {
        "status": status, "experiment": "dn-pool-cider-approach", "condition": condition,
        "condition_label": "six-ORN direct input" if condition == "ORN" else "five-type normalized DN pool",
        "seed": seed, "side": side, "odor_side": side, "run_id": run_id,
        "mode": "intact_odor_driven_closed_loop", "robot": "off", "forced_activation": False,
        "candidate_order": frozen["candidate_order"], "candidate_ids": frozen["candidate_ids"],
        "scales": frozen["scales"], "candidate_cell_count": candidate_counts,
        "frozen_manifest_sha256": frozen["manifest_sha256"], "selection_sha256": frozen["selection_sha256"],
        "decoder": {"class": "AntennaSteering", "tau_s": decoder.tau, "gain": decoder.gain, "limit": decoder.limit,
                    "input": "mean of actual six-ORN per-cell means" if condition == "ORN" else "sum of five type-specific side means normalized by frozen six-condition scales"},
        "speed_m_s": float(dp1m_trial.SPEED), "duration_s": float(dp1m_trial.DURATION), "dt_s": float(dp1m_trial.DT),
        "initial_qpos": initial_qpos,
        "geometry": {"fruit_center": [float(v) for v in guard.FRUIT],
                     "fruit_offsets_m": {k: [float(v) for v in v] for k, v in dp1m_trial.FRUIT_OFFSETS.items()},
                     "start_xyz_m": [float(v) for v in start], "source_xyz_m": [float(v) for v in source],
                     "initial_yaw_rad": math.pi, "entry_gap_m": float(dp1m_trial.ENTRY_GAP_M)},
        "source_sha256": {name: _sha_file(EXPERIMENTS / name) for name in
                          ("dn_pool.py", "multiseed_dn.py", "antenna_steering.py", "banana_connectome.py", "banana_guard.py",
                           "dp1m_trial.py", "flybody_wing.py", "flywire783.py")},
        "started_at": started_at, "finished_at": _now(), "frames": frames,
    }
    _write_json(out, payload)
    log.write(f"finished status={status} frames={len(frames)} output={out.relative_to(ROOT)}")
    log.close()
    return payload


def _run(args: argparse.Namespace) -> int:
    frozen = _read_frozen()
    run_id = args.run_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    if not run_id or any(ch not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_" for ch in run_id):
        raise ValueError("--run-id may contain only letters, digits, hyphen and underscore")
    conditions = list(dict.fromkeys(args.condition or CONDITIONS))
    seeds = list(dict.fromkeys(args.seed or TRIAL_SEEDS))
    sides = list(dict.fromkeys(args.side or SIDES))
    requested = [(condition, seed, side) for condition in conditions for seed in seeds for side in sides]
    collisions = []
    for condition, seed, side in requested:
        filename = f"s{seed}-{side}"
        for path in (OUT / "trials" / run_id / condition / f"{filename}.json",
                     OUT / "logs" / run_id / condition / f"{filename}.log"):
            if path.exists():
                collisions.append(path)
    if collisions:
        raise FileExistsError(f"run_id {run_id!r} already has trial outputs; choose a unique --run-id")
    failed = False
    for condition in conditions:
        for seed in seeds:
            for side in sides:
                log_path = OUT / "logs" / run_id / condition / f"s{seed}-{side}.log"
                out = OUT / "trials" / run_id / condition / f"s{seed}-{side}.json"
                try:
                    payload = _run_trial(seed, side, condition, frozen, run_id)
                    failed |= payload.get("status") != "completed"
                except Exception as exc:
                    message = f"{type(exc).__name__}: {exc}"
                    TrialLog.close_path(log_path)
                    _write_json(out, {"status": "error", "experiment": "dn-pool-cider-approach", "condition": condition,
                                      "seed": seed, "side": side, "odor_side": side, "run_id": run_id,
                                      "frozen_manifest_sha256": frozen.get("manifest_sha256"), "error": message,
                                      "finished_at": _now()})
                    log_path.parent.mkdir(parents=True, exist_ok=True)
                    with log_path.open("a", encoding="utf-8") as handle:
                        handle.write(f"[{_now()}] ERROR {message}\n")
                    print(f"ERROR {condition} s{seed}-{side}: {message}", file=sys.stderr)
                    failed = True
    print(f"run_id={run_id}")
    return 1 if failed else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    freeze = subparsers.add_parser("freeze", help="validate archived screen data, recompute ranks and freeze pool")
    freeze.set_defaults(func=lambda _args: (_freeze() and 0))
    run = subparsers.add_parser("run", help="run one selected condition/trial or all eight trials sequentially")
    run.add_argument("--seed", type=int, choices=TRIAL_SEEDS, action="append", help="default: both untouched holdout seeds")
    run.add_argument("--side", choices=SIDES, action="append", help="default: both odor sides")
    run.add_argument("--condition", choices=CONDITIONS, action="append", help="default: ORN and DN_pool controls")
    run.add_argument("--run-id", help="output grouping ID; defaults to a unique UTC timestamp")
    run.set_defaults(func=_run)
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
