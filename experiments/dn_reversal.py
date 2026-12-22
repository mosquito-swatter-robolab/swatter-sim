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
OUT = ROOT / "reports" / "dn-reversal"
SCREEN_DIR = ROOT / "reports" / "multiseed-dn"
SCREEN_SEEDS = (19, 31, 43)
TRIAL_SEEDS = (107, 131)
SIDES = ("left", "right")
CONDITIONS = ("ORN", "DN_reversal")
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
    """Select a five-type bilateral pool by exhaustive bounded-memory search."""
    import itertools
    import numpy as np

    prior_path = ROOT / "reports" / "dn-pool" / "frozen-selection.json"
    prior = _read_json(prior_path)
    candidates = prior.get("ranked_activity_candidates", [])
    if len(candidates) != 72:
        raise ValueError(f"expected 72 frozen eligible source types, got {len(candidates)}")
    conditions = tuple(SCREEN_KEYS)
    names = [str(x["type"]) for x in candidates]
    if len(set(names)) != 72:
        raise ValueError("source candidate types must be unique")
    ids = {x["type"]: x["ids"] for x in candidates}
    # Require and retain the per-cell L/R means already frozen in the old record.
    raw = np.empty((len(conditions), len(names), 2), dtype=np.longdouble)
    scales = np.empty(len(names), dtype=np.longdouble)
    for j, item in enumerate(candidates):
        for ci, condition in enumerate(conditions):
            rec = item.get("per_condition", {}).get(condition)
            if not isinstance(rec, dict):
                raise ValueError(f"missing frozen values for {item['type']}/{condition}")
            raw[ci, j, 0] = np.longdouble(rec["left_mean_spikes"])
            raw[ci, j, 1] = np.longdouble(rec["right_mean_spikes"])
        scales[j] = np.mean(np.sum(raw[:, j, :], axis=1), dtype=np.longdouble)
        if not np.isfinite(scales[j]) or scales[j] <= 0:
            raise ValueError(f"invalid scale for {item['type']}")
    scaled = raw / scales[None, :, None]
    combo_total = math.comb(len(names), 5)
    qualified: list[tuple[float, float, tuple[str, ...], tuple[int, ...], list[float]]] = []
    tested = 0
    combos = itertools.combinations(range(len(names)), 5)
    batch_size = 100_000
    while True:
        batch = list(itertools.islice(combos, batch_size))
        if not batch:
            break
        ci = np.asarray(batch, dtype=np.int16)
        sums = scaled[:, ci, :].sum(axis=2, dtype=np.longdouble)  # conditions x batch x side
        # Positive margins are decided by signed numerator comparisons, not a
        # rounded ratio; this prevents zero/tiny values from passing by cancellation.
        odor_left = np.asarray([c.endswith("-left") for c in conditions])[:, None]
        ipsi = np.where(odor_left, sums[:, :, 0], sums[:, :, 1])
        contra = np.where(odor_left, sums[:, :, 1], sums[:, :, 0])
        denom = ipsi + contra
        qualifies = np.all((ipsi > contra) & (denom > 0), axis=0)
        margins = (ipsi - contra) / np.where(denom > 0, denom, 1)
        mins = np.min(margins, axis=0)
        means = np.mean(margins, axis=0, dtype=np.longdouble)
        for k in np.flatnonzero(qualifies):
            idx = tuple(int(v) for v in ci[k])
            type_tuple = tuple(sorted(names[v] for v in idx))
            qualified.append((mins[k], means[k], type_tuple, idx, [float(x) for x in margins[:, k]]))
        tested += len(batch)
    if tested != combo_total:
        raise AssertionError(f"combination search incomplete: {tested}/{combo_total}")
    if not qualified:
        raise ValueError("no five-type combination has six strictly positive normalized margins")
    qualified.sort(key=lambda x: (-x[0], -x[1], x[2]))
    best_min, best_mean, best_types, best_idx, margin_values = qualified[0]
    # Reconstruct records in deterministic alphabetical candidate order.
    selected = [next(x for x in candidates if x["type"] == n) for n in best_types]
    selected_scales = {x["type"]: float(scales[names.index(x["type"])]) for x in selected}
    selected_ids = {x["type"]: ids[x["type"]] for x in selected}
    sums = scaled[:, [names.index(n) for n in best_types], :].sum(axis=1, dtype=np.longdouble)
    training = {}
    for ci, key in enumerate(conditions):
        left, right = sums[ci]
        odor_side = key.rsplit("-", 1)[1]
        ipsi, contra = (left, right) if odor_side == "left" else (right, left)
        margin = (ipsi - contra) / (ipsi + contra)
        if not margin > 0:
            raise AssertionError(f"independent reversal assertion failed for {key}")
        training[key] = {"summed_normalized_left": float(left), "summed_normalized_right": float(right),
                         "ipsilateral_margin": float(margin)}
    source_hash = _sha_file(prior_path)
    payload = {
        "status": "frozen", "experiment": "dn-reversal-cider-approach", "frozen_at": _now(),
        "selection_rule": {"source": "72 ranked_activity_candidates from prior dn-pool frozen selection",
            "scale": "per type: mean over six conditions of left_mean_spikes + right_mean_spikes",
            "margin": "odor-side summed normalized output minus contralateral output, divided by their sum",
            "qualification": "strictly positive signed ipsilateral margin in all six conditions",
            "ranking": "maximum minimum of six margins, then maximum mean of six margins, then alphabetical sorted type tuple",
            "search": "all 5-combinations, vectorized in bounded batches of 100000"},
        "candidate_order": list(best_types), "candidate_ids": selected_ids, "scales": selected_scales,
        "training_conditions": training, "minimum_margin": float(best_min), "mean_margin": float(best_mean),
        "qualified_count": len(qualified), "tested_count": tested, "combination_count": combo_total,
        "input_files": {"prior_frozen_selection": {"path": str(prior_path.relative_to(ROOT)).replace("\\", "/"),
            "file_sha256": source_hash, "selection_sha256": prior.get("selection_sha256"),
            "manifest_sha256": prior.get("manifest_sha256")}},
        "selection_sha256": None, "manifest_sha256": None}
    payload["selection_sha256"] = _sha_json({k: v for k, v in payload.items() if k not in ("selection_sha256", "manifest_sha256")})
    payload["manifest_sha256"] = _sha_json({k: v for k, v in payload.items() if k != "manifest_sha256"})
    path = OUT / "frozen-selection.json"
    if path.exists():
        old = _read_json(path)
        stable = ("status", "experiment", "selection_rule", "candidate_order", "candidate_ids", "scales",
                  "training_conditions", "minimum_margin", "mean_margin", "qualified_count", "tested_count",
                  "combination_count", "input_files")
        if any(old.get(field) != payload.get(field) for field in stable):
            raise RuntimeError(f"existing reversal freeze differs: {path}; preserving it")
        print(json.dumps({"status": "already_frozen", "path": str(path.relative_to(ROOT)),
                          "candidate_order": old["candidate_order"], "manifest_sha256": old["manifest_sha256"]}, indent=2))
        return old
    _write_json(path, payload)
    print(json.dumps({"status": "frozen", "path": str(path.relative_to(ROOT)),
        "candidate_order": best_types, "tested_count": tested, "qualified_count": len(qualified),
        "minimum_margin": float(best_min), "mean_margin": float(best_mean), "scales": selected_scales,
        "manifest_sha256": payload["manifest_sha256"]}, indent=2))
    return payload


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
    if frozen.get("status") != "frozen" or len(frozen.get("candidate_order", ())) != 5:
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
        "status": status, "experiment": "dn-reversal-cider-approach", "condition": condition,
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
                          ("dn_reversal.py", "multiseed_dn.py", "antenna_steering.py", "banana_connectome.py", "banana_guard.py",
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
                    _write_json(out, {"status": "error", "experiment": "dn-reversal-cider-approach", "condition": condition,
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
    run.add_argument("--seed", type=int, choices=(107, 131), action="append", help="default: both untouched holdout seeds")
    run.add_argument("--side", choices=SIDES, action="append", help="default: both odor sides")
    run.add_argument("--condition", choices=CONDITIONS, action="append", help="default: ORN and DN_reversal controls")
    run.add_argument("--run-id", help="output grouping ID; defaults to a unique UTC timestamp")
    run.set_defaults(func=_run)
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
