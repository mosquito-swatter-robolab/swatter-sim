"""Paired ORN-versus-DN steering pilot runner (no import-time simulation)."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports" / "orn-dn-paired"
if str(ROOT / "experiments") not in sys.path:
    sys.path.insert(0, str(ROOT / "experiments"))

SEEDS = (53, 67)
SIDES = ("left", "right")
ORN_TYPES = ("ORN_DM1", "ORN_DM4", "ORN_DP1m", "ORN_DM2", "ORN_VA2", "ORN_VM2")
ORN_LABEL = "+".join(ORN_TYPES)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _close(fly: Any) -> None:
    owner = getattr(fly, "env", getattr(fly, "_env", None))
    close = getattr(owner, "close", None)
    if callable(close):
        try:
            close()
        except Exception:
            pass


class _TrialLog:
    def __init__(self, path: Path) -> None:
        self.handle = path.open("a", encoding="utf-8")

    def write(self, message: str) -> None:
        line = f"[{datetime.now(timezone.utc).isoformat(timespec='seconds')}] {message}"
        print(line, flush=True)
        self.handle.write(line + "\n")
        self.handle.flush()

    def close(self) -> None:
        self.handle.close()


def _run(seed: int, side: str, force: bool) -> dict[str, Any]:
    import banana_connectome as connectome
    import banana_guard as guard
    import dp1m_trial
    import flybody_wing
    import flywire783
    from antenna_steering import AntennaSteering
    from multiseed_dn import _flight_frame, _read_json

    log_path = REPORTS / f"orn-s{seed}-{side}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log = _TrialLog(log_path)
    log.write(f"starting ORN trial seed={seed} side={side}; condition={ORN_LABEL}")

    out = REPORTS / f"orn-s{seed}-{side}.json"
    if out.is_file() and not force:
        prior = json.loads(out.read_text(encoding="utf-8"))
        if prior.get("status") == "completed":
            print(f"resume: {out.relative_to(ROOT)} exists")
            return prior

    np.random.seed(seed)
    brain = flywire783.Brain(str(ROOT), seed, orn_types=ORN_TYPES)
    start = guard.FRUIT + np.array([0.18, 0.0, 0.0])
    source = guard.FRUIT + dp1m_trial.FRUIT_OFFSETS[side]
    fly = flybody_wing.Fly(str(ROOT), start, math.pi)
    decoder = AntennaSteering()
    dp_l = brain.type_indices[dp1m_trial.DP_TYPE][brain.sides[brain.type_indices[dp1m_trial.DP_TYPE]] == "left"]
    dp_r = brain.type_indices[dp1m_trial.DP_TYPE][brain.sides[brain.type_indices[dp1m_trial.DP_TYPE]] == "right"]
    if dp_l.size != 1 or dp_r.size != 1:
        raise ValueError("expected one bilateral DP1m_adPN cell")
    orn_l = np.concatenate([brain.type_indices[n][brain.sides[brain.type_indices[n]] == "left"] for n in ORN_TYPES])
    orn_r = np.concatenate([brain.type_indices[n][brain.sides[brain.type_indices[n]] == "right"] for n in ORN_TYPES])
    n_l, n_r = len(orn_l), len(orn_r)
    frozen = _read_json(ROOT / "reports" / "multiseed-dn" / "frozen-winner.json")
    if not isinstance(frozen, dict) or frozen.get("status") != "frozen":
        raise ValueError("missing frozen multiseed-dn winner metadata")
    if frozen.get("candidate_type") != "DNpe002":
        raise ValueError(f"frozen candidate is {frozen.get('candidate_type')!r}, expected DNpe002")
    dn_ids = frozen.get("candidate_ids", {})
    if not isinstance(dn_ids, dict) or len(dn_ids.get("left", [])) != 1 or len(dn_ids.get("right", [])) != 1:
        raise ValueError("frozen winner must identify one DNpe002 cell on each side")
    # Brain population ordering follows Completeness_783.csv, as in flywire783.Brain.
    import pandas as pd
    connectome_dir = ROOT / "reports" / "Drosophila_brain_model-main"
    ids = pd.read_csv(connectome_dir / "Completeness_783.csv", index_col=0).index.astype(str).tolist()
    id_index = {root_id: i for i, root_id in enumerate(ids)}
    sides_by_id = {root_id: str(brain.sides[i]) for i, root_id in enumerate(ids)}
    types_by_id = pd.read_csv(ROOT / "reports" / "codex783-types.csv.gz", dtype=str).set_index("root_id")["primary_type"].fillna("").astype(str).to_dict()
    dn_indices = {}
    for current in SIDES:
        rid = str(dn_ids[current][0])
        if rid not in id_index or types_by_id.get(rid) != "DNpe002" or sides_by_id[rid] != current:
            raise ValueError(f"frozen DN id {rid} does not validate as DNpe002/{current}")
        dn_indices[current] = id_index[rid]
    initial_qpos = np.asarray(fly.data.qpos, dtype=float).copy().tolist()
    frames = [_flight_frame(0.0, fly, 0.0, [0.0, 0.0], [0] * n_l, [0] * n_r, [0, 0], [0, 0])]
    frames[0].update({"orn_counts": [0.0, 0.0], "orn_totals": [0, 0], "orn_spikes_left": [0] * n_l,
                      "orn_spikes_right": [0] * n_r, "dn_spikes_left": [0], "dn_spikes_right": [0],
                      "dn_counts": [0.0, 0.0], "dn_ids": [str(dn_ids["left"][0]), str(dn_ids["right"][0])],
                      "dp": [0, 0], "decoder_input": [0.0, 0.0]})
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    log.write(f"decoder=ORN per-cell means tau={decoder.tau} gain={decoder.gain} limit={decoder.limit}; DNpe002 ids={dn_ids}")
    ended_early = False
    try:
        for step in range(int(round(dp1m_trial.DURATION / dp1m_trial.DT))):
            rates = connectome._firing_rates(np.asarray(fly.pos(), dtype=float), fly.yaw(), source, "upwind")
            before = np.asarray(brain.monitor.count, dtype=np.int64).copy()
            brain.step(*rates, ms=10)
            delta = np.asarray(brain.monitor.count, dtype=np.int64) - before
            ol = [int(delta[i]) for i in orn_l]
            or_ = [int(delta[i]) for i in orn_r]
            dl, dr = int(delta[dn_indices["left"]]), int(delta[dn_indices["right"]])
            dp_left, dp_right = int(delta[dp_l[0]]), int(delta[dp_r[0]])
            input_l, input_r = sum(ol) / n_l, sum(or_) / n_r
            cmd = float(np.asarray(decoder.step(ol, or_, 1.0, dp1m_trial.DT)).reshape(-1)[0])
            fly.advance(dp1m_trial.SPEED, cmd, dp1m_trial.DT)
            dn_frame = _flight_frame((step + 1) * dp1m_trial.DT, fly, cmd, rates, ol, or_, [dp_left, dp_right], [sum(ol), sum(or_)])
            # Shared renderer contract: counts/spikes_left/right remain actual ORN cells;
            # DN observations have their own explicitly named fields.
            dn_frame.update({"orn_counts": [input_l, input_r], "orn_totals": [sum(ol), sum(or_)],
                             "orn_spikes_left": ol, "orn_spikes_right": or_,
                             "dn_counts": [float(dl), float(dr)], "dn_spikes_left": [dl], "dn_spikes_right": [dr],
                             "dn_ids": [str(dn_ids["left"][0]), str(dn_ids["right"][0])],
                             "decoder_input": [input_l, input_r]})
            frames.append(dn_frame)
            if (step + 1) % 20 == 0 or step == 0 or step == int(round(dp1m_trial.DURATION / dp1m_trial.DT)) - 1:
                log.write(f"step {step + 1}/200 cmd={cmd:+.5f} rates={list(map(float, rates))} ORNmean={[input_l, input_r]} DNpe002={[dl, dr]} yaw={fly.yaw():+.5f} xyz={np.round(fly.pos(), 4).tolist()}")
            if getattr(fly, "ended", False):
                ended_early = True
                break
    finally:
        _close(fly)
        brain = None
        gc.collect()

    payload = {
        "status": "completed" if len(frames) == 201 and not ended_early else "failed_ended_early",
        "experiment": "orn-dn-paired-pilot", "condition": "ORN", "condition_label": ORN_LABEL,
        "orn_types": list(ORN_TYPES), "seed": seed, "side": side, "odor_side": side,
        "mode": "intact_odor_driven_closed_loop", "robot": "off", "forced_activation": False,
        "decoder": {"class": "AntennaSteering", "tau_s": decoder.tau, "gain": decoder.gain,
                    "limit": decoder.limit, "input": "actual per-cell mean spike count, six ORN types, each side, 10ms"},
        "speed_m_s": dp1m_trial.SPEED, "duration_s": dp1m_trial.DURATION, "dt_s": dp1m_trial.DT,
        "initial_qpos": initial_qpos,
        "dnpe002_ids": {key: str(value[0]) for key, value in dn_ids.items()},
        "geometry": {"fruit_center": guard.FRUIT.tolist(), "fruit_offsets_m": {k: v.tolist() for k, v in dp1m_trial.FRUIT_OFFSETS.items()},
                     "start_xyz_m": start.tolist(), "source_xyz_m": source.tolist(), "initial_yaw_rad": math.pi,
                     "entry_gap_m": dp1m_trial.ENTRY_GAP_M},
        "source_sha256": {"runner": _sha(Path(__file__)), "multiseed_dn": _sha(ROOT / "experiments" / "multiseed_dn.py"),
                           "antenna_steering": _sha(ROOT / "experiments" / "antenna_steering.py"),
                           "flywire783": _sha(ROOT / "experiments" / "flywire783.py"),
                           "flybody_wing": _sha(ROOT / "experiments" / "flybody_wing.py"),
                           "dp1m_trial": _sha(ROOT / "experiments" / "dp1m_trial.py")},
        "started_at": started, "finished_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "frames": frames,
    }
    _write(out, payload)
    log.write(f"finished status={payload['status']} frames={len(frames)} output={out.relative_to(ROOT)}")
    log.close()
    print(f"{payload['status']}: {out.relative_to(ROOT)} ({len(frames)} frames)")
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=SEEDS, action="append", help="default: both paired seeds")
    parser.add_argument("--side", choices=SIDES, action="append", help="default: both odor sides")
    parser.add_argument("--force", action="store_true", help="replace completed ORN trial files")
    args = parser.parse_args(argv)
    failed = False
    for seed in args.seed or SEEDS:
        for side in args.side or SIDES:
            try:
                failed |= _run(seed, side, args.force).get("status") != "completed"
            except Exception as exc:  # log an invalid trial record rather than silently omit it
                _write(REPORTS / f"orn-s{seed}-{side}.json", {"status": "error", "condition": "ORN", "condition_label": ORN_LABEL,
                    "seed": seed, "side": side, "error": f"{type(exc).__name__}: {exc}",
                    "finished_at": datetime.now(timezone.utc).isoformat(timespec="seconds")})
                print(f"ERROR s{seed}-{side}: {type(exc).__name__}: {exc}", file=sys.stderr)
                log_path = REPORTS / f"orn-s{seed}-{side}.log"
                with log_path.open("a", encoding="utf-8") as handle:
                    handle.write(f"[{datetime.now(timezone.utc).isoformat(timespec='seconds')}] ERROR {type(exc).__name__}: {exc}\n")
                failed = True
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
