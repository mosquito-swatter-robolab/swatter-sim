"""Run one frozen-candidate, 30 degree tuning flight in one process.

The legacy flight implementation is reused without source edits. This wrapper
only changes the decoder gain, forward command speed, frozen manifest provider,
and output directory for this process.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments"
for _path in (ROOT, EXP):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

OUT_ROOT = ROOT / "reports/dn30-tuning"
STAGE_SEEDS = {"train": (331, 337), "heldout": (347, 349)}
CONDITIONS = {"train": ("left", "right"), "heldout": ("left", "right", "blank")}
SETTINGS = {
    "G": {"gain": 7.0, "speed_m_s": 0.10},
    "S": {"gain": 3.5, "speed_m_s": 0.06},
    "base": {"gain": 3.5, "speed_m_s": 0.10},
}


def _canonical_digest(value: dict[str, Any]) -> str:
    body = {key: item for key, item in value.items() if key != "selection_sha256"}
    raw = json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(raw).hexdigest()


def _load_frozen() -> dict[str, Any]:
    import dp1m30_flight

    return dp1m30_flight.load_frozen()


def _load_setting_lock() -> str:
    """Read independently locked tuning selection before held-out activation."""
    selection_path = OUT_ROOT / "selection.json"
    lock_path = OUT_ROOT / "selection.sha256"
    if not selection_path.is_file() or not lock_path.is_file():
        raise RuntimeError("held-out trials require frozen selection.json and selection.sha256")
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    digest = _canonical_digest(selection)
    locked = lock_path.read_text(encoding="ascii").strip().split()[0].lower()
    if len(locked) != 64 or any(ch not in "0123456789abcdef" for ch in locked):
        raise RuntimeError("tuning selection lock is not a SHA-256 hex digest")
    if digest != locked or selection.get("selection_sha256") != digest:
        raise RuntimeError("tuning selection digest mismatch; held-out trials are prohibited")
    if selection.get("status") != "frozen" or selection.get("selected_setting") not in SETTINGS:
        raise RuntimeError("tuning selection is not frozen or has an invalid selected_setting")
    return str(selection["selected_setting"])


def run_trial(stage: str, setting: str, seed: int, condition: str) -> dict[str, Any]:
    if stage not in STAGE_SEEDS or setting not in SETTINGS:
        raise ValueError("unknown stage or tuning setting")
    if seed not in STAGE_SEEDS[stage] or condition not in CONDITIONS[stage]:
        raise ValueError(f"{seed}/{condition} is not permitted in {stage}")
    if stage == "heldout":
        selected = _load_setting_lock()
        if setting != selected:
            raise RuntimeError(f"held-out trials are locked to {selected}, not {setting}")

    frozen = _load_frozen()
    import antenna_steering
    import near_field_validation as legacy

    config = SETTINGS[setting]
    tau, limit = 0.10, 1.5
    out_dir = OUT_ROOT / stage / setting
    trial_dir = out_dir / "angle30"
    label = f"s{seed}-{condition}-r1"
    output_json, output_log = trial_dir / f"{label}.json", trial_dir / f"{label}.log"
    if output_json.exists() or output_log.exists():
        raise RuntimeError(f"refusing to overwrite existing tuning trial: {output_json}")

    base_class = antenna_steering.AntennaSteering

    class TunedAntennaSteering(base_class):
        def __init__(self, tau: float = 0.10, gain: float = 3.5, limit: float = 1.5):
            super().__init__(tau=tau, gain=config["gain"], limit=limit)

    old_out, old_manifest, old_speed = legacy.OUT, legacy._manifest, legacy.SPEED_M_S
    old_class = antenna_steering.AntennaSteering
    try:
        legacy.OUT = out_dir
        legacy._manifest = lambda: frozen
        legacy.SPEED_M_S = float(config["speed_m_s"])
        antenna_steering.AntennaSteering = TunedAntennaSteering
        result = legacy.run_trial(seed, condition, replicate=1, angle_deg=30)
    finally:
        legacy.OUT, legacy._manifest, legacy.SPEED_M_S = old_out, old_manifest, old_speed
        antenna_steering.AntennaSteering = old_class

    metadata = result["metadata"]
    decoder = metadata["decoder"]
    if (metadata["speed_m_s"] != config["speed_m_s"] or decoder["gain"] != config["gain"]
            or decoder["tau_s"] != tau or decoder["limit_rad_s"] != limit):
        raise RuntimeError("raw result does not record the applied tuning configuration")
    # near_field_validation writes a literal 0.1 into the start line. Correct
    # this new trial's header after the actual run so slower S trials are not
    # mislabeled; the existing legacy source and baseline logs stay untouched.
    log_text = output_log.read_text(encoding="utf-8")
    log_text = log_text.replace("speed_m_s=0.1", f"speed_m_s={config['speed_m_s']:.2f}", 1)
    output_log.write_text(log_text, encoding="utf-8")
    with output_log.open("a", encoding="utf-8") as log_file:
        log_file.write(
            f"tuning_setting={setting} stage={stage} speed_m_s={config['speed_m_s']:.2f} "
            f"decoder_gain={config['gain']:.1f} decoder_tau_s={tau:.2f} "
            f"decoder_limit_rad_s={limit:.1f} frozen_manifest_sha256={frozen['manifest_sha256']}\n"
        )
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=tuple(STAGE_SEEDS), required=True)
    parser.add_argument("--setting", choices=tuple(SETTINGS), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--condition", choices=("left", "right", "blank"), required=True)
    args = parser.parse_args()
    result = run_trial(args.stage, args.setting, args.seed, args.condition)
    print(json.dumps({"trial_id": result["trial_id"], "setting": args.setting,
                      "status": result["status"], "metadata": result["metadata"],
                      "result": result["result"]}, indent=2), flush=True)
    return 0 if result["status"] in ("duration_reached", "flight_terminated") else 1


if __name__ == "__main__":
    raise SystemExit(main())
