"""Frozen-candidate, held-out 30 degree FlyWire DN flight trials.

One trial is run per process via near_field_validation.run_trial. The legacy
validator remains untouched; this module supplies only its process-local
manifest and output overrides.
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
for _p in (ROOT, EXP):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

MANIFEST = ROOT / "reports/dp1m30/screen/frozen-selection.json"
# This sidecar must be created and independently recorded before any held-out
# trial is activated. It contains the SHA-256 of the manifest's canonical JSON.
LOCK = ROOT / "reports/dp1m30/screen/frozen-selection.sha256"
OUT = ROOT / "reports/dp1m30/flight"
SEEDS = (331, 337)
CONDITIONS = ("left", "right", "blank")


def _canonical_digest(value: dict[str, Any]) -> str:
    body = {k: v for k, v in value.items() if k != "manifest_sha256"}
    raw = json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(raw).hexdigest()


def load_frozen() -> dict[str, Any]:
    if not MANIFEST.is_file():
        raise RuntimeError(f"candidate selection not frozen: missing {MANIFEST}")
    if not LOCK.is_file():
        raise RuntimeError(f"external digest lock missing; refusing held-out activation: {LOCK}")
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    digest = _canonical_digest(manifest)
    locked = LOCK.read_text(encoding="ascii").strip().split()[0].lower()
    if len(locked) != 64 or any(c not in "0123456789abcdef" for c in locked):
        raise RuntimeError("external digest lock is not a SHA-256 hex digest")
    if digest != locked or manifest.get("manifest_sha256") != digest:
        raise RuntimeError(f"frozen manifest digest mismatch: computed={digest}, lock={locked}")
    if manifest.get("status") != "frozen":
        raise RuntimeError(f"selection status is {manifest.get('status')!r}; held-out trials are prohibited")
    if not manifest.get("selected_types") or not manifest.get("selected_ids"):
        raise RuntimeError("frozen selection has no selected candidate")
    return manifest


def run(seed: int, condition: str) -> dict[str, Any]:
    frozen = load_frozen()
    import near_field_validation as legacy

    # Scoped monkeypatch: no source edits or persistent global configuration.
    old_out, old_manifest = legacy.OUT, legacy._manifest
    try:
        legacy.OUT = OUT
        legacy._manifest = lambda: frozen
        return legacy.run_trial(seed, condition, replicate=1, angle_deg=30)
    finally:
        legacy.OUT, legacy._manifest = old_out, old_manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    parser.add_argument("--condition", choices=CONDITIONS, required=True)
    args = parser.parse_args()
    frozen = load_frozen()
    print(json.dumps({"frozen_candidate_order": frozen["selected_types"],
                      "manifest_sha256": frozen["manifest_sha256"],
                      "trial": f"s{args.seed}-{args.condition}-r1"}, sort_keys=True), flush=True)
    result = run(args.seed, args.condition)
    print(json.dumps({"trial_id": result["trial_id"], "status": result["status"],
                      "result": result["result"]}, indent=2), flush=True)
    return 0 if result["status"] in ("duration_reached", "flight_terminated") else 1


if __name__ == "__main__":
    raise SystemExit(main())
