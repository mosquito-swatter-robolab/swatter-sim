"""Bright kitchen-table pilot with five stationary hanging banana proxies.

This package is deliberately self-contained under ``experiments/kitchen_pilot*``.
It imports the existing native MuJoCo Flybody flight policy, FlyWire connectome,
FlyWire retina encoder, and the frozen DNbe001/DNge133 pool, but it does not
modify any earlier experiment or result.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXPERIMENTS = ROOT / "experiments"
if str(EXPERIMENTS) not in sys.path:
    sys.path.insert(0, str(EXPERIMENTS))

EXPERIMENT_ID = "kitchen-pilot-five-hanging-bananas"
SEED = 227
DURATION_S = 6.0
DT_S = 0.010
GAP_DT_S = 0.002
THRESHOLD_M = 0.020
SOLID_M = 0.0
CONDITIONS = ("odor", "blank")
ORN_TYPES = ("ORN_DM1", "ORN_DM4", "ORN_DP1m", "ORN_DM2", "ORN_VA2", "ORN_VM2")
FROZEN_TYPES = ("DNbe001", "DNge133")
CAROUSEL_ANGLES = (0.32, 1.58, 2.84, 4.10, 5.36)
CAROUSEL_RADIUS_M = 0.523
START_OFFSET_M = 0.80
OUT = ROOT / "reports" / "kitchen_pilot"


def stem(seed: int, condition: str) -> str:
    """Return the stable artifact stem for one trial."""
    if condition not in CONDITIONS:
        raise ValueError(f"condition must be one of {CONDITIONS}")
    return f"s{int(seed)}-{condition}"


def trial_paths(out_dir: Path, seed: int, condition: str) -> dict[str, Path]:
    """Return every preserved artifact path for one trial."""
    out_dir = Path(out_dir)
    name = stem(seed, condition)
    return {
        "json": out_dir / f"{name}.json",
        "log": out_dir / f"{name}.log",
        "eyes": out_dir / f"{name}-eyes.npz",
        "video": out_dir / f"{name}.mp4",
        "render_log": out_dir / f"{name}.render.log",
        "audit": out_dir / f"{name}-audit.json",
    }
