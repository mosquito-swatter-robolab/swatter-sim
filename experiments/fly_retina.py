"""Bilateral RGB-to-connectome input using inferred local optic-lobe columns.

R1-6 cells inherit a same-side L1/L2/L3 column from strongest summed unsigned
connectivity. Tied/unmapped cells use that eye's pooled image mean.  This is an
approximate camera projection, not calibrated photoreceptor optics. Inputs are
added to the model's voltage-valued alpha-synapse state ``g`` (mV), never to
membrane voltage.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import brian2 as b


ROOT = Path(__file__).resolve().parents[1]
DT_S = 0.01
V_REST_MV = -52.0
V_THRESHOLD_MV = -45.0
DRIVE_LOW_GAPS = 0.5
DRIVE_HIGH_GAPS = 1.5
TAU_G_S = 0.005
REFRESH_S = 0.0005
MAX_DRIVE_MV = DRIVE_HIGH_GAPS * (V_THRESHOLD_MV - V_REST_MV)
RGB_LUMA = np.array([0.2126, 0.7152, 0.0722], dtype=float)
TRACKED = ("R1-6", "L1", "L2", "DNbe001", "DNge133")
ORN_TYPES = ("ORN_DM1", "ORN_DM2", "ORN_DM4", "ORN_DP1m", "ORN_VA2", "ORN_VM2")


def _luminance(image) -> float:
    """Return linear Rec.709 mean luminance for one RGB/RGBA frame in [0, 1]."""
    a = np.asarray(image)
    if a.ndim != 3 or a.shape[2] not in (3, 4) or not a.shape[0] or not a.shape[1]:
        raise ValueError("each eye image must be a non-empty HxWx3 RGB or HxWx4 RGBA array")
    if np.issubdtype(a.dtype, np.integer):
        scale = float(np.iinfo(a.dtype).max)
        rgb = a[..., :3].astype(float) / scale
    else:
        rgb = a[..., :3].astype(float)
        if not np.all(np.isfinite(rgb)) or np.min(rgb) < 0.0 or np.max(rgb) > 1.0:
            raise ValueError("floating RGB pixels must be finite and within [0, 1]")
    return float(np.mean(rgb @ RGB_LUMA))


class Retina:
    """Apply pooled RGB brightness to recorded bilateral R1--R6 populations.

    ``images`` is ``{'left': RGB, 'right': RGB}`` or ``(left_rgb, right_rgb)``.
    ``uniform`` is a nonzero equal bilateral control set to the same pooled
    grand-mean luminance as both actual eye images.  Call :meth:`record` immediately after each
    ``brain.step`` to collect spike-count deltas and mean membrane voltage.
    """

    def __init__(self, brain):
        self.brain = brain
        self.neurons = brain.net["default_neurons"]
        self.cell_indices: dict[str, np.ndarray] = {}
        import pandas as pd
        d = ROOT / "reports" / "Drosophila_brain_model-main"
        root_ids = pd.read_csv(d / "Completeness_783.csv", index_col=0).index.astype(str)
        types = pd.read_csv(ROOT / "reports" / "codex783-types.csv.gz", dtype=str).set_index("root_id")["primary_type"].reindex(root_ids).fillna("").to_numpy()
        sides = pd.read_csv(ROOT / "reports" / "codex783-sides.csv.gz", dtype=str).set_index("root_id")["side"].reindex(root_ids).fillna("").to_numpy()
        for cell_type in TRACKED:
            indices = np.flatnonzero(types == cell_type)
            if cell_type in ("R1-6", "L1", "L2", "DNbe001", "DNge133"):
                for side in ("left", "right"):
                    selected = indices[sides[indices] == side]
                    if selected.size == 0:
                        raise ValueError(f"recorded {cell_type} cells missing for {side} side")
                    self.cell_indices[f"{cell_type}_{side}"] = selected
        self._before = np.asarray(brain.monitor.count, dtype=np.int64).copy()
        self.r1_indices = np.flatnonzero(types == "R1-6")
        self.r1_sides = sides[self.r1_indices]
        if not self.r1_indices.size:
            raise ValueError("no recorded R1-6 cells found")
        try:
            from .fly_visual_columns import VisualColumnEncoder
        except ImportError:
            from fly_visual_columns import VisualColumnEncoder
        self.visual = VisualColumnEncoder(root_ids[self.r1_indices], self.r1_sides)
        self._target_drive_mV = np.zeros(self.r1_indices.size, dtype=float)
        self.last_input = {"left_luminance": 0.0, "right_luminance": 0.0,
                           "left_target_drive_mV": 0.0, "right_target_drive_mV": 0.0}

        @b.network_operation(dt=REFRESH_S * b.second, when="start", name="retina_drive_refresh")
        def refresh_drive():
            increment = (1.0 - np.exp(-REFRESH_S / TAU_G_S)) * self._target_drive_mV
            for side in ("left", "right"):
                mask = self.r1_sides == side
                self.neurons.g[self.r1_indices[mask]] += increment[mask] * b.mV

        self._refresh_drive = refresh_drive
        brain.net.add(self._refresh_drive)

    @staticmethod
    def _pair(images):
        if isinstance(images, dict):
            try:
                return images["left"], images["right"]
            except KeyError as exc:
                raise ValueError("images dict needs 'left' and 'right' RGB arrays") from exc
        if isinstance(images, (tuple, list)) and len(images) == 2:
            return images[0], images[1]
        raise ValueError("images must be a left/right dict or a two-item tuple/list")

    def apply(self, images, dt=DT_S, mode="vision"):
        """Set mapped image drive before ``brain.step``; refresh runs on 0.5 ms clock."""
        dt = float(dt)
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("dt must be a positive finite number of seconds")
        left, right = self._pair(images)
        cell_luma, visual_diag = self.visual.encode(left, right, mode=mode)
        gap_mv = V_THRESHOLD_MV - V_REST_MV
        self._target_drive_mV[:] = (DRIVE_LOW_GAPS + (DRIVE_HIGH_GAPS - DRIVE_LOW_GAPS) * cell_luma) * gap_mv
        left_mask, right_mask = self.r1_sides == "left", self.r1_sides == "right"
        left_drive = self._target_drive_mV[left_mask]
        right_drive = self._target_drive_mV[right_mask]
        self.last_input = {
            "left_luminance": visual_diag["applied_whole_frame_luminance"]["left"],
            "right_luminance": visual_diag["applied_whole_frame_luminance"]["right"],
            "whole_frame_luminance": visual_diag["whole_frame_luminance"],
            "left_cell_luminance_mean": visual_diag["cell_luminance_mean"]["left"],
            "right_cell_luminance_mean": visual_diag["cell_luminance_mean"]["right"],
            "left_target_drive_mean_mV": float(np.mean(left_drive)),
            "right_target_drive_mean_mV": float(np.mean(right_drive)),
            "left_mapped_count": visual_diag["left"]["mapped_count"],
            "right_mapped_count": visual_diag["right"]["mapped_count"],
            "left_tie_count": visual_diag["left"]["tie_count"],
            "right_tie_count": visual_diag["right"]["tie_count"],
            "left_unmapped_count": visual_diag["left"]["unmapped_count"],
            "right_unmapped_count": visual_diag["right"]["unmapped_count"],
            "left_fallback_count": visual_diag["left"]["fallback_count"],
            "right_fallback_count": visual_diag["right"]["fallback_count"],
            "refresh_increment_max_mV": float((1.0 - np.exp(-REFRESH_S / TAU_G_S)) * np.max(self._target_drive_mV)),
            "column_map_cache": str(self.visual.cache_path),
            "column_map_sha256": self.visual.map_sha256,
            "cell_vector_order": "Completeness_783 order filtered to codex primary_type R1-6",
            "cell_luminance_sha256": hashlib.sha256(np.ascontiguousarray(cell_luma, dtype="<f8").tobytes()).hexdigest(),
            "target_drive_sha256": hashlib.sha256(np.ascontiguousarray(self._target_drive_mV, dtype="<f8").tobytes()).hexdigest(),
            "mode": mode, "dt_s": dt,
        }
        self._before = np.asarray(self.brain.monitor.count, dtype=np.int64).copy()
        return dict(self.last_input)

    def record(self):
        """Read means from actual spike-count and voltage deltas since apply."""
        after = np.asarray(self.brain.monitor.count, dtype=np.int64)
        delta = after - self._before
        result = {"input": dict(self.last_input), "mean_spikes_per_cell": {},
                  "mean_membrane_mV": {}}
        voltage = np.asarray(self.neurons.v[:] / b.mV, dtype=float)
        for label, indices in self.cell_indices.items():
            result["mean_spikes_per_cell"][label] = float(np.mean(delta[indices]))
            result["mean_membrane_mV"][label] = float(np.mean(voltage[indices]))
        self._before = after.copy()
        return result


def _load_rgb(path: Path):
    from PIL import Image
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"))


def _isolated_transfer(luminance: float, duration_s: float = 0.2):
    """Small deterministic LIF proxy; not a measured photoreceptor model."""
    dt = 0.0001  # model's 0.1 ms integration clock
    refresh_ticks = round(REFRESH_S / dt)
    gap = V_THRESHOLD_MV - V_REST_MV
    target = (DRIVE_LOW_GAPS + (DRIVE_HIGH_GAPS - DRIVE_LOW_GAPS) * luminance) * gap
    increment = (1.0 - math.exp(-REFRESH_S / TAU_G_S)) * target
    v, g, spikes = V_REST_MV, 0.0, 0
    refractory_ticks = 0
    voltages = []
    for tick in range(round(duration_s / dt)):
        if tick % refresh_ticks == 0:
            g += increment
        if refractory_ticks:
            refractory_ticks -= 1
        else:
            v += dt * (V_REST_MV - v + g) / 0.020
            g -= dt * g / TAU_G_S
            if v > V_THRESHOLD_MV:
                v, g = V_REST_MV, 0.0
                refractory_ticks = round(0.0022 / dt)
                spikes += 1
        voltages.append(v)
    return {"luminance": float(luminance), "target_drive_mV": float(target),
            "spikes": spikes, "mean_voltage_mV": float(np.mean(voltages)),
            "final_voltage_mV": float(v), "final_g_mV": float(g)}


def calibrate(image_dir: Path, out_path: Path, seed: int = 7,
              condition: str = "both", mode: str = "vision"):
    """Replay one scene/mode so the 2 GB connectome is created only once per CLI run."""
    from flywire783 import Brain

    if condition not in ("none", "left", "right", "both"):
        raise ValueError("condition must be one of none, left, right, both")
    if mode not in ("vision", "uniform"):
        raise ValueError("mode must be vision or uniform")
    scene_files = [image_dir / f"{scene}_{side}.png"
                   for scene in ("none", "left", "right", "both")
                   for side in ("left", "right")]
    missing = [str(path) for path in scene_files if not path.is_file()]
    if missing:
        raise FileNotFoundError("missing eye-check daylit images: " + ", ".join(missing))
    frames = {side: _load_rgb(image_dir / f"{condition}_{side}.png") for side in ("left", "right")}
    brain = Brain(str(ROOT), seed, orn_types=ORN_TYPES)
    retina = Retina(brain)
    rows = []
    for _ in range(20):
        retina.apply(frames, dt=DT_S, mode=mode)
        brain.step(20.0, 20.0, ms=10)
        rows.append(retina.record())
    proxy = {"model": "isolated neuron graded-input LIF proxy, not measured physiology",
             "black": _isolated_transfer(0.0), "white": _isolated_transfer(1.0)}
    map_inputs = retina.visual.cache["input_sha256"]
    connectivity_hash = next(value for key, value in map_inputs.items() if key.endswith("Connectivity_783.parquet"))
    assignment_hash = next(value for key, value in map_inputs.items() if key.endswith("column_assignment.csv.gz"))
    eye_manifest = image_dir / "eye-check.json"
    provenance = {
        "seed": int(seed), "duration_s": 0.2, "step_s": DT_S,
        "orn_condition": f"baseline {', '.join(ORN_TYPES)} rates (20 Hz left/right)",
        "condition": condition, "mode": mode,
        "image_dir": str(image_dir),
        "image_sha256": {f"{condition}_{s}.png": hashlib.sha256((image_dir / f"{condition}_{s}.png").read_bytes()).hexdigest()
                          for s in ("left", "right")},
        "daylit_image_set_sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in scene_files},
        "daylit_eye_manifest_sha256": hashlib.sha256(eye_manifest.read_bytes()).hexdigest() if eye_manifest.is_file() else None,
        "coding": {"rgb_to_luminance": "Rec.709 weighted mean, normalized [0,1]",
                   "drive_range": f"{DRIVE_LOW_GAPS}..{DRIVE_HIGH_GAPS} * (V_threshold - V_rest)",
                   "V_rest_mV": V_REST_MV, "V_threshold_mV": V_THRESHOLD_MV,
                   "g_tau_ms": TAU_G_S * 1000, "refresh_ms": REFRESH_S * 1000,
                   "increment": "(1-exp(-refresh/tau_g))*target_drive, added to g every 0.5 ms",
                   "units_note": "Brian model g is voltage-valued alpha-synapse state (mV), not physical conductance; each increment stays subthreshold"},
        "uniform_control": "same grand-mean luminance from the actual binocular pair, applied equally to both eyes",
        "luminance_units": "normalized Rec.709 weighted pixel mean in [0,1]; left_luminance/right_luminance are whole-frame means (uniform mode reports the applied grand mean)",
        "count_units": {"mean_spikes_per_cell": "measured SpikeMonitor count delta per cell per 10 ms step",
                        "mapped_count/tie_count/unmapped_count/fallback_count": "number of R1-6 cells"},
        "mapping_provenance": {
            "cache_path": str(retina.visual.cache_path),
            "cache_sha256": retina.visual.map_sha256,
            "immutable_v783_input_sha256": map_inputs,
            "connectivity_783_sha256": connectivity_hash,
            "column_assignment_sha256": assignment_hash,
            "mapped_counts": retina.visual.cache["counts"],
        },
        "isolated_neuron_positive_control": proxy,
        "mapping_limit": "per-cell nearest-column Voronoi average over the full camera frame; approximate normalized p/q projection, no calibrated photoreceptor optics or biological color model",
        "validation_rule": "black/white proxy transfer is a positive control; preserve measured zero spikes if no network response, no post-hoc tuning",
        "traces": rows,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    return out_path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--condition", choices=("none", "left", "right", "both"), required=True)
    parser.add_argument("--mode", choices=("vision", "uniform"), required=True)
    parser.add_argument("--image-dir", type=Path, default=ROOT / "reports" / "fly-vision" / "eye-check-daylit")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "reports" / "fly-vision" / "retina-check")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args(argv)
    out_path = args.out_dir / f"{args.condition}-{args.mode}.json"
    calibrate(args.image_dir, out_path, args.seed, condition=args.condition, mode=args.mode)
    print(out_path.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
