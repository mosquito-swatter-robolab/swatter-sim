"""Paper-panel mosquito-wing geometry sensitivity for wingbeat-04.

Extracts the filled red malaria-mosquito wing in Fig. 2b from the locally
rendered 2022 JFM page and supplies 20 virtual span strips to paper_cycle04.
This is an image-derived sensitivity case, not an exact reconstruction of the
authors' 2017 geometry or a change to the simulator mesh.
"""
from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports/mosquito-wingbeat-04"
IMAGE = REPORT / "source/geometry-page.png"
OUT = REPORT / "cycle-geometry-check"
SPAN_MM = 3.02
SOURCE_SPAN_MM = 3.0
STRIP_COUNT = 20
PIXEL_X_SPAN = (529.0, 685.0)
PIXEL_Y_ZERO = 207.0
PIXELS_PER_MM = 52.0


def extract_sections():
    rgb = np.asarray(Image.open(IMAGE).convert("RGB"))
    strips = []
    details = []
    width_mm = SPAN_MM / STRIP_COUNT
    scale_y = SPAN_MM / SOURCE_SPAN_MM
    for i in range(STRIP_COUNT):
        span_mid_source_mm = (i + 0.5) * SOURCE_SPAN_MM / STRIP_COUNT
        px = PIXEL_X_SPAN[0] + span_mid_source_mm / SOURCE_SPAN_MM * (PIXEL_X_SPAN[1] - PIXEL_X_SPAN[0])
        col = rgb[150:260, int(round(px))]
        # Select the antialiased filled red polygon, including its darker edge.
        mask = (col[:, 0] > 150) & (col[:, 0] > col[:, 1] * 1.15) & (col[:, 0] > col[:, 2] * 1.08) & (col[:, 1] > 80)
        ys = np.flatnonzero(mask) + 150
        if len(ys) < 2:
            raise ValueError(f"red wing section {i} was not visible at pixel x={px:.3f}")
        y_top, y_bottom = int(ys.min()), int(ys.max())
        # Paper x is positive trailing-edge; model +X points toward the leading edge.
        x_top_mm = (PIXEL_Y_ZERO - y_top) / PIXELS_PER_MM
        x_bottom_mm = (PIXEL_Y_ZERO - y_bottom) / PIXELS_PER_MM
        chord_mm = abs(x_top_mm - x_bottom_mm)
        x_center_m = 0.5 * (x_top_mm + x_bottom_mm) * 1e-3
        span_center_m = span_mid_source_mm * scale_y * 1e-3
        chord_m = chord_mm * 1e-3
        width_m = width_mm * 1e-3
        area_m2 = chord_m * width_m
        strips.append((np.array([x_center_m, span_center_m, 0.0]), area_m2, chord_m, width_m))
        details.append({
            "strip_index_0based": i,
            "span_interval_source_mm": [i * SOURCE_SPAN_MM / STRIP_COUNT, (i + 1) * SOURCE_SPAN_MM / STRIP_COUNT],
            "span_interval_rescaled_mm": [i * width_mm, (i + 1) * width_mm],
            "sample_pixel_x": px,
            "filled_boundary_pixel_y": [y_top, y_bottom],
            "x_model_interval_mm": [x_top_mm, x_bottom_mm],
            "x_model_center_mm": x_center_m * 1e3,
            "chord_mm": chord_mm,
            "area_mm2": area_m2 * 1e6,
        })
    return strips, details


def load_cycle_module():
    spec = importlib.util.spec_from_file_location("paper_cycle04", ROOT / "tools/paper_cycle04.py")
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def main():
    strips, sections = extract_sections()
    area_mm2 = sum(s[1] for s in strips) * 1e6
    syy_mm4 = sum(s[1] * s[0][1] ** 2 for s in strips) * 1e12
    max_chord_mm = max(s[2] for s in strips) * 1e3
    cycle = load_cycle_module()
    obj_strips, obj_span_mm, obj_scale = cycle.strips_from_obj(SPAN_MM)
    obj_area_mm2 = sum(s[1] for s in obj_strips) * 1e6
    obj_syy_mm4 = sum(s[1] * s[0][1] ** 2 for s in obj_strips) * 1e12
    obj_max_chord_mm = max(s[2] for s in obj_strips) * 1e3
    metrics = {
        "source_image": str(IMAGE.relative_to(ROOT)),
        "source_reference": "van Veen et al., Unsteady aerodynamics of insect wings with stroke accelerations, J. Fluid Mech. (2022), Fig. 2b; panel caption identifies malaria mosquito wing; cited geometry family includes Muijres et al. 2017a.",
        "geometry_claim_limit": "Rendered-panel extraction is an alternate approximate planform from the 2022 paper. It is not asserted to reproduce the original 2017 geometry exactly.",
        "pixel_calibration": {"figure_panel": "Fig. 2b filled red mosquito wing", "span_pixel_x": list(PIXEL_X_SPAN), "span_source_mm": [0.0, SOURCE_SPAN_MM], "chord_zero_pixel_y": PIXEL_Y_ZERO, "pixels_per_mm": PIXELS_PER_MM, "paper_chord_positive_direction": "toward trailing edge", "model_chord_positive_direction": "toward head/leading edge", "transform": "x_model_mm=(207-pixelY)/52"},
        "extraction": {"method": "At each equal-span strip midpoint, take min/max pixelY in the red-dominant filled region; preserve section centroid offset/asymmetry; no contour smoothing or coefficient fitting.", "red_pixel_threshold": "R>150, R>1.15*G, R>1.08*B, G>80", "strip_count": STRIP_COUNT, "source_span_mm": SOURCE_SPAN_MM, "rescaled_span_mm": SPAN_MM, "chord_dimensions_rescaled": False},
        "paper_panel_geometry": {"area_mm2": area_mm2, "Syy_mm4": syy_mm4, "max_chord_mm": max_chord_mm, "sections": sections, "approximate_paper_targets": {"Syy_mm4": 6.8, "max_chord_mm": 0.94}},
        "mesh_geometry_at_3_02mm": {"source_obj_span_mm": obj_span_mm, "span_scale_factor": obj_scale, "area_mm2": obj_area_mm2, "Syy_mm4": obj_syy_mm4, "max_chord_mm": obj_max_chord_mm},
        "sensitivity_comparison": {"area_ratio_paper_over_mesh": area_mm2 / obj_area_mm2, "Syy_ratio_paper_over_mesh": syy_mm4 / obj_syy_mm4, "max_chord_ratio_paper_over_mesh": max_chord_mm / obj_max_chord_mm},
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "geometry-calibration.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    # Stay inside the paper figure's approximate calibration tolerances before
    # this alternate geometry is allowed into the force-sensitivity runner.
    if abs(syy_mm4 - 6.8) > 0.5 or abs(max_chord_mm - 0.94) > 0.08:
        raise SystemExit(f"geometry calibration mismatch: Syy={syy_mm4:.4f} mm^4, max chord={max_chord_mm:.4f} mm")
    mat = cycle.loadmat(cycle.MAT)
    cycle.FREQ = float(np.asarray(mat["frequency_steadyUnfed"]).squeeze())
    coeff = {k: np.asarray(mat[f"{k}_steadyUnfed_fourier_coeffs"], float).reshape(-1) for k in ("stroke", "deviation", "rotation")}
    fneeded = float(np.asarray(mat["Fmg_steadyUnfed"]).squeeze()) * cycle.MASS * 9.81
    geom = {**metrics["paper_panel_geometry"], "source": "2022 JFM Fig. 2b pixel-derived virtual sections", "baseline_mesh_geometry": metrics["mesh_geometry_at_3_02mm"]}
    summary = cycle.run_case("cycle-geometry-check", 0.23, 200, coeff, fneeded, strips, geom, math.radians(48.0))
    (OUT / "geometry-calibration.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps({"calibration": metrics["paper_panel_geometry"], "sensitivity_case": summary}, indent=2))


if __name__ == "__main__":
    main()
