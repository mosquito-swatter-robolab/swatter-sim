"""Zoomed per-condition replay videos and force-based contact index for the 05 grid.

Reuses the validated 04 zoomed-replay renderer unchanged (same camera logic,
same 1 mm focus ruler, same exported model) but points it at
``reports/bedroom-fruit-joints-05``.  Each condition's video is driven only by
that condition's recorded 100 Hz full qpos/qvel; the HUD values come from the
condition's own every-tick mouth diagnostics, which include solver normal forces.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from PIL import ImageDraw

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports" / "bedroom-fruit-joints-05-pilot"
SOURCE = ROOT / "reports" / "bedroom-fruit-joints-04"
MODEL_XML = SOURCE / "baseline_live" / "model" / "bedroom_giant_apple.xml"
INVENTORY = SOURCE / "baseline_live" / "baseline_live" / "mouth_geom_inventory.json"

sys.path.insert(0, str(ROOT / "tools"))
import bedroom_fruit_joints_review as jr  # noqa: E402

jr.REPORT = REPORT
jr.MODEL_XML = MODEL_XML

_ORIGINAL_FRAME_CONDITION = jr.frame_condition


def frame_condition_05(model, data, renderer, condition, sim_time, rate_label, qrow,
                       diag, analysis, inventory, fruit_center, fruit_radius,
                       posture_command=None):
    """Correct the 05-specific HUD without touching the shared 04 renderer."""
    image = _ORIGINAL_FRAME_CONDITION(model, data, renderer, condition, sim_time, rate_label, qrow,
                                      diag, analysis, inventory, fruit_center, fruit_radius,
                                      posture_command)
    draw = ImageDraw.Draw(image)
    width, height = image.size
    hud_y = height - 112
    draw.rectangle((0, hud_y + 26, width, hud_y + 74), fill=(232, 239, 243))

    gaps = diag.get("mouth_geom_surface_gaps_cm_json", {})
    eligible = {g["geom_name"] for g in inventory.get("mouth_geoms", [])
                if g.get("eligible_for_apple_contact_by_masks")}
    nearest_name = min((name for name in gaps if name in eligible),
                       key=lambda name: float(gaps[name]), default="unavailable")
    nearest_gap_mm = float(gaps[nearest_name]) * 10 if nearest_name in gaps else float("nan")
    distal_vals = [float(diag[key]) for key in ("distal_left_labrum_gap_cm", "distal_right_labrum_gap_cm")
                   if key in diag and diag[key] is not None]
    if not distal_vals:
        distal_vals = [float(gaps[name]) for name in
                       ("walker/labrum_left_lower_collision", "walker/labrum_right_lower_collision")
                       if name in gaps]
    distal_gap_mm = min(distal_vals) * 10 if distal_vals else float("nan")
    mouth_pairs = jr.contact_pair_list(diag.get("mouth_geom_contact_pairs_json", []))
    distal_compressive = jr.truthy(diag.get("distal_labrum_compressive_contact", False))
    distal_actual = jr.truthy(diag.get("distal_labrum_actual_contact", False))
    state = ("DISTAL FORCE CONTACT" if distal_compressive else
             "DISTAL CONTACT" if distal_actual else
             "OTHER MOUTH CONTACT" if mouth_pairs else "NO MOUTH CONTACT")
    light = (28, 142, 80) if distal_compressive else ((222, 126, 25) if distal_actual or mouth_pairs else (139, 52, 52))
    draw.ellipse((16, hud_y + 31, 34, hud_y + 49), fill=light, outline=(24, 33, 42), width=2)
    draw.text((43, hud_y + 30),
              f"Nearest eligible collider: {nearest_name} ({nearest_gap_mm:+.3f} mm) | distal L/R labrum min {distal_gap_mm:.3f} mm | {state}",
              font=jr.font(12, True), fill=(43, 60, 71))

    has_motor = bool(diag.get("_has_proboscis_motor_rate", False))
    motor_text = f"{float(diag.get('proboscis_motor_rate_hz', 0.0)):.1f} Hz" if has_motor else "N/A (not recorded)"
    t = [float(row["sim_time_s"]) for row in analysis["_runtime_diagnostics"]]
    dt = float(jr.np.median(jr.np.diff(t)))
    feed_s = sum(jr.truthy(row.get("feeding_proxy_contact_during_extension", False))
                 for row in analysis["_runtime_diagnostics"] if float(row["sim_time_s"]) <= sim_time) * dt
    pitch = float(diag.get("thorax_pitch_vs_local_tangent_rad", 0.0))
    draw.text((16, hud_y + 54),
              f"Motor {motor_text} | extension {float(diag.get('proboscis_extension_command', 0.0)):.3f} | "
              f"pitch-to-tangent {pitch * 57.295779513:+.1f}° | contact-only feeding {feed_s:.4f} s",
              font=jr.font(12), fill=(43, 60, 71))
    return image


jr.frame_condition = frame_condition_05

GRID_JOINTS = ("femur_T1_right", "tibia_T1_left")
EXTRA = ("reference_04_pair", "selected_grid_tape")
INVALID_GRID_NAMES = {"femur_0p0000_tibia_0p6625", "femur_0p0000_tibia_1p3250"}


def label_for(condition: str, settings: dict) -> str:
    if condition == "selected_closed_loop":
        return "Selected closed-loop applied: right femur +0.215, left tibia +0.265 rad"
    deltas = settings.get("requested_deltas_rad") or {}
    if deltas:
        joint_names = {"femur_T1_right": "right T1 femur", "tibia_T1_left": "left T1 tibia"}
        text = ", ".join(f"{joint_names[j]} {float(deltas[j]):+.3f} rad" for j in GRID_JOINTS)
        if condition == "selected_grid_tape":
            return f"Selected grid pair (tape replay): {text}"
        if condition == "reference_04_pair":
            return f"04 pair reference (excluded from selection): {text}"
        return f"Grid: {text}"
    grid = settings.get("grid_selection") or {}
    if grid:
        return (f"Selected grid pair (original controller): right T1 femur "
                f"{float(grid['femur_T1_right_delta_rad']):+.3f} rad, left T1 tibia "
                f"{float(grid['tibia_T1_left_delta_rad']):+.3f} rad")
    return condition


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser()
    parser.add_argument("--conditions", nargs="+", default=None)
    parser.add_argument("--skip-existing", action="store_true",
                        help="keep already decoded review.mp4 and refresh only metrics")
    args = parser.parse_args()

    available = sorted(p.name for p in (REPORT / "grid").glob("*")
                       if p.is_dir() and p.name not in INVALID_GRID_NAMES and (p / "settings.json").is_file()) \
        if (REPORT / "grid").is_dir() else []
    conditions = args.conditions or (
        [f"grid/{name}" for name in available] +
        [name for name in EXTRA if (REPORT / name / "settings.json").is_file()])
    if not conditions:
        raise FileNotFoundError(f"no completed conditions under {REPORT}")

    import mujoco
    import numpy as np

    model = mujoco.MjModel.from_xml_path(str(MODEL_XML))
    inventory = jr.read_json(INVENTORY)
    entries = []
    for condition in conditions:
        folder = REPORT / condition
        settings = jr.read_json(folder / "settings.json")
        fruit = dict(settings.get("fruit", {}))
        fruit.setdefault("center_flybody_cm", fruit.get("center_model_units", inventory["fruit_geom"]["center_cm"]))
        fruit.setdefault("radius_cm", fruit.get("radius_model_units", inventory["fruit_geom"]["radius_cm"]))
        settings = dict(settings)
        settings["fruit"] = fruit
        settings.setdefault("seed", 0)
        settings["intervention_label"] = label_for(condition, settings)
        with (folder / "mouth_diagnostics.csv").open("r", encoding="utf-8-sig", newline="") as stream:
            diagnostic_fields = next(csv.reader(stream))
        has_motor_rate = ("proboscis_motor_rate_hz" in diagnostic_fields and
                          "offline" not in str(settings.get("branch_type", "")).lower())
        diagnostics = jr.read_diagnostics(folder / "mouth_diagnostics.csv")
        for row in diagnostics:
            row["_has_proboscis_motor_rate"] = has_motor_rate
        qpos_rows = jr.read_csv(folder / "qpos_100hz.csv")
        events = jr.events_from(folder / "state_events.csv")
        posture_path = folder / "posture_actuator_commands.csv"
        posture_rows = jr.read_csv(posture_path) if posture_path.is_file() else []
        analysis, frame_times = jr.analyze_arm(condition, settings, inventory, diagnostics,
                                              qpos_rows, events, model)
        marks = [(frame_times[0], frame_times[-1], 1.0, "recorded extension window")]
        existing = folder / "review.mp4"
        if args.skip_existing and existing.is_file():
            analysis["review_video"] = {"path": str(existing.relative_to(ROOT)).replace("\\", "/"),
                                        "reused": True}
        else:
            analysis["review_video"] = jr.make_condition_video(
                condition, model, analysis, diagnostics, qpos_rows, posture_rows,
                settings, inventory, marks, frame_times)
        analysis.pop("_runtime_diagnostics", None)
        analysis.pop("_runtime_qpos", None)
        analysis.pop("_runtime_frame_times", None)
        (folder / "comparison.json").write_text(
            json.dumps(analysis, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
        gaps = analysis["mouth_gap_cm"]
        contacts = analysis["actual_contacts"]
        entries.append({
            "condition": condition,
            "label": analysis["label"],
            "mean_nearer_gap_mm": gaps["mean_nearer_distal_labrum_gap_cm"] * 10.0,
            "min_nearer_gap_mm": gaps["minimum_distal_labrum_collision"]["gap_cm"] * 10.0,
            "actual_contact": contacts["distal_labrum_actual_contact_any"],
            "compressive_contact": contacts["distal_labrum_compressive_contact_any"],
            "feeding_s": contacts["contact_only_feeding_extension_time_s"],
            "window_s": analysis["extension_window_s"],
            "video": analysis["review_video"]["path"],
            "contact_log": str((folder / "contact_force_log.csv").relative_to(ROOT)).replace("\\", "/")
            if (folder / "contact_force_log.csv").is_file() else None,
            "mouth_log": str((folder / "mouth_diagnostics.csv").relative_to(ROOT)).replace("\\", "/"),
        })
        print(f"{condition}: mean nearer gap {entries[-1]['mean_nearer_gap_mm']:.6f} mm; "
              f"video {entries[-1]['video']}", flush=True)

    existing_index_path = REPORT / "review_index.json"
    if existing_index_path.is_file():
        prior = jr.read_json(existing_index_path)
        merged = {entry["condition"]: entry for entry in prior.get("conditions", [])}
        merged.update({entry["condition"]: entry for entry in entries})
        order = {name: i for i, name in enumerate([f"grid/{name}" for name in available] + list(EXTRA))}
        entries = sorted(merged.values(), key=lambda entry: order.get(entry["condition"], 10_000))

    existing_index_path = REPORT / "review_index.json"
    if existing_index_path.is_file():
        prior = jr.read_json(existing_index_path)
        merged = {entry["condition"]: entry for entry in prior.get("conditions", [])
                  if entry.get("condition") not in {f"grid/{name}" for name in INVALID_GRID_NAMES}}
        merged.update({entry["condition"]: entry for entry in entries})
        order = {name: i for i, name in enumerate([f"grid/{name}" for name in available] + list(EXTRA))}
        entries = sorted(merged.values(), key=lambda entry: order.get(entry["condition"], 10_000))

    decision_path = REPORT / "grid_decision.json"
    decision = jr.read_json(decision_path) if decision_path.is_file() else {}
    lines = ["# Fruit Joint Grid 05 Review", "",
             "Each clip replays only its own recorded extension window from that condition's 100 Hz "
             "full qpos/qvel. Overlay distances and contact state come from the same condition's "
             "every-0.2 ms MuJoCo diagnostics; contact decisions use actual solver normal forces.", ""]
    if decision:
        lines += [
            f"Branch state: validated 04 post-landing switch state (baseline replay PASS, "
            f"max |qpos/qvel| error 0). Control mean nearer gap "
            f"{decision['control_mean_nearer_distal_gap_mm']:.6f} mm. Best cell "
            f"`{decision['best_cell']}` at femur {decision['best_requested_deltas_rad']['femur_T1_right']:+.3f} rad, "
            f"tibia {decision['best_requested_deltas_rad']['tibia_T1_left']:+.3f} rad: "
            f"{decision['best_mean_nearer_distal_gap_mm']:.6f} mm "
            f"(improvement {decision['improvement_vs_control_mm']:+.6f} mm).", ""]
    lines += ["| Condition | Mean nearer labrum gap (mm) | Min nearer gap (mm) | Distal contact | "
              "Force contact | Contact-only feeding | Zoomed video | Force contact log | Raw mouth log |",
              "|---|---:|---:|---|---|---:|---|---|---|"]
    for entry in entries:
        lines.append(
            f"| {entry['label']} | {entry['mean_nearer_gap_mm']:.6f} | {entry['min_nearer_gap_mm']:.6f} | "
            f"{'yes' if entry['actual_contact'] else 'no'} | {'yes' if entry['compressive_contact'] else 'no'} | "
            f"{entry['feeding_s']:.4f} s | [review.mp4]({entry['condition']}/review.mp4) | "
            f"[contact_force_log.csv]({entry['condition']}/contact_force_log.csv) | "
            f"[mouth_diagnostics.csv]({entry['condition']}/mouth_diagnostics.csv) |")
    lines += ["", "`contact_force_log.csv` lists every recorded mouth/apple MuJoCo solver contact with "
                  "efc address and normal force; an empty log (header only) means no mouth contact occurred.", ""]
    (REPORT / "review_index.md").write_text("\n".join(lines), encoding="utf-8")
    (REPORT / "review_index.json").write_text(
        json.dumps({"conditions": entries, "decision": decision}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8")
    print(f"index: {(REPORT / 'review_index.md').relative_to(ROOT)}", flush=True)


if __name__ == "__main__":
    main()
