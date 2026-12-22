"""Efficient per-arm replay of the recorded fruit-joint extension windows.

This is a kinematic rendering of recorded MuJoCo qpos/qvel using the exported
scene model. It does not integrate physics or synthesize unrecorded anatomy.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports" / "bedroom-fruit-joints-04"
MODEL_XML = REPORT / "baseline_live" / "model" / "bedroom_giant_apple.xml"
CONDS = ("baseline", "single_head_m015", "single_femur_T1_right_p0200",
         "single_femur_T1_right_p0215", "single_femur_T1_left_m0215",
         "single_tibia_T1_left_p0265", "single_tibia_T1_right_p0265",
         "causal_anchor_partial", "causal_anchor_bilateral", "selected_tape", "selected_closed_loop")
FPS = 25
WIDTH, HEIGHT = 1280, 720
SCENE_HEIGHT = 520
FOVY = 26.0
BG = (246, 248, 249)
INK = (24, 33, 42)
CYAN = (26, 180, 203, 1)
GOLD = (255, 190, 35, 1)
MOUTH_WORDS = ("rostrum", "haustellum", "labrum", "labellum", "proboscis", "mouth")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def read_diagnostics(path: Path) -> list[dict[str, Any]]:
    json_fields = ("root_xyz_cm", "thorax_xyz_cm", "mouth_geom_surface_gaps_cm_json",
                   "mouth_geom_contact_pairs_json", "mouth_geom_collision_masks_json",
                   "all_apple_contact_geom_names_json", "mouth_apple_solver_contacts_json",
                   "mouth_joint_command_actual_qpos_qvel_json", "mouth_joint_control_qpos_qvel_json",
                   "root_xyz_cm_json", "thorax_xyz_cm_json")
    float_fields = ("root_surface_gap_cm", "thorax_pitch_world_rad", "thorax_pitch_vs_local_tangent_rad",
                    "whole_body_min_surface_gap_cm", "head_min_surface_gap_cm",
                    "proboscis_tip_surface_gap_cm", "proboscis_tip_reach_toward_fruit_normal_cm",
                    "proboscis_motor_rate_hz", "proboscis_extension_command")
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            item: dict[str, Any] = dict(row)
            item["sim_time_s"] = float(row["sim_time_s"])
            item.setdefault("mode", "")
            for key in json_fields:
                if item.get(key):
                    item[key] = json.loads(item[key])
                else:
                    item[key] = {}
            for key in float_fields:
                try:
                    item[key] = float(item.get(key, "nan"))
                except (TypeError, ValueError):
                    item[key] = math.nan
            item.setdefault("proboscis_extension_command", 0.0)
            item.setdefault("mouth_geom_surface_gaps_cm_json", {})
            item.setdefault("mouth_geom_contact_pairs_json", [])
            item.setdefault("mouth_geom_collision_masks_json", {})
            item.setdefault("mouth_joint_command_actual_qpos_qvel_json", {})
            item.setdefault("distal_labrum_actual_contact", False)
            item.setdefault("distal_labrum_compressive_contact", False)
            item.setdefault("feeding_proxy_contact_during_extension", False)
            item.setdefault("proboscis_motor_rate_hz", 0.0)
            item.setdefault("thorax_pitch_vs_local_tangent_rad", 0.0)
            item.setdefault("proboscis_tip_surface_gap_cm", math.nan)
            if not item.get("root_xyz_cm") and item.get("root_xyz_cm_json"):
                item["root_xyz_cm"] = item["root_xyz_cm_json"]
            if not item.get("thorax_xyz_cm") and item.get("thorax_xyz_cm_json"):
                item["thorax_xyz_cm"] = item["thorax_xyz_cm_json"]
            if not item.get("mouth_joint_command_actual_qpos_qvel_json") and item.get("mouth_joint_control_qpos_qvel_json"):
                item["mouth_joint_command_actual_qpos_qvel_json"] = item["mouth_joint_control_qpos_qvel_json"]
            if not item.get("mouth_geom_contact_pairs_json") and item.get("mouth_apple_solver_contacts_json"):
                item["mouth_geom_contact_pairs_json"] = [
                    (str(c.get("geom1", "")), str(c.get("geom2", "")))
                    for c in item["mouth_apple_solver_contacts_json"]]
            if not math.isfinite(item["proboscis_tip_surface_gap_cm"]):
                explicit = [float(item[k]) for k in ("distal_left_labrum_gap_cm", "distal_right_labrum_gap_cm")
                            if k in item and str(item[k]).strip()]
                if explicit:
                    item["proboscis_tip_surface_gap_cm"] = min(explicit)
            if "thorax_pitch_tangent_rad" in item and not math.isfinite(item["thorax_pitch_vs_local_tangent_rad"]):
                item["thorax_pitch_vs_local_tangent_rad"] = float(item["thorax_pitch_tangent_rad"])
            rows.append(item)
    return rows


def contact_pair_list(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(x) for x in value]
    if isinstance(value, dict):
        return [str(k) for k, v in value.items() if v]
    if isinstance(value, str):
        try:
            decoded = json.loads(value)
        except json.JSONDecodeError:
            return []
        return contact_pair_list(decoded)
    return []


def truthy(value: Any) -> bool:
    return value is True or str(value).strip().lower() in ("true", "1", "yes")


def nearest_index(times: np.ndarray, time_s: float) -> int:
    idx = int(np.searchsorted(times, time_s, side="left"))
    idx = min(max(idx, 0), len(times) - 1)
    if idx and abs(times[idx - 1] - time_s) <= abs(times[idx] - time_s):
        return idx - 1
    return idx


def events_from(path: Path) -> list[dict[str, Any]]:
    return [{"time_s": (float(r["sim_time_s"]) if r.get("sim_time_s") else None),
             "event": r.get("event", ""), "detail": r.get("detail", "")}
            for r in read_csv(path)]


def find_event(events: list[dict[str, Any]], detail: str) -> float | None:
    values = [e["time_s"] for e in events if e["event"] == "state_transition" and e["detail"] == detail]
    return float(values[0]) if values else None


def intervals(times: np.ndarray, mask: np.ndarray) -> list[dict[str, Any]]:
    indices = np.flatnonzero(mask)
    if not len(indices):
        return []
    dt = float(np.median(np.diff(times)))
    groups: list[list[int]] = [[int(indices[0])]]
    for idx in indices[1:]:
        i = int(idx)
        if i > groups[-1][-1] + 1:
            groups.append([i])
        else:
            groups[-1].append(i)
    return [{"start_s": float(times[g[0]]), "end_s": float(times[g[-1]]),
             "sample_count": len(g), "sampled_occupancy_s": len(g) * dt} for g in groups]


def analyze_condition(condition: str, diagnostics: list[dict[str, Any]], qpos_rows: list[dict[str, str]],
                      settings: dict[str, Any], inventory: dict[str, Any], events: list[dict[str, Any]]) -> dict[str, Any]:
    times = np.array([r["sim_time_s"] for r in diagnostics])
    geom_meta = {str(g["geom_name"]): g for g in inventory["mouth_geoms"]}
    collision_names = {name for name, item in geom_meta.items() if item.get("eligible_for_apple_contact_by_masks")}
    labrum_collision_names = {name for name in collision_names if "labrum" in name.lower()}
    all_gaps = np.empty(len(diagnostics), dtype=float)
    collision_gaps = np.empty(len(diagnostics), dtype=float)
    labrum_gaps = np.empty(len(diagnostics), dtype=float)
    tip_gaps = np.array([r["proboscis_tip_surface_gap_cm"] for r in diagnostics], dtype=float)
    mouth_contact = np.zeros(len(diagnostics), dtype=bool)
    apple_contact = np.zeros(len(diagnostics), dtype=bool)
    contact_feeding = np.array([truthy(row["feeding_proxy_contact_during_extension"]) for row in diagnostics], dtype=bool)
    for i, row in enumerate(diagnostics):
        gaps = row["mouth_geom_surface_gaps_cm_json"]
        all_gaps[i] = min((float(v) for v in gaps.values()), default=math.inf)
        collision_gaps[i] = min((float(v) for k, v in gaps.items() if k in collision_names), default=math.inf)
        labrum_gaps[i] = min((float(v) for k, v in gaps.items() if k in labrum_collision_names), default=math.inf)
        mouth_contact[i] = bool(contact_pair_list(row["mouth_geom_contact_pairs_json"]))
        apple_contact[i] = bool(contact_pair_list(row["all_apple_contact_geom_names_json"]))
    min_any_i = int(np.argmin(all_gaps))
    min_collision_i = int(np.argmin(collision_gaps))
    min_labrum_i = int(np.argmin(labrum_gaps)) if np.isfinite(labrum_gaps).any() else None
    checkpoint = read_json(REPORT / condition / "switch_checkpoint.json")
    branch_indices = np.flatnonzero(times >= float(checkpoint["time_s"]))
    branch_any_i = int(branch_indices[np.argmin(all_gaps[branch_indices])])
    branch_labrum_i = int(branch_indices[np.argmin(labrum_gaps[branch_indices])]) if min_labrum_i is not None else None
    posture_commands = read_csv(REPORT / condition / "posture_actuator_commands.csv")
    active_commands = [r for r in posture_commands if truthy(r["intervention_active"])]
    applied_delta_max: dict[str, float] = {}
    for row in active_commands:
        for item in json.loads(row.get("actuator_targets_json", "[]")):
            name = str(item["actuator"])
            delta = float(item.get("delta", 0.0))
            applied_delta_max[name] = max(applied_delta_max.get(name, 0.0), abs(delta))
    come = find_event(events, "COME")
    landing = find_event(events, "ATERRIZA")
    rest = find_event(events, "DESCANSA")
    qpos_times = np.array([float(r["sim_time_s"]) for r in qpos_rows])
    qpos0 = read_json(REPORT / condition / "initial_state.json")
    qpos_widths = {len(json.loads(r["full_qpos_json"])) for r in qpos_rows}
    pair_contacts = sorted({name for row in diagnostics for name in contact_pair_list(row["all_apple_contact_geom_names_json"])})
    event_gap_values: dict[str, Any] = {}
    for label, event_time in (("ATERRIZA", landing), ("COME", come), ("DESCANSA", rest)):
        if event_time is None:
            continue
        i = nearest_index(times, event_time)
        gaps = diagnostics[i]["mouth_geom_surface_gaps_cm_json"]
        eligible = {k: float(v) for k, v in gaps.items() if k in collision_names}
        labrum = {k: float(v) for k, v in eligible.items() if "labrum" in k.lower()}
        event_gap_values[label] = {"sample_time_s": float(times[i]), "mode": diagnostics[i]["mode"],
                                   "minimum_any_mouth_gap_cm": min(map(float, gaps.values())),
                                   "minimum_collision_mouth_gap_cm": min(eligible.values()) if eligible else None,
                                   "distal_labrum_collision_gap_cm": min(labrum.values()) if labrum else None,
                                   "mouth_contact_pairs": contact_pair_list(diagnostics[i]["mouth_geom_contact_pairs_json"]),
                                   "proboscis_motor_hz": diagnostics[i]["proboscis_motor_rate_hz"],
                                   "mouth_joint_actual_qpos_qvel": diagnostics[i]["mouth_joint_command_actual_qpos_qvel_json"]}
    come_contact = False
    if come is not None:
        come_contact = bool(mouth_contact[(times >= come - 0.05) & (times <= come + 0.05)].any())
    return {
        "condition": condition,
        "duration_s": float(times[-1]),
        "diagnostic_rows": len(diagnostics),
        "diagnostic_dt_s_median": float(np.median(np.diff(times))),
        "qpos_rows_100hz": len(qpos_rows),
        "qpos_sample_dt_s_median": float(np.median(np.diff(qpos_times))),
        "qpos_widths": sorted(qpos_widths),
        "model_qpos_width": int(next(iter(qpos_widths))) if len(qpos_widths) == 1 else sorted(qpos_widths),
        "model_xml": "../model/bedroom_giant_apple.xml",
        "model_xml_sha256": sha256(MODEL_XML),
        "seed": settings.get("seed"),
        "fruit": settings["fruit"],
        "initial_root_xyz_cm": settings["initial"]["root_xyz_cm"],
        "initial_yaw_rad": settings["initial"].get("yaw_rad"),
        "events": events,
        "event_times_s": {"ATERRIZA": landing, "COME": come, "DESCANSA": rest},
        "root_surface_gap_cm": {"min": float(min(r["root_surface_gap_cm"] for r in diagnostics)),
                                 "first_le_2cm_s": next((float(r["sim_time_s"]) for r in diagnostics if r["root_surface_gap_cm"] <= 2), None)},
        "whole_body_surface_gap_cm": {"min": float(min(r["whole_body_min_surface_gap_cm"] for r in diagnostics)),
                                       "first_nonpositive_s": next((float(r["sim_time_s"]) for r in diagnostics if r["whole_body_min_surface_gap_cm"] <= 0), None)},
        "mouth_gaps_cm": {
            "minimum_any_mouth_geom": {"min": float(all_gaps[min_any_i]), "time_s": float(times[min_any_i]),
                                       "geom": min(diagnostics[min_any_i]["mouth_geom_surface_gaps_cm_json"],
                                                   key=diagnostics[min_any_i]["mouth_geom_surface_gaps_cm_json"].get)},
            "minimum_contact_eligible_mouth_geom": {"min": float(collision_gaps[min_collision_i]),
                                                     "time_s": float(times[min_collision_i]),
                                                     "geom": min((k for k in diagnostics[min_collision_i]["mouth_geom_surface_gaps_cm_json"] if k in collision_names),
                                                                 key=diagnostics[min_collision_i]["mouth_geom_surface_gaps_cm_json"].get)},
            "minimum_distal_labrum_collision_geom": (None if min_labrum_i is None else
                {"min": float(labrum_gaps[min_labrum_i]), "time_s": float(times[min_labrum_i]),
                 "geom": min((k for k in diagnostics[min_labrum_i]["mouth_geom_surface_gaps_cm_json"] if k in labrum_collision_names),
                             key=diagnostics[min_labrum_i]["mouth_geom_surface_gaps_cm_json"].get)}),
            "proboscis_tip_min": {"min": float(tip_gaps.min()), "time_s": float(times[int(np.argmin(tip_gaps))])}},
        "contacts": {"actual_mouth_geom_contact_any": bool(mouth_contact.any()),
                      "mouth_geom_contact_intervals": intervals(times, mouth_contact),
                      "first_mouth_contact_s": float(times[int(np.flatnonzero(mouth_contact)[0])]) if mouth_contact.any() else None,
                      "actual_any_insect_apple_contact": bool(apple_contact.any()),
                      "first_any_insect_apple_contact_s": float(times[int(np.flatnonzero(apple_contact)[0])]) if apple_contact.any() else None,
                      "contacting_apple_geom_names": pair_contacts,
                      "mouth_contact_within_50ms_of_come": come_contact,
                      "feeding_physical_contact_validated": bool(come is not None and come_contact),
                      "distal_labrum_compressive_contact_during_extension": {
                          "occurred": bool(contact_feeding.any()),
                          "total_duration_s": float(contact_feeding.sum() * np.median(np.diff(times))),
                          "intervals": intervals(times, contact_feeding),
                          "definition": "actual distal labrum/apple MuJoCo contact with efc_address>=0, contact distance<=0, positive normal solver force, and extension command >0"}},
        "mouth_joint_values_at_events": {
            label: diagnostics[nearest_index(times, t)]["mouth_joint_command_actual_qpos_qvel_json"]
            for label, t in (("landing", landing), ("COME", come), ("DESCANSA", rest)) if t is not None},
        "mouth_diagnostics_at_events": event_gap_values,
        "post_checkpoint_mouth": {
            "checkpoint_time_s": float(checkpoint["time_s"]),
            "minimum_any_mouth_geom": {"gap_cm": float(all_gaps[branch_any_i]), "time_s": float(times[branch_any_i]),
                                       "geom": min(diagnostics[branch_any_i]["mouth_geom_surface_gaps_cm_json"],
                                                   key=diagnostics[branch_any_i]["mouth_geom_surface_gaps_cm_json"].get)},
            "minimum_distal_labrum_collision_geom": (None if branch_labrum_i is None else
                {"gap_cm": float(labrum_gaps[branch_labrum_i]), "time_s": float(times[branch_labrum_i]),
                 "geom": min((k for k in diagnostics[branch_labrum_i]["mouth_geom_surface_gaps_cm_json"] if k in labrum_collision_names),
                             key=diagnostics[branch_labrum_i]["mouth_geom_surface_gaps_cm_json"].get)}),
            "any_actual_mouth_contact": bool(mouth_contact[branch_indices].any()),
            "actual_mouth_contact_intervals": intervals(times[branch_indices], mouth_contact[branch_indices]),
            "distal_compressive_contact_extension_time_s": float(contact_feeding[branch_indices].sum() * np.median(np.diff(times))),
            "intervention_active_ticks": len(active_commands),
            "intervention_active_time_s": float(len(active_commands) * np.median(np.diff(times))),
            "maximum_absolute_applied_target_delta_by_joint": applied_delta_max},
        "qpos_initial_matches_model_nq": (len(qpos0["qpos"]) in qpos_widths),
        "qpos_initial_vs_first_sparse_root_xyz_delta_cm": float(np.linalg.norm(
            np.asarray(qpos0["qpos"][:3], float) - np.asarray(json.loads(qpos_rows[0]["full_qpos_json"])[:3], float))),
        "limitations": ["qpos is sampled at 100 Hz; slow event windows are replayed from these saved states.",
                        "No new physics is integrated. Mouth meshes/collision shapes are the exported MuJoCo model.",
                        "The 1 mm scale bar is at the camera target plane; perspective changes scale with depth."],
    }


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    path = r"C:\Windows\Fonts\segoeuib.ttf" if bold else r"C:\Windows\Fonts\segoeui.ttf"
    try:
        return ImageFont.truetype(path, size)
    except OSError:
        return ImageFont.load_default()


def build_timeline(landing_s: float, come_s: float, duration_s: float) -> tuple[list[tuple[float, float, float, str]], list[float]]:
    landing_window = (max(0.0, landing_s - 0.35), min(duration_s, landing_s + 0.35))
    come_window = (max(0.0, come_s - 0.40), min(duration_s, come_s + 0.40))
    marks = [(0.0, landing_window[0], 1.0, "1.0x"),
             (landing_window[0], landing_window[1], 0.25, "0.25x slow"),
             (landing_window[1], come_window[0], 1.0, "1.0x"),
             (come_window[0], come_window[1], 0.25, "0.25x slow"),
             (come_window[1], duration_s, 1.0, "1.0x")]
    frame_times: list[float] = []
    for start, end, rate, _label in marks:
        if end <= start:
            continue
        step = rate / FPS
        count = max(1, int(math.ceil((end - start) / step)))
        frame_times.extend(float(min(start + i * step, end)) for i in range(count))
    frame_times.append(float(duration_s))
    return marks, frame_times


def camera_for_sample(model: mujoco.MjModel, data: mujoco.MjData, inventory: dict[str, Any],
                      gaps: dict[str, float], fruit_center: np.ndarray, fruit_radius: float,
                      width: int, height: int) -> tuple[mujoco.MjvCamera, float, np.ndarray, float, str]:
    apple_id = int(inventory["fruit_geom"]["id"])
    mouth_items = [g for g in inventory["mouth_geoms"] if g.get("eligible_for_apple_contact_by_masks")]
    candidates = [(float(gaps[g["geom_name"]]), g) for g in mouth_items if g["geom_name"] in gaps]
    if not candidates:
        candidates = [(float(v), {"geom_id": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, k), "geom_name": k})
                     for k, v in gaps.items()]
    gap_cm, chosen = min(candidates, key=lambda item: item[0])
    fromto = np.zeros(6, dtype=float)
    actual_gap = float(mujoco.mj_geomDistance(model, data, int(chosen["geom_id"]), apple_id, 1e6, fromto))
    mouth_point, apple_point = fromto[:3].copy(), fromto[3:].copy()
    normal = apple_point - fruit_center
    norm = float(np.linalg.norm(normal))
    if norm < 1e-9:
        normal = np.array([0.0, 0.0, 1.0])
    else:
        normal /= norm
    thorax = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "walker/thorax")
    thorax_xyz = np.asarray(data.xpos[thorax], dtype=float)
    # Look just outside the apple surface. This keeps the eye on the fly side,
    # avoids an inside-sphere camera, and leaves the actual sphere boundary visible.
    span = max(float(np.linalg.norm(thorax_xyz - apple_point)) + 0.25, 0.30)
    # Center the close-up at the true mouth-to-fruit closest-point region.
    focus = apple_point + normal * max(0.08, min(max(actual_gap, 0.0) * 0.20, 0.75))
    # Extra margin keeps the articulated head, abdomen and limbs in frame when
    # the recorded body pitches during COME, while retaining sub-mm detail.
    distance = span / (2.0 * math.tan(math.radians(FOVY / 2.0)) * 0.56)
    body_axes = np.asarray(data.xmat[thorax], dtype=float).reshape(3, 3)
    lateral = np.cross(normal, body_axes[:, 0])
    lateral_norm = float(np.linalg.norm(lateral))
    if lateral_norm < 1e-8:
        lateral = body_axes[:, 1].copy()
        lateral -= np.dot(lateral, normal) * normal
        lateral_norm = float(np.linalg.norm(lateral))
    lateral /= max(lateral_norm, 1e-8)
    # Near-tangent view exposes the local fruit boundary rather than filling
    # the crop with the fruit's interior surface, while remaining outside it.
    eye_direction = 0.18 * normal - math.sqrt(1.0 - 0.18 ** 2) * lateral
    eye_direction /= np.linalg.norm(eye_direction)
    view_direction = -eye_direction
    azimuth = math.degrees(math.atan2(float(view_direction[1]), float(view_direction[0])))
    elevation = math.degrees(math.asin(float(np.clip(view_direction[2], -1.0, 1.0))))
    camera = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(camera)
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.lookat[:] = focus
    camera.distance = distance
    camera.azimuth = azimuth
    camera.elevation = elevation
    eye = focus + eye_direction * distance
    eye_radial_clearance = float(np.linalg.norm(eye - fruit_center) - fruit_radius)
    return camera, actual_gap, mouth_point, eye_radial_clearance, str(chosen["geom_name"])


def render_scene(model: mujoco.MjModel, data: mujoco.MjData, renderer: mujoco.Renderer,
                 camera: mujoco.MjvCamera) -> np.ndarray:
    renderer.update_scene(data, camera=camera)
    rgb = renderer.render()
    # Use segmentation only to recolor the empty renderer background; all
    # recorded model geometry and material colors remain untouched.
    renderer.enable_segmentation_rendering()
    segmentation = renderer.render()
    renderer.disable_segmentation_rendering()
    background = segmentation[:, :, 0] < 0
    rgb[background] = BG
    return rgb


def frame_condition(model: mujoco.MjModel, data: mujoco.MjData, renderer: mujoco.Renderer,
                    condition: str, sim_time: float, rate_label: str, qrow: dict[str, str],
                    diag: dict[str, Any], analysis: dict[str, Any], inventory: dict[str, Any],
                    fruit_center: np.ndarray, fruit_radius: float,
                    posture_command: dict[str, str] | None = None) -> Image.Image:
    qpos = np.asarray(json.loads(qrow["full_qpos_json"]), dtype=float)
    qvel = np.asarray(json.loads(qrow["full_qvel_json"]), dtype=float)
    if qpos.shape != (model.nq,) or qvel.shape != (model.nv,):
        raise ValueError(f"{condition} qpos/qvel shape mismatch: {qpos.shape}/{qvel.shape}, model {model.nq}/{model.nv}")
    data.qpos[:] = qpos
    data.qvel[:] = qvel
    mujoco.mj_forward(model, data)
    gaps: dict[str, float] = diag["mouth_geom_surface_gaps_cm_json"]
    camera, measured_gap, _mouth_point, eye_clearance, chosen_geom = camera_for_sample(
        model, data, inventory, gaps, fruit_center, fruit_radius, WIDTH, SCENE_HEIGHT)
    scene_rgb = render_scene(model, data, renderer, camera)
    frame = Image.new("RGB", (WIDTH, HEIGHT), BG)
    frame.paste(Image.fromarray(scene_rgb), (0, 88))
    draw = ImageDraw.Draw(frame)
    draw.rectangle((0, 0, WIDTH, 87), fill=(232, 239, 243))
    trial_label = str(analysis.get("label") or {"baseline": "BASELINE"}.get(condition, condition.replace("_", " ").upper()))
    draw.text((18, 12), f"FRUIT JOINT REPLAY | {trial_label} | t = {sim_time:.4f} s",
              font=font(20, True), fill=INK)
    draw.text((18, 47), f"Recorded FlyBody qpos | {diag['mode']} | {rate_label} | exported MuJoCo geometry",
              font=font(14), fill=(55, 72, 84))
    # Values are from the every-0.2-ms diagnostics, not inferred from the image.
    any_gap = min((float(v) for v in gaps.values()), default=math.nan)
    mask_data = diag["mouth_geom_collision_masks_json"]
    distal = [float(gaps[k]) for k in ("walker/labrum_left_lower_collision", "walker/labrum_right_lower_collision")
              if k in gaps]
    distal_gap = min(distal) if distal else math.nan
    actual_pairs = contact_pair_list(diag["mouth_geom_contact_pairs_json"])
    distal_contact = truthy(diag["distal_labrum_actual_contact"])
    distal_compressive = truthy(diag["distal_labrum_compressive_contact"])
    mouth_state = "DISTAL LABRUM FORCE CONTACT" if distal_compressive else (
        "DISTAL LABRUM CONTACT" if distal_contact else ("OTHER MOUTH CONTACT" if actual_pairs else "NO PHYSICAL MOUTH CONTACT"))
    contact_color = (28, 142, 80) if distal_compressive else ((222, 126, 25) if distal_contact or actual_pairs else (139, 52, 52))
    feed_dt = float(np.median(np.diff([r["sim_time_s"] for r in analysis["_runtime_diagnostics"]])))
    feed_count = sum(truthy(r["feeding_proxy_contact_during_extension"]) for r in analysis["_runtime_diagnostics"]
                     if r["sim_time_s"] <= sim_time)
    feed_seconds = feed_count * feed_dt
    joints = diag["mouth_joint_command_actual_qpos_qvel_json"]
    joint_values = "  ".join(f"{name} {joints[name]['qpos']:+.3f}" for name in
                              ("rostrum", "haustellum", "labrum_left", "labrum_right") if name in joints)
    pitch_deg = math.degrees(float(diag["thorax_pitch_vs_local_tangent_rad"]))
    motor = float(diag["proboscis_motor_rate_hz"])
    ext = float(diag["proboscis_extension_command"])
    hud_y = SCENE_HEIGHT + 88
    draw.rectangle((0, hud_y, WIDTH, HEIGHT), fill=(232, 239, 243))
    draw.text((16, hud_y + 5), f"Any mouth min {any_gap * 10:.3f} mm | distal labrum {distal_gap * 10:.3f} mm",
              font=font(15, True), fill=INK)
    draw.ellipse((16, hud_y + 31, 34, hud_y + 49), fill=contact_color, outline=(24, 33, 42), width=2)
    draw.text((43, hud_y + 31), f"{chosen_geom} {measured_gap * 10:+.3f} mm | distal tip {float(diag['proboscis_tip_surface_gap_cm']) * 10:+.3f} mm | {mouth_state}",
              font=font(12, True), fill=(43, 60, 71))
    draw.text((16, hud_y + 55), f"Motor {motor:.1f} Hz | extension {ext:.3f} | pitch-to-tangent {pitch_deg:+.1f}° | contact-only feeding {feed_seconds:.4f} s",
              font=font(12), fill=(43, 60, 71))
    draw.text((16, hud_y + 79), f"Mouth joint qpos: {joint_values}", font=font(12), fill=(43, 60, 71))
    posture_names = ("walker/head", "walker/femur_T1_left", "walker/tibia_T1_left",
                     "walker/femur_T1_right", "walker/tibia_T1_right")
    posture_values = []
    for joint_name in posture_names:
        joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
        if joint_id >= 0:
            posture_values.append(f"{joint_name.rsplit('/', 1)[-1]}={qpos[int(model.jnt_qposadr[joint_id])]:+.3f}")
    applied = json.loads((posture_command or {}).get("actuator_targets_json", "[]"))
    target_deltas = " ".join(f"{item['actuator']} Δ{float(item['delta']):+.3f}" for item in applied)
    if not target_deltas:
        target_deltas = "no added posture target"
    draw.text((24, 1061), f"POSTURE actual qpos: {'  '.join(posture_values)}    |    applied target deltas: {target_deltas}",
              font=font(13), fill=(43, 60, 71))
    # True 1 mm ruler at the focal plane, not a decorative scale estimate.
    pixels_per_cm = SCENE_HEIGHT / (2 * camera.distance * math.tan(math.radians(FOVY / 2)))
    ruler_px = max(1, int(round(0.1 * pixels_per_cm)))
    ruler_x, ruler_y = WIDTH - 190, SCENE_HEIGHT - 24
    draw.line((ruler_x, ruler_y, ruler_x + ruler_px, ruler_y), fill=(25, 37, 45), width=6)
    draw.line((ruler_x, ruler_y - 9, ruler_x, ruler_y + 9), fill=(25, 37, 45), width=3)
    draw.line((ruler_x + ruler_px, ruler_y - 9, ruler_x + ruler_px, ruler_y + 9), fill=(25, 37, 45), width=3)
    draw.text((ruler_x, ruler_y + 7), "1 mm at focus", font=font(11, True), fill=(25, 37, 45))
    if eye_clearance <= 0:
        raise RuntimeError(f"camera entered apple collider in {condition} at {sim_time:.4f}s; radial clearance={eye_clearance:.6f}cm")
    return frame


def compose_timeline(landing: float, come: float, duration: float) -> tuple[list[tuple[float, float, float, str]], list[float]]:
    return build_timeline(landing, come, duration)


def make_condition_video(condition: str, model: mujoco.MjModel, analysis: dict[str, Any],
                         diagnostics: list[dict[str, Any]], qpos_rows: list[dict[str, str]],
                         posture_command_rows: list[dict[str, str]],
                         settings: dict[str, Any], inventory: dict[str, Any],
                         marks: list[tuple[float, float, float, str]], frame_times: list[float],
                         preview_only: bool = False) -> dict[str, Any]:
    times = np.array([r["sim_time_s"] for r in diagnostics], dtype=float)
    qtimes = np.array([float(r["sim_time_s"]) for r in qpos_rows])
    command_times = np.array([float(r["sim_time_s"]) for r in posture_command_rows])
    fruit_center = np.asarray(settings["fruit"]["center_flybody_cm"], dtype=float)
    fruit_radius = float(settings["fruit"]["radius_cm"])
    model.vis.global_.offwidth = max(WIDTH, int(model.vis.global_.offwidth))
    model.vis.global_.offheight = max(HEIGHT, int(model.vis.global_.offheight))
    model.vis.global_.fovy = FOVY
    model.vis.rgba.haze[:] = (0.96, 0.97, 0.98, 1.0)
    model.vis.map.znear = 0.00005
    model.vis.map.zfar = 1000.0
    model.vis.headlight.ambient[:] = (0.55, 0.55, 0.55)
    model.vis.headlight.diffuse[:] = (0.85, 0.85, 0.85)
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, height=SCENE_HEIGHT, width=WIDTH)
    composite_parts = []
    if preview_only:
        selected_times: list[tuple[str, float]] = []
        event_times = analysis["event_times_s"]
        if event_times.get("ATERRIZA") is not None:
            selected_times.append(("ATERRIZA", float(event_times["ATERRIZA"])))
        if event_times.get("COME") is not None:
            selected_times.append(("COME", float(event_times["COME"])))
        if not selected_times:
            synced = analysis["paired_comparison"]["on_off_events"]["on"]
            selected_times = [("ON landing time", float(synced.get("ATERRIZA") or 2.7764)),
                              ("ON COME time", float(synced.get("COME") or 4.619))]
        selected = []
        for label, sim_time in selected_times:
            qidx = nearest_index(qtimes, sim_time)
            didx = nearest_index(times, sim_time)
            rate_label = next((name for start, end, _rate, name in marks if start <= sim_time < end), marks[-1][3])
            selected.append((label, frame_condition(model, data, renderer, condition, sim_time, rate_label,
                                                    qpos_rows[qidx], diagnostics[didx], analysis, inventory,
                                                    fruit_center, fruit_radius,
                                                    posture_command_rows[nearest_index(command_times, sim_time)] if len(command_times) else None)))
        renderer.close()
        path = REPORT / condition / "camera_checks.png"
        sheet = Image.new("RGB", (WIDTH, 90 + SCENE_HEIGHT * len(selected)), BG)
        draw = ImageDraw.Draw(sheet)
        for i, (label, im) in enumerate(selected):
            y = i * (SCENE_HEIGHT + 90)
            draw.text((20, y + 8), label, font=font(20, True), fill=INK)
            sheet.paste(im, (0, y + 40))
        sheet.save(path)
        return {"camera_checks": str(path.relative_to(ROOT)).replace("\\", "/"),
                "frames_checked": [label for label, _ in selected],
                "camera_review": "rendered at event times using qpos replay; eye clearance from fruit checked per frame"}

    out_path = REPORT / condition / "review.mp4"
    tmp_path = REPORT / condition / "review-stream.mp4"
    writer = imageio.get_writer(tmp_path, fps=FPS, codec="libx264", quality=8,
                                macro_block_size=1, ffmpeg_log_level="error")
    frame_count = 0
    for sim_time in frame_times:
        qidx = nearest_index(qtimes, sim_time)
        didx = nearest_index(times, sim_time)
        rate_label = next((label for start, end, _rate, label in marks if start <= sim_time < end), marks[-1][3])
        frame = frame_condition(model, data, renderer, condition, float(sim_time), rate_label,
                                qpos_rows[qidx], diagnostics[didx], analysis, inventory, fruit_center, fruit_radius,
                                posture_command_rows[nearest_index(command_times, sim_time)] if len(command_times) else None)
        writer.append_data(np.asarray(frame))
        frame_count += 1
    renderer.close()
    writer.close()
    encoder = "libx264"
    encode_error = ""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        result = subprocess.run([ffmpeg, "-y", "-v", "error", "-i", str(tmp_path), "-c:v", "h264_nvenc",
                                 "-preset", "p5", "-cq", "21", "-pix_fmt", "yuv420p", str(out_path)],
                                capture_output=True, text=True)
        if result.returncode == 0 and out_path.is_file() and out_path.stat().st_size:
            encoder = "h264_nvenc"
            tmp_path.unlink()
        else:
            encode_error = (result.stderr or "NVENC unavailable")[-1800:]
            tmp_path.replace(out_path)
    else:
        tmp_path.replace(out_path)
        encode_error = "ffmpeg CLI unavailable; retained imageio libx264 output."
    return {"path": str(out_path.relative_to(ROOT)).replace("\\", "/"),
            "frames": frame_count, "fps": FPS, "duration_s": frame_count / FPS,
            "playback_segments": [{"start_s": a, "end_s": b, "playback_rate": rate, "label": label}
                                  for a, b, rate, label in marks],
            "geometry": "Exported MuJoCo fruitfly + giant_apple model, driven by recorded 100Hz full qpos/qvel.",
            "overlay_source": "5kHz per-mouth-geom distance/contact diagnostics; qpos/qvel replay only, no physics steps.",
            "encoder": encoder, "nvenc_error_if_fallback": encode_error,
            "sha256": sha256(out_path), "decode_verified": verify_decode(out_path)}


def verify_decode(path: Path) -> dict[str, Any]:
    ffmpeg, ffprobe = shutil.which("ffmpeg"), shutil.which("ffprobe")
    if not ffmpeg or not ffprobe:
        raise RuntimeError("ffmpeg and ffprobe are required for full video verification")
    decode = subprocess.run([ffmpeg, "-v", "error", "-i", str(path), "-f", "null", "-"], capture_output=True, text=True)
    probe = subprocess.run([ffprobe, "-v", "error", "-count_frames", "-select_streams", "v:0",
                            "-show_entries", "stream=codec_name,width,height,r_frame_rate,nb_read_frames",
                            "-of", "json", str(path)], capture_output=True, text=True)
    if decode.returncode or probe.returncode:
        raise RuntimeError(f"video decode failed: {decode.stderr[-1000:]}")
    streams = json.loads(probe.stdout)["streams"]
    if not streams or int(streams[0].get("nb_read_frames", 0)) < 2:
        raise RuntimeError("ffprobe did not decode all frames")
    return {**streams[0], "ffmpeg_full_decode_exit_code": decode.returncode, "ffprobe_exit_code": probe.returncode,
            "decode_errors": decode.stderr.strip()}


def analyze_pair(results: dict[str, dict[str, Any]]) -> dict[str, Any]:
    baseline = results["baseline"]
    a = baseline["settings"]
    cp_a = read_json(REPORT / "baseline" / "switch_checkpoint.json")
    arm_comparisons = {}
    for condition in results:
        if condition == "baseline":
            continue
        b = results[condition]["settings"]
        cp_b = read_json(REPORT / condition / "switch_checkpoint.json")
        arm_comparisons[condition] = {
            "same_seed": a.get("seed") == b.get("seed"),
            "same_fruit": a.get("fruit") == b.get("fruit"),
            "same_scene": a.get("scene") == b.get("scene"),
            "same_initial_root_xyz_settings": a.get("initial", {}).get("root_xyz_cm") == b.get("initial", {}).get("root_xyz_cm"),
            "same_initial_yaw_settings": a.get("initial", {}).get("yaw_rad") == b.get("initial", {}).get("yaw_rad"),
            "matched_switch_checkpoint": {"same_time_s": cp_a.get("time_s") == cp_b.get("time_s"),
                                           "same_mode": cp_a.get("mode") == cp_b.get("mode"),
                                           "same_extension": cp_a.get("extension") == cp_b.get("extension"),
                                           "same_support_contact": cp_a.get("support_contact") == cp_b.get("support_contact"),
                                           "max_abs_qpos_delta": float(np.max(np.abs(np.asarray(cp_a["qpos"], dtype=float) - np.asarray(cp_b["qpos"], dtype=float)))),
                                           "max_abs_qvel_delta": float(np.max(np.abs(np.asarray(cp_a["qvel"], dtype=float) - np.asarray(cp_b["qvel"], dtype=float)))),
                                           "max_abs_ctrl_delta": float(np.max(np.abs(np.asarray(cp_a["ctrl"], dtype=float) - np.asarray(cp_b["ctrl"], dtype=float))))}}
    return {"baseline_vs_each_posture_arm": arm_comparisons,
            "state_events": {c: results[c]["event_times_s"] for c in results},
            "interpretation": "Each posture replay uses the exact baseline qpos/qvel/ctrl at the supported extension checkpoint. Post-checkpoint changes are shown from recorded joint states and applied target deltas."}


def arm_label(condition: str, settings: dict[str, Any]) -> str:
    changes = settings.get("actuator_changes", {})
    if condition in ("selected_tape", "selected_closed_loop") and isinstance(changes, dict) and changes:
        parts = []
        for joint, spec in changes.items():
            delta = float(spec[1]) if isinstance(spec, (list, tuple)) and len(spec) > 1 else float(spec.get("delta", 0.0)) if isinstance(spec, dict) else float(spec)
            parts.append(f"{joint} {delta:+.3f} rad")
        return "Selected " + ("tape" if condition == "selected_tape" else "closed loop") + ": " + ", ".join(parts)
    if condition == "selected_closed_loop":
        return "Selected closed loop: right T1 femur +0.215 rad, left T1 tibia +0.265 rad"
    labels = {
        "baseline": "Baseline",
        "single_head_m015": "Single joint: head −0.15 rad",
        "single_femur_T1_right_p0200": "Single joint: right T1 femur +0.200 rad",
        "single_femur_T1_right_p0215": "Single joint: right T1 femur +0.215 rad",
        "single_femur_T1_left_m0215": "Single joint: left T1 femur −0.215 rad",
        "single_tibia_T1_left_p0265": "Single joint: left T1 tibia +0.265 rad",
        "single_tibia_T1_right_p0265": "Single joint: right T1 tibia +0.265 rad",
        "causal_anchor_partial": "Causal anchor: head + right femur",
        "causal_anchor_bilateral": "Causal anchor: head + bilateral T1 legs",
        "selected_tape": "Selected intervention: recorded tape replay",
        "selected_closed_loop": "Selected intervention: closed loop",
    }
    return str(settings.get("intervention_label") or labels.get(condition, condition.replace("_", " ").title()))


def analyze_arm(condition: str, settings: dict[str, Any], inventory: dict[str, Any],
                diagnostics: list[dict[str, Any]], qpos_rows: list[dict[str, str]],
                events: list[dict[str, Any]], model: mujoco.MjModel) -> tuple[dict[str, Any], list[float]]:
    times = np.asarray([r["sim_time_s"] for r in diagnostics], dtype=float)
    dt = float(np.median(np.diff(times)))
    mouth_names = set(str(g["geom_name"]) for g in inventory.get("mouth_geoms", []))
    collision_names = {str(g["geom_name"]) for g in inventory.get("mouth_geoms", [])
                       if g.get("eligible_for_apple_contact_by_masks")}
    all_gaps = np.asarray([min((float(v) for v in row["mouth_geom_surface_gaps_cm_json"].values()), default=math.inf)
                           for row in diagnostics])
    left_name, right_name = "walker/labrum_left_lower_collision", "walker/labrum_right_lower_collision"
    left_gap = np.asarray([float(row["mouth_geom_surface_gaps_cm_json"].get(left_name, math.inf)) for row in diagnostics])
    right_gap = np.asarray([float(row["mouth_geom_surface_gaps_cm_json"].get(right_name, math.inf)) for row in diagnostics])
    distal_gap = np.minimum(left_gap, right_gap)
    contacts = np.asarray([bool(contact_pair_list(row.get("mouth_geom_contact_pairs_json", [])))
                           for row in diagnostics], dtype=bool)
    distal_actual = np.asarray([truthy(row.get("distal_labrum_actual_contact", False)) for row in diagnostics])
    distal_force = np.asarray([truthy(row.get("distal_labrum_compressive_contact", False)) for row in diagnostics])
    feeding = np.asarray([truthy(row.get("feeding_proxy_contact_during_extension", False)) for row in diagnostics])
    extension = np.asarray([float(row.get("proboscis_extension_command", 0.0)) > 0.0 for row in diagnostics])
    ext_idx = np.flatnonzero(extension)
    event_times = {str(e["detail"]): e["time_s"] for e in events
                   if e.get("event") == "state_transition" and e.get("time_s") is not None}
    if len(ext_idx):
        ext_start, ext_end = float(times[ext_idx[0]]), float(times[ext_idx[-1]])
        window_start, window_end = ext_start, ext_end
        window_source = "exact interval with recorded nonzero proboscis extension command"
    else:
        anchor = event_times.get("COME", float(times[len(times) // 2]))
        ext_start = ext_end = None
        window_start, window_end = max(float(times[0]), anchor - 0.40), min(float(times[-1]), anchor + 0.40)
        window_source = "no extension command recorded; rendered logged COME window as diagnostic"
    qtimes = np.asarray([float(r["sim_time_s"]) for r in qpos_rows])
    if not qpos_rows or any(len(json.loads(r["full_qpos_json"])) != model.nq for r in qpos_rows):
        raise ValueError(f"{condition}: qpos rows do not match current run model nq={model.nq}")
    frame_times = np.arange(window_start, window_end, 1.0 / FPS).tolist()
    frame_times.append(window_end)
    window_mask = (times >= window_start) & (times <= window_end)
    window_indices = np.flatnonzero(window_mask)
    window_all_i = int(window_indices[np.argmin(all_gaps[window_mask])])
    window_left_i = int(window_indices[np.argmin(left_gap[window_mask])])
    window_right_i = int(window_indices[np.argmin(right_gap[window_mask])])
    window_distal_i = int(window_indices[np.argmin(distal_gap[window_mask])])
    window_contact = contacts[window_mask]
    window_distal_actual = distal_actual[window_mask]
    window_distal_force = distal_force[window_mask]
    window_feeding = feeding[window_mask]
    dt_contact = float(np.median(np.diff(times)))
    first_mouth_contact = float(times[np.flatnonzero(contacts)[0]]) if contacts.any() else None
    analysis = {
        "condition": condition,
        "label": arm_label(condition, settings),
        "seed": settings.get("seed"),
        "duration_s": float(times[-1]),
        "diagnostic_rows": len(diagnostics),
        "diagnostic_dt_s": dt,
        "qpos_rows_100hz": len(qpos_rows),
        "model_nq": model.nq,
        "changed_joint_label": arm_label(condition, settings),
        "extension_window_s": {"start_s": window_start, "end_s": window_end,
                               "extension_start_s": ext_start, "extension_end_s": ext_end,
                               "source": window_source},
        "logged_state_events": events,
        "state_event_times_s": event_times,
        "mouth_gap_cm": {
            "scope": "exact recorded nonzero extension interval",
            "minimum_any_mouth_geom": {"gap_cm": float(all_gaps[window_all_i]), "time_s": float(times[window_all_i])},
            "minimum_left_distal_labrum_collision": {"gap_cm": float(left_gap[window_left_i]), "time_s": float(times[window_left_i])},
            "minimum_right_distal_labrum_collision": {"gap_cm": float(right_gap[window_right_i]), "time_s": float(times[window_right_i])},
            "minimum_distal_labrum_collision": {"gap_cm": float(distal_gap[window_distal_i]), "time_s": float(times[window_distal_i])},
            "mean_nearer_distal_labrum_gap_cm": float(np.mean(distal_gap[window_mask])),
            "mean_left_distal_labrum_gap_cm": float(np.mean(left_gap[window_mask])),
            "mean_right_distal_labrum_gap_cm": float(np.mean(right_gap[window_mask]))},
        "whole_recorded_trace_mouth_gap_cm": {
            "minimum_any_mouth_geom": {"gap_cm": float(all_gaps[int(np.argmin(all_gaps))]), "time_s": float(times[int(np.argmin(all_gaps))])},
            "minimum_left_distal_labrum_collision": {"gap_cm": float(left_gap[int(np.argmin(left_gap))]), "time_s": float(times[int(np.argmin(left_gap))])},
            "minimum_right_distal_labrum_collision": {"gap_cm": float(right_gap[int(np.argmin(right_gap))]), "time_s": float(times[int(np.argmin(right_gap))])}},
        "actual_contacts": {"scope": "exact recorded nonzero extension interval",
                            "any_mouth_geom_contact": bool(window_contact.any()),
                            "first_mouth_geom_contact_s": float(times[window_indices[int(np.flatnonzero(window_contact)[0])]]) if window_contact.any() else None,
                            "mouth_geom_contact_intervals": intervals(times[window_mask], window_contact),
                            "distal_labrum_actual_contact_any": bool(window_distal_actual.any()),
                            "distal_labrum_compressive_contact_any": bool(window_distal_force.any()),
                            "contact_only_feeding_extension_time_s": float(window_feeding.sum() * dt_contact),
                            "contact_only_feeding_extension_intervals": intervals(times[window_mask], window_feeding),
                            "definition": "contact-only proxy requires recorded distal labrum/apple contact, nonpositive gap, positive MuJoCo solver force, and extension command >0"},
        "sources": {name: str((REPORT / condition / name).relative_to(ROOT)).replace("\\", "/")
                    for name in ("settings.json", "trajectory.csv", "mouth_diagnostics.csv", "qpos_100hz.csv", "state_events.csv")
                    if (REPORT / condition / name).is_file()},
        "source_sha256": {name: sha256(REPORT / condition / name)
                          for name in ("settings.json", "trajectory.csv", "mouth_diagnostics.csv", "qpos_100hz.csv", "state_events.csv")
                          if (REPORT / condition / name).is_file()},
        "limitations": ["Replay uses this condition's recorded 100 Hz full qpos/qvel; no physics is integrated.",
                        "Overlay distances and contact state come from this condition's every-tick MuJoCo diagnostics.",
                        "The frame rate samples recorded qpos states at 25 Hz within the extension window."]}
    analysis["_runtime_diagnostics"] = diagnostics
    analysis["_runtime_qpos"] = qpos_rows
    analysis["_runtime_frame_times"] = frame_times
    return analysis, frame_times


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser()
    parser.add_argument("--conditions", nargs="+", choices=CONDS, default=None)
    parser.add_argument("--analysis-only", action="store_true", help="refresh metrics and index without rerendering existing videos")
    args = parser.parse_args()
    conditions = tuple(args.conditions) if args.conditions else tuple(c for c in CONDS if (REPORT / c / "settings.json").is_file())
    if not conditions:
        raise FileNotFoundError(f"No complete condition folders found under {REPORT}")
    model = mujoco.MjModel.from_xml_path(str(MODEL_XML))
    results: dict[str, dict[str, Any]] = {}
    for condition in conditions:
        folder = REPORT / condition
        settings = read_json(folder / "settings.json")
        inventory_path = folder / "mouth_geom_inventory.json"
        if not inventory_path.is_file():
            inventory_path = REPORT / "baseline_live" / "baseline_live" / "mouth_geom_inventory.json"
        inventory = read_json(inventory_path)
        fruit = dict(settings.get("fruit", {}))
        fruit.setdefault("center_flybody_cm", fruit.get("center_model_units", inventory["fruit_geom"]["center_cm"]))
        fruit.setdefault("radius_cm", fruit.get("radius_model_units", inventory["fruit_geom"]["radius_cm"]))
        settings = dict(settings)
        settings["fruit"] = fruit
        diagnostics = read_diagnostics(folder / "mouth_diagnostics.csv")
        qpos_rows = read_csv(folder / "qpos_100hz.csv")
        events = events_from(folder / "state_events.csv")
        analysis, frame_times = analyze_arm(condition, settings, inventory, diagnostics, qpos_rows, events, model)
        marks = [(frame_times[0], frame_times[-1], 1.0, "recorded extension window")]
        existing_comparison = folder / "comparison.json"
        if args.analysis_only and existing_comparison.is_file():
            analysis["review_video"] = read_json(existing_comparison)["review_video"]
        else:
            analysis["review_video"] = make_condition_video(condition, model, analysis, diagnostics, qpos_rows,
                                                            [], settings, inventory, marks, frame_times)
        output = folder / "comparison.json"
        analysis.pop("_runtime_diagnostics", None)
        analysis.pop("_runtime_qpos", None)
        analysis.pop("_runtime_frame_times", None)
        output.write_text(json.dumps(analysis, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
        results[condition] = analysis
    all_results = {condition: read_json(REPORT / condition / "comparison.json")
                   for condition in CONDS if (REPORT / condition / "comparison.json").is_file()}
    all_results.update(results)
    index = {"experiment": "bedroom-fruit-joints-04", "model_xml": str(MODEL_XML.relative_to(ROOT)).replace("\\", "/"),
             "arms": {condition: {"label": result["label"], "video": result["review_video"],
                                   "analysis": str((REPORT / condition / "comparison.json").relative_to(ROOT)).replace("\\", "/"),
                                   "extension_window_s": result["extension_window_s"],
                                   "contacts": result["actual_contacts"], "gaps": result["mouth_gap_cm"]}
                      for condition, result in all_results.items()}}
    (REPORT / "review_index.json").write_text(json.dumps(index, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    lines = ["# Fruit Joint 04 Review", "", "Each clip replays only its own recorded extension window. Videos use that condition's qpos. Raw links point to the same condition's every-tick mouth diagnostics.", "", "| Condition | Review video | Analysis | Raw mouth log | Actual mouth contact | Contact-only feeding | Min left/right labrum gap (mm) | Mean nearer labrum gap (mm) |", "|---|---|---|---|---|---:|---:|---:|"]
    for condition, entry in index["arms"].items():
        duration = entry["contacts"]["contact_only_feeding_extension_time_s"]
        actual = "yes" if entry["contacts"]["any_mouth_geom_contact"] else "no"
        left_mm = float(entry["gaps"]["minimum_left_distal_labrum_collision"]["gap_cm"]) * 10
        right_mm = float(entry["gaps"]["minimum_right_distal_labrum_collision"]["gap_cm"]) * 10
        mean_mm = float(entry["gaps"]["mean_nearer_distal_labrum_gap_cm"]) * 10
        lines.append(f"| {entry['label']} | [review.mp4]({condition}/review.mp4) | [comparison.json]({condition}/comparison.json) | [mouth_diagnostics.csv]({condition}/mouth_diagnostics.csv) | {actual} | {duration:.4f} s | {left_mm:.3f} / {right_mm:.3f} | {mean_mm:.3f} |")
    (REPORT / "review_index.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(index, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
