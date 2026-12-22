"""Replay real FlyBody mouth geometry for the paired fruit posture diagnostic.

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
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports" / "bedroom-fruit-posture-03"
MODEL_XML = REPORT / "model" / "bedroom_giant_apple.xml"
CONDS = ("baseline", "posture", "posture-bilateral")
FPS = 25
WIDTH, HEIGHT = 1920, 1080
SCENE_HEIGHT = 850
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
    keep = ("sim_time_s", "mode", "root_xyz_cm", "root_surface_gap_cm", "thorax_xyz_cm",
            "thorax_pitch_world_rad", "thorax_pitch_vs_local_tangent_rad", "whole_body_min_surface_gap_cm",
            "whole_body_nearest_geom", "head_min_surface_gap_cm", "nearest_proboscis_collision_geom",
            "proboscis_tip_surface_gap_cm", "proboscis_tip_reach_toward_fruit_normal_cm",
            "mouth_geom_surface_gaps_cm_json", "mouth_geom_contact_pairs_json",
            "mouth_geom_collision_masks_json", "all_apple_contact_geom_names_json",
            "mouth_apple_solver_contacts_json", "distal_labrum_actual_contact",
            "distal_labrum_compressive_contact", "feeding_proxy_contact_during_extension",
            "proboscis_motor_rate_hz", "proboscis_extension_command",
            "mouth_joint_command_actual_qpos_qvel_json")
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            item: dict[str, Any] = {key: row[key] for key in keep}
            item["sim_time_s"] = float(row["sim_time_s"])
            for key in ("root_xyz_cm", "thorax_xyz_cm", "mouth_geom_surface_gaps_cm_json",
                        "mouth_geom_contact_pairs_json", "mouth_geom_collision_masks_json",
                        "all_apple_contact_geom_names_json", "mouth_apple_solver_contacts_json",
                        "mouth_joint_command_actual_qpos_qvel_json"):
                item[key] = json.loads(item[key])
            for key in ("root_surface_gap_cm", "thorax_pitch_world_rad", "thorax_pitch_vs_local_tangent_rad",
                        "whole_body_min_surface_gap_cm", "head_min_surface_gap_cm",
                        "proboscis_tip_surface_gap_cm", "proboscis_tip_reach_toward_fruit_normal_cm",
                        "proboscis_motor_rate_hz", "proboscis_extension_command"):
                item[key] = float(item[key])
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
    trial_label = {"baseline": "BASELINE", "posture": "POSTURE PARTIAL (HEAD + RIGHT FEMUR)",
                   "posture-bilateral": "POSTURE BILATERAL"}.get(condition, condition.upper())
    draw.text((24, 15), f"GIANT FRUIT MOUTH REPLAY | {trial_label} | t = {sim_time:.4f} s",
              font=font(26, True), fill=INK)
    draw.text((24, 52), f"Recorded articulated FlyBody qpos | {diag['mode']} | {rate_label} | exported scene geometry",
              font=font(17), fill=(55, 72, 84))
    # Values are from the every-0.2-ms diagnostics, not inferred from the image.
    any_gap = min((float(v) for v in gaps.values()), default=math.nan)
    mask_data = diag["mouth_geom_collision_masks_json"]
    distal = [float(gaps[k]) for k in ("walker/labrum_left_lower_collision", "walker/labrum_right_lower_collision")
              if k in gaps and mask_data.get(k, {}).get("eligible_for_apple_contact_by_masks")]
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
    draw.rectangle((0, 938, WIDTH, HEIGHT), fill=(232, 239, 243))
    draw.text((24, 950), f"Any mouth geom min gap: {any_gap * 10:.3f} mm    |    Distal labrum collision gap: {distal_gap * 10:.3f} mm",
              font=font(20, True), fill=INK)
    draw.ellipse((24, 982, 46, 1004), fill=contact_color, outline=(24, 33, 42), width=2)
    draw.text((58, 982), f"Nearest: {chosen_geom} ({measured_gap * 10:+.3f} mm) | tip {float(diag['proboscis_tip_surface_gap_cm']) * 10:+.3f} mm | {mouth_state}",
              font=font(16, True), fill=(43, 60, 71))
    draw.text((24, 1011), f"Proboscis motor {motor:.1f} Hz    extension cmd {ext:.3f}    |    thorax pitch vs fruit tangent {pitch_deg:+.1f}°",
              font=font(16), fill=(43, 60, 71))
    draw.text((24, 1040), f"MOUTH qpos: {joint_values}    |    cumulative distal compressive contact during extension: {feed_seconds:.4f} s",
              font=font(15), fill=(43, 60, 71))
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
    ruler_x, ruler_y = WIDTH - 250, 900
    draw.line((ruler_x, ruler_y, ruler_x + ruler_px, ruler_y), fill=(25, 37, 45), width=6)
    draw.line((ruler_x, ruler_y - 9, ruler_x, ruler_y + 9), fill=(25, 37, 45), width=3)
    draw.line((ruler_x + ruler_px, ruler_y - 9, ruler_x + ruler_px, ruler_y + 9), fill=(25, 37, 45), width=3)
    draw.text((ruler_x, 907), "1 mm at focus plane", font=font(13, True), fill=(25, 37, 45))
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
                                                    posture_command_rows[nearest_index(command_times, sim_time)])))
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
                                posture_command_rows[nearest_index(command_times, sim_time)])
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--preview-only", action="store_true", help="render landing/COME camera-check stills only")
    parser.add_argument("--conditions", nargs="+", choices=CONDS, default=list(CONDS))
    parser.add_argument("--analysis-only", action="store_true", help="refresh JSON analysis while retaining existing decoded review video")
    args = parser.parse_args()
    model = mujoco.MjModel.from_xml_path(str(MODEL_XML))
    if model.nq != 109:
        raise RuntimeError(f"unexpected exported model qpos width: {model.nq}")
    results: dict[str, dict[str, Any]] = {}
    raw: dict[str, dict[str, Any]] = {}
    conditions = tuple(args.conditions)
    for condition in conditions:
        folder = REPORT / condition
        settings = read_json(folder / "settings.json")
        inventory = read_json(folder / "mouth_geom_inventory.json")
        diagnostics = read_diagnostics(folder / "mouth_diagnostics.csv")
        qpos_rows = read_csv(folder / "qpos_100hz.csv")
        posture_command_rows = read_csv(folder / "posture_actuator_commands.csv")
        events = events_from(folder / "state_events.csv")
        result = analyze_condition(condition, diagnostics, qpos_rows, settings, inventory, events)
        existing_comparison = folder / "mouth_comparison.json"
        if args.analysis_only and existing_comparison.is_file():
            existing_payload = read_json(existing_comparison)
            for artifact_key in ("review_video", "camera_check"):
                if artifact_key in existing_payload:
                    result[artifact_key] = existing_payload[artifact_key]
        result["settings"] = settings
        result["source_sha256"] = {name: sha256(folder / name) for name in
                                   ("settings.json", "initial_state.json", "mouth_geom_inventory.json",
                                    "mouth_diagnostics.csv", "qpos_100hz.csv", "state_events.csv")}
        result["paths"] = {name: str((folder / name).relative_to(ROOT)).replace("\\", "/") for name in
                           ("settings.json", "initial_state.json", "mouth_geom_inventory.json",
                            "mouth_diagnostics.csv", "qpos_100hz.csv", "state_events.csv")}
        results[condition] = result
        raw[condition] = {"diagnostics": diagnostics, "qpos": qpos_rows, "posture_commands": posture_command_rows,
                          "settings": settings, "inventory": inventory}
    reference = results[conditions[0]]["event_times_s"]
    landing = reference.get("ATERRIZA") or 2.7764
    come = reference.get("COME") or 4.619
    duration = min(results[c]["duration_s"] for c in conditions)
    marks, frame_times = compose_timeline(landing, come, duration)
    pair = analyze_pair(results) if "baseline" in conditions and len(conditions) > 1 else None
    for condition in conditions:
        results[condition]["paired_comparison"] = pair
        results[condition]["_runtime_diagnostics"] = raw[condition]["diagnostics"]
        if args.analysis_only:
            pass
        elif args.preview_only:
            results[condition]["camera_check"] = make_condition_video(
                condition, model, results[condition], raw[condition]["diagnostics"], raw[condition]["qpos"],
                raw[condition]["posture_commands"],
                raw[condition]["settings"], raw[condition]["inventory"], marks, frame_times, preview_only=True)
        else:
            results[condition]["review_video"] = make_condition_video(
                condition, model, results[condition], raw[condition]["diagnostics"], raw[condition]["qpos"],
                raw[condition]["posture_commands"],
                raw[condition]["settings"], raw[condition]["inventory"], marks, frame_times)
        out = REPORT / condition / "mouth_comparison.json"
        results[condition].pop("_runtime_diagnostics", None)
        out.write_text(json.dumps(results[condition], indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                       encoding="utf-8")
    print(json.dumps({c: {"contact": results[c]["contacts"], "mouth_gaps": results[c]["mouth_gaps_cm"],
                          "events": results[c]["event_times_s"], "review": results[c].get("review_video"),
                          "camera_check": results[c].get("camera_check")}
                      for c in conditions}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
