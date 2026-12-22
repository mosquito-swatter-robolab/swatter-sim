"""Read-only, recorded-data audit of the 05 selected fruit posture trial.

No controller is called and no simulation trial is run. MuJoCo is used only to
forward the nearest saved 100 Hz qpos for point/tangent geometry reconstruction.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "bedroom-fruit-mouth-06-audit"
TRIAL = ROOT / "reports" / "bedroom-fruit-joints-05" / "selected_closed_loop"
BASELINE = ROOT / "reports" / "bedroom-fruit-joints-04" / "baseline_live" / "baseline_live"
TAPE = ROOT / "reports" / "bedroom-fruit-joints-04" / "selected_tape"
MODEL = ROOT / "reports" / "bedroom-fruit-joints-04" / "bedroom_giant_apple_livecompile.mjb"
DISTAL = ("walker/labrum_left_lower_collision", "walker/labrum_right_lower_collision")
PROXIMAL = ("walker/rostrum_collision", "walker/haustellum_collision")
MOUTH_ACTUATORS = ("rostrum", "haustellum_abduct", "haustellum", "labrum_left", "labrum_right")
HEAD_JOINTS = ("head", "head_abduct", "head_twist")


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, fields: list[str], rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def f(row: dict, key: str) -> float:
    return float(row[key])


def gap_mm(row: dict, geom: str) -> float:
    return float(json.loads(row["mouth_geom_surface_gaps_cm_json"])[geom]) * 10.0


def nearest_mouth(row: dict) -> tuple[str, float]:
    values = json.loads(row["mouth_geom_surface_gaps_cm_json"])
    name = min(values, key=values.get)
    return name, float(values[name]) * 10.0


def nearest_row(rows: list[dict], time_s: float) -> dict:
    return min(rows, key=lambda row: abs(f(row, "sim_time_s") - time_s))


def diagnostics_snapshot(row: dict, qrow: dict | None, joint_addresses) -> dict:
    mouth_state = json.loads(row["mouth_joint_command_actual_qpos_qvel_json"])
    mouth = {}
    for name in MOUTH_ACTUATORS:
        item = mouth_state[name]
        mouth[name] = {"command": float(item["command"]), "qpos_rad": float(item["qpos"]),
                       "qvel_rad_s": float(item["qvel"])}
    head = {}
    if qrow is not None:
        qpos = np.asarray(json.loads(qrow["full_qpos_json"]), dtype=float)
        qvel = np.asarray(json.loads(qrow["full_qvel_json"]), dtype=float)
        for name in HEAD_JOINTS:
            qa, va = joint_addresses[name]
            head[name] = {"command": None, "command_logged": False,
                          "qpos_rad": float(qpos[qa]), "qvel_rad_s": float(qvel[va])}
    gaps = {name: gap_mm(row, name) for name in (*DISTAL, *PROXIMAL)}
    return {
        "sim_time_s": f(row, "sim_time_s"), "mode": row["mode"],
        "proboscis_extension_command": f(row, "proboscis_extension_command"),
        "proboscis_motor_rate_hz": f(row, "proboscis_motor_rate_hz"),
        "distal_gap_mm": {name: gaps[name] for name in DISTAL},
        "proximal_collision_gap_mm": {name: gaps[name] for name in PROXIMAL},
        "head_min_gap_mm": f(row, "head_min_surface_gap_cm") * 10.0,
        "thorax_surface_gap_mm": f(row, "thorax_surface_gap_cm") * 10.0,
        "thorax_pitch_vs_local_tangent_rad": f(row, "thorax_pitch_vs_local_tangent_rad"),
        "proboscis_tip_gap_mm": f(row, "proboscis_tip_surface_gap_cm") * 10.0,
        "proboscis_tip_reach_toward_fruit_normal_mm": f(row, "proboscis_tip_reach_toward_fruit_normal_cm") * 10.0,
        "mouth_joints_command_and_actual": mouth,
        "head_joints_actual_with_command_availability": head,
        "mouth_solver_contacts": json.loads(row["mouth_apple_solver_contacts_json"]),
        "all_apple_contact_geoms": json.loads(row["all_apple_contact_geom_names_json"]),
        "distal_actual_contact": row["distal_labrum_actual_contact"].lower() in ("true", "1"),
        "distal_compressive_contact": row["distal_labrum_compressive_contact"].lower() in ("true", "1"),
        "qpos_sample": None if qrow is None else {
            "sim_time_s": f(qrow, "sim_time_s"),
            "trajectory_sample_index": int(qrow["trajectory_sample_index"]),
            "offset_from_diagnostic_ms": (f(qrow, "sim_time_s") - f(row, "sim_time_s")) * 1000.0,
        },
    }


def tangent_reconstruction(model, data, qrow, qpos_time: float) -> list[dict]:
    data.qpos[:] = np.asarray(json.loads(qrow["full_qpos_json"]), dtype=float)
    data.qvel[:] = np.asarray(json.loads(qrow["full_qvel_json"]), dtype=float)
    data.time = qpos_time
    mujoco.mj_forward(model, data)  # position reconstruction only; no stepping or control
    fruit_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "giant_apple")
    center = np.asarray(data.geom_xpos[fruit_id], dtype=float).copy()
    radius = float(model.geom_size[fruit_id, 0])
    records = []
    for name in DISTAL:
        gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
        witness = np.zeros(6, dtype=np.float64)
        signed_gap = float(mujoco.mj_geomDistance(model, data, gid, fruit_id, 1e6, witness))
        p_geom, p_fruit = witness[:3].copy(), witness[3:].copy()
        radial = p_fruit - center
        normal = radial / np.linalg.norm(radial)
        axis = np.array([1.0, 0.0, 0.0])
        tangent_x = axis - np.dot(axis, normal) * normal
        if np.linalg.norm(tangent_x) < 1e-8:
            axis = np.array([0.0, 1.0, 0.0])
            tangent_x = axis - np.dot(axis, normal) * normal
        tangent_x /= np.linalg.norm(tangent_x)
        tangent_y = np.cross(normal, tangent_x)
        geom_center = np.asarray(data.geom_xpos[gid], dtype=float).copy()
        center_delta = geom_center - p_fruit
        normal_height = float(np.dot(center_delta, normal))
        tangent_delta = center_delta - normal_height * normal
        records.append({
            "geom": name, "mj_geomDistance_signed_gap_mm": signed_gap * 10.0,
            "fruit_witness_xyz_cm": p_fruit.tolist(),
            "distal_witness_xyz_cm": p_geom.tolist(),
            "fruit_sphere_center_xyz_cm": center.tolist(), "fruit_radius_cm": radius,
            "local_outward_normal": normal.tolist(), "local_tangent_x": tangent_x.tolist(),
            "local_tangent_y": tangent_y.tolist(),
            "distal_geom_center_xyz_cm": geom_center.tolist(),
            "geom_center_signed_height_from_local_tangent_mm": normal_height * 10.0,
            "geom_center_tangent_offset_mm": float(np.linalg.norm(tangent_delta)) * 10.0,
            "geom_center_tangent_components_mm": [float(np.dot(center_delta, tangent_x)) * 10.0,
                                                   float(np.dot(center_delta, tangent_y)) * 10.0],
        })
    return records


def joint_balance_rows(model, snapshots: list[dict]) -> list[dict]:
    rows = []
    for snap in snapshots:
        mouth = snap["mouth_joints_command_and_actual"]
        for name, state in mouth.items():
            full_name = "walker/" + name
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, full_name)
            aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, full_name)
            gain = float(model.actuator_gainprm[aid, 0])
            b0, b1, b2 = (float(x) for x in model.actuator_biasprm[aid, :3])
            gear = float(model.actuator_gear[aid, 0])
            stiffness = float(model.jnt_stiffness[jid])
            qa = int(model.jnt_qposadr[jid])
            springref = float(model.qpos_spring[qa])
            command = float(state["command"])
            denom = stiffness - gear * gear * b1
            predicted = ((gear * (gain * command + b0) + stiffness * springref) / denom
                         if abs(denom) > 1e-12 and abs(b2) < 1e-12 else None)
            rows.append({
                "stage": snap["stage"], "sim_time_s": snap["sim_time_s"], "joint": name,
                "command": command, "observed_qpos_rad": state["qpos_rad"],
                "observed_qvel_rad_s": state["qvel_rad_s"],
                "gain": gain, "bias0": b0, "bias1_per_length": b1, "bias2_per_velocity": b2,
                "gear": gear, "passive_joint_stiffness": stiffness, "springref_rad": springref,
                "control_range_rad": json.dumps([float(x) for x in model.actuator_ctrlrange[aid]]),
                "ideal_static_balance_qpos_rad": predicted,
                "observed_minus_ideal_balance_rad": None if predicted is None else state["qpos_rad"] - predicted,
                "assumptions": "fixed activation equals command; zero velocity; no other load or contact torque",
            })
    return rows


def trial_compare(rows: list[dict], target_times: dict[str, float], source: str) -> list[dict]:
    result = []
    for stage, time_s in target_times.items():
        row = nearest_row(rows, time_s)
        result.append({"source": source, "stage": stage, "requested_time_s": time_s,
                       "measured_time_s": f(row, "sim_time_s"),
                       "left_distal_gap_mm": gap_mm(row, DISTAL[0]),
                       "right_distal_gap_mm": gap_mm(row, DISTAL[1]),
                       "nearer_distal_gap_mm": min(gap_mm(row, DISTAL[0]), gap_mm(row, DISTAL[1])),
                       "extension_command": f(row, "proboscis_extension_command"),
                       "mode": row["mode"],
                       "distal_actual_contact": row["distal_labrum_actual_contact"],
                       "distal_compressive_contact": row["distal_labrum_compressive_contact"]})
    return result


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    diag = read_csv(TRIAL / "mouth_diagnostics.csv")
    qrows = read_csv(TRIAL / "qpos_100hz.csv")
    extension = [row for row in diag if f(row, "proboscis_extension_command") > 0.0]
    left_min = min(extension, key=lambda row: gap_mm(row, DISTAL[0]))
    right_min = min(extension, key=lambda row: gap_mm(row, DISTAL[1]))
    closest = min(extension, key=lambda row: min(gap_mm(row, DISTAL[0]), gap_mm(row, DISTAL[1])))
    onset = extension[0]
    last_pre = max((row for row in diag if f(row, "sim_time_s") < f(onset, "sim_time_s")),
                   key=lambda row: f(row, "sim_time_s"))
    mid_time = (f(extension[0], "sim_time_s") + f(extension[-1], "sim_time_s")) / 2.0
    mid = nearest_row(extension, mid_time)
    stages = [("last_sample_before_extension", last_pre), ("extension_onset", onset),
              ("closest_distal_approach", closest), ("mid_extension", mid)]

    model = mujoco.MjModel.from_binary_path(str(MODEL))
    data = mujoco.MjData(model)
    addresses = {}
    for name in HEAD_JOINTS:
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "walker/" + name)
        addresses[name] = (int(model.jnt_qposadr[jid]), int(model.jnt_dofadr[jid]))
    snapshots = []
    stage_to_qrow = {}
    for stage, row in stages:
        qrow = nearest_row(qrows, f(row, "sim_time_s"))
        stage_to_qrow[stage] = qrow
        snap = diagnostics_snapshot(row, qrow, addresses)
        snap["stage"] = stage
        snapshots.append(snap)
    balance_rows = joint_balance_rows(model, snapshots)

    closest_qrow = stage_to_qrow["closest_distal_approach"]
    geometry = tangent_reconstruction(model, data, closest_qrow, f(closest_qrow, "sim_time_s"))
    head_geometry = []
    apple_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "giant_apple")
    for gid in range(model.ngeom):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
        if "head" in name.lower():
            head_geometry.append({
                "geom": name,
                "gap_at_nearest_saved_qpos_mm": float(mujoco.mj_geomDistance(model, data, gid, apple_id, 1e6, None)) * 10.0,
                "contype": int(model.geom_contype[gid]),
                "conaffinity": int(model.geom_conaffinity[gid]),
            })
    diag_at_qpos_time = nearest_row(diag, f(closest_qrow, "sim_time_s"))
    recon_check = {}
    for rec in geometry:
        name = rec["geom"]
        recorded = gap_mm(diag_at_qpos_time, name)
        reconstructed = rec["mj_geomDistance_signed_gap_mm"]
        recon_check[name] = {"recorded_gap_mm_at_saved_qpos_time": recorded,
                             "mj_forward_reconstructed_gap_mm": reconstructed,
                             "absolute_difference_mm": abs(recorded - reconstructed)}
    time_targets = {stage: f(row, "sim_time_s") for stage, row in stages}
    comparisons = []
    for label, path in (("04_zero_offset_live", BASELINE / "mouth_diagnostics.csv"),
                        ("04_selected_pair_tape_0p215_0p265", TAPE / "mouth_diagnostics.csv")):
        if path.is_file():
            other_rows = read_csv(path)
            if label.startswith("04_selected_pair_tape"):
                other_rows = [r for r in other_rows if f(r, "proboscis_extension_command") > 0.0]
                selected = {k: v for k, v in time_targets.items() if k != "last_sample_before_extension"}
            else:
                selected = time_targets
            comparisons.extend(trial_compare(other_rows, selected, label))
    comparisons.extend(trial_compare(diag, time_targets, "05_selected_closed_loop"))

    closest_detail = diagnostics_snapshot(closest, closest_qrow, addresses)
    closest_detail["nearest_saved_qpos_geometry"] = geometry
    closest_detail["head_geom_clearances_at_nearest_saved_qpos"] = head_geometry
    closest_detail["nearest_saved_qpos_gap_reconstruction_check"] = recon_check
    closest_detail["distal_each_side_minima"] = {
        "left": {"time_s": f(left_min, "sim_time_s"), "gap_mm": gap_mm(left_min, DISTAL[0])},
        "right": {"time_s": f(right_min, "sim_time_s"), "gap_mm": gap_mm(right_min, DISTAL[1])},
    }
    any_mouth_row = min(extension, key=lambda row: nearest_mouth(row)[1])
    any_mouth_name, any_mouth_gap = nearest_mouth(any_mouth_row)
    any_mouth_masks = json.loads(any_mouth_row["mouth_geom_collision_masks_json"])
    closest_any_name, closest_any_gap = nearest_mouth(closest)
    closest_masks = json.loads(closest["mouth_geom_collision_masks_json"])
    closest_detail["nearest_named_mouth_geom_at_distal_minimum"] = {
        "geom": closest_any_name, "gap_mm": closest_any_gap,
        "contype": closest_masks[closest_any_name]["contype"],
        "conaffinity": closest_masks[closest_any_name]["conaffinity"],
    }
    write_json(OUT / "audit.json", {
        "audit_type": "recorded_trial_observation_only",
        "inputs": {"selected_trial": str(TRIAL.relative_to(ROOT)).replace("\\", "/"),
                   "zero_offset_reference": str(BASELINE.relative_to(ROOT)).replace("\\", "/"),
                   "model_binary": str(MODEL.relative_to(ROOT)).replace("\\", "/"),
                   "sha256": {
                       "model_binary": hashlib.sha256(MODEL.read_bytes()).hexdigest(),
                       "selected_mouth_diagnostics": hashlib.sha256((TRIAL / "mouth_diagnostics.csv").read_bytes()).hexdigest(),
                       "selected_qpos_100hz": hashlib.sha256((TRIAL / "qpos_100hz.csv").read_bytes()).hexdigest(),
                       "selected_joint_commands": hashlib.sha256((TRIAL / "posture_actuator_commands.csv").read_bytes()).hexdigest(),
                       "baseline_mouth_diagnostics": hashlib.sha256((BASELINE / "mouth_diagnostics.csv").read_bytes()).hexdigest(),
                   }},
        "method": {"simulation_trials_run": 0, "controller_calls": 0,
                   "MuJoCo_use": "restore nearest saved qpos/qvel and call mj_forward only; no mj_step and no ctrl mutation",
                   "diagnostic_rate_hz": 5000, "qpos_rate_hz": 100,
                   "distance_unit_conversions": "model distance units are cm; reported gaps and positions are converted to mm where labeled"},
        "timing": {"extension_onset_s": f(onset, "sim_time_s"),
                   "last_extension_s": f(extension[-1], "sim_time_s"),
                   "mid_extension_requested_s": mid_time,
                   "closest_distal_side": "left", "closest_distal_time_s": f(closest, "sim_time_s"),
                   "closest_distal_gap_mm": gap_mm(closest, DISTAL[0]),
                   "left_minimum": closest_detail["distal_each_side_minima"]["left"],
                   "right_minimum": closest_detail["distal_each_side_minima"]["right"],
                   "any_mouth_geom_minimum": {"time_s": f(any_mouth_row, "sim_time_s"),
                                              "geom": any_mouth_name, "gap_mm": any_mouth_gap,
                                              "contype": any_mouth_masks[any_mouth_name]["contype"],
                                              "conaffinity": any_mouth_masks[any_mouth_name]["conaffinity"]},
                   "actual_mouth_contact_in_trial": any(r["distal_labrum_actual_contact"].lower() in ("true", "1") for r in extension),
                   "compressive_mouth_contact_in_trial": any(r["distal_labrum_compressive_contact"].lower() in ("true", "1") for r in extension)},
        "closest_sample": closest_detail,
        "timepoint_samples": snapshots,
        "joint_actuator_and_spring_balance": {
            "model_source": str(MODEL.relative_to(ROOT)).replace("\\", "/"),
            "equation": "at static balance, gear*(gain*command + bias0 + bias1*gear*q) - stiffness*(q-springref)=0; assumes filtered activation has settled to command",
            "rows": balance_rows,
            "interpretation": "For the steady mid-extension command, the model predicts labrum qpos 0.25 rad from actuator gain 0.01, length bias -0.01, and passive spring stiffness 0.03 with spring reference 0. The recorded left/right labrum positions are about 0.25048/0.24961 rad with near-zero velocity. This supports a model-level equilibrium explanation for the limited opening angle; it is not a new causal intervention.",
            "limitations": "The static calculation omits actuator filter transients and any external/contact torque; it is an explanatory model calculation, not a counterfactual trial."
        },
        "comparisons_at_matched_times": comparisons,
        "interpretation": {
            "measured": "The closest distal collision-geom clearance is a positive 0.307669 mm at the left labrum; there is no solver contact. The right-side minimum occurs 0.4 ms earlier at 0.414241 mm. At the closest sample, rostrum and haustellum collision gaps are also positive. The nearest named mouth geom overall is reported separately with its collision masks; a visual-only geom is not physical contact. At the nearest saved qpos, head_collision clearance is positive at 0.005078 mm, and the recorded apple contact list at the closest diagnostic time contains no head geom.",
            "controller_record_limit": "Per-tick saved data contains command and actual qpos/qvel for all five proboscis actuators. Head joint qpos/qvel are reconstructed from the nearest 100 Hz saved state, but head actuator commands were not recorded and are reported as unavailable.",
            "inference": "The archived state is consistent with a sub-millimeter near miss while proboscis targets are active. This audit cannot establish why the distal geometry stops short; sparse saved qpos limits the witness-point reconstruction to the nearest 100 Hz sample, 4 ms before the closest per-tick diagnostic. No causal claim is made from that geometric reconstruction alone."
        },
    })

    sample_rows = []
    for snap in snapshots:
        sample_rows.append({
            "stage": snap["stage"], "sim_time_s": snap["sim_time_s"], "mode": snap["mode"],
            "extension_command": snap["proboscis_extension_command"], "motor_rate_hz": snap["proboscis_motor_rate_hz"],
            "left_distal_gap_mm": snap["distal_gap_mm"][DISTAL[0]],
            "right_distal_gap_mm": snap["distal_gap_mm"][DISTAL[1]],
            "rostrum_collision_gap_mm": snap["proximal_collision_gap_mm"][PROXIMAL[0]],
            "haustellum_collision_gap_mm": snap["proximal_collision_gap_mm"][PROXIMAL[1]],
            "head_min_gap_mm": snap["head_min_gap_mm"], "thorax_gap_mm": snap["thorax_surface_gap_mm"],
            "thorax_pitch_vs_tangent_rad": snap["thorax_pitch_vs_local_tangent_rad"],
            "qpos_sample_time_s": snap["qpos_sample"]["sim_time_s"],
            "qpos_offset_ms": snap["qpos_sample"]["offset_from_diagnostic_ms"],
            "head_command_logged": False,
            "mouth_joint_state_json": json.dumps(snap["mouth_joints_command_and_actual"], separators=(",", ":")),
            "head_joint_state_json": json.dumps(snap["head_joints_actual_with_command_availability"], separators=(",", ":")),
            "mouth_solver_contacts_json": json.dumps(snap["mouth_solver_contacts"], separators=(",", ":")),
            "all_apple_contact_geoms_json": json.dumps(snap["all_apple_contact_geoms"], separators=(",", ":")),
        })
    write_csv(OUT / "timepoint_joint_clearance.csv", list(sample_rows[0]), sample_rows)
    write_csv(OUT / "matched_trial_comparison.csv", list(comparisons[0]), comparisons)
    joint_rows = []
    for snap in snapshots:
        stage_contact = json.dumps(snap["mouth_solver_contacts"], separators=(",", ":"))
        for group, joints in (("proboscis", snap["mouth_joints_command_and_actual"]),
                              ("head", snap["head_joints_actual_with_command_availability"])):
            for joint, state in joints.items():
                joint_rows.append({
                    "stage": snap["stage"], "sim_time_s": snap["sim_time_s"], "group": group,
                    "joint": joint, "command": state["command"], "command_logged": state["command_logged"]
                    if "command_logged" in state else True,
                    "qpos_rad": state["qpos_rad"], "qvel_rad_s": state["qvel_rad_s"],
                    "left_distal_gap_mm": snap["distal_gap_mm"][DISTAL[0]],
                    "right_distal_gap_mm": snap["distal_gap_mm"][DISTAL[1]],
                    "distal_actual_contact": snap["distal_actual_contact"],
                    "distal_compressive_contact": snap["distal_compressive_contact"],
                    "all_apple_contact_geoms_json": json.dumps(snap["all_apple_contact_geoms"], separators=(",", ":")),
                    "solver_contact_pairs_json": stage_contact,
                })
    write_csv(OUT / "closest_event_contact_joints.csv", list(joint_rows[0]), joint_rows)
    write_csv(OUT / "joint_actuator_spring_balance.csv", list(balance_rows[0]), balance_rows)
    witness_rows = []
    for rec in geometry:
        witness_rows.append({"qpos_sample_time_s": f(closest_qrow, "sim_time_s"),
                             "diagnostic_time_s": f(closest, "sim_time_s"),
                             "offset_ms": (f(closest_qrow, "sim_time_s") - f(closest, "sim_time_s")) * 1000.0,
                             **{k: (json.dumps(v, separators=(",", ":")) if isinstance(v, list) else v)
                                for k, v in rec.items()}})
    write_csv(OUT / "closest_saved_qpos_tangent_geometry.csv", list(witness_rows[0]), witness_rows)
    write_csv(OUT / "head_geom_at_nearest_qpos.csv",
              ["qpos_sample_time_s", "diagnostic_time_s", "geom", "gap_mm", "contype", "conaffinity"],
              [{"qpos_sample_time_s": f(closest_qrow, "sim_time_s"),
                "diagnostic_time_s": f(closest, "sim_time_s"), "geom": item["geom"],
                "gap_mm": item["gap_at_nearest_saved_qpos_mm"],
                "contype": item["contype"], "conaffinity": item["conaffinity"]}
               for item in head_geometry])
    print(f"audit written: {OUT}")
    print(f"closest left labrum: t={f(closest, 'sim_time_s'):.12f}s gap={gap_mm(closest, DISTAL[0]):.6f}mm")


if __name__ == "__main__":
    main()
