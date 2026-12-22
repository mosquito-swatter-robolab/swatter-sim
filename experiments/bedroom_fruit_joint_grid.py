"""Post-landing 2-D joint grid on the validated bedroom-fruit-joints-04 branch.

The branch state, control tape and physics model are read from the validated
``bedroom-fruit-joints-04`` artifacts (baseline replay PASS, every-tick qpos /
qvel / distal-gap error 0.0).  Starting from that exact post-landing state
(COME + proboscis extension + apple leg support), only the position targets of
``femur_T1_right`` and ``tibia_T1_left`` are offset by a grid of deltas inside
the actuator/joint limits.  Every other recorded control stays untouched.

Primary metric is the same as 04: mean over the recorded extension ticks of the
nearer of the two distal labrum collision geoms' signed clearance to the
virtual apple.  A coarse grid is followed by one refinement ring around the
coarse minimum; the best cell is fixed as the joint pair and replayed as a
recorded condition for the original closed-loop controller.

No arm/robot is present or actuated, no external force is applied, and nothing
under the 04 report is written.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "reports" / "bedroom-fruit-joints-04"
OUTPUT = ROOT / "reports" / "bedroom-fruit-joints-05"

CTRL_DT = 0.0002
PHYS_DT = 0.00005
STEPS = 4
APPLE = "giant_apple"
DISTAL = ("walker/labrum_left_lower_collision", "walker/labrum_right_lower_collision")
TIP_TOKENS = ("rostrum_collision", "haustellum_collision",
              "labrum_left_lower_collision", "labrum_right_lower_collision")
MOUTH_TOKENS = ("rostrum", "haustellum", "labrum", "labellum", "proboscis", "mouth")
MOUTH_ACTUATORS = ("rostrum", "haustellum_abduct", "haustellum", "labrum_left", "labrum_right")
GRID_JOINTS = ("femur_T1_right", "tibia_T1_left")
# Fractions of each joint's full feasible delta range from the post-landing
# baseline target to its actuator/joint limit.  0.0 is the control cell.
FRACTIONS = (0.0, 0.25, 0.50, 0.75, 1.00)
REFINE_FRACTION = 0.125


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_csv(path: Path, fields, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def cell_name(deltas: dict[str, float]) -> str:
    parts = []
    for joint in GRID_JOINTS:
        parts.append(f"{joint.split('_')[0]}_{float(deltas[joint]):.4f}".replace(".", "p"))
    return "_".join(parts)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--no-refine", action="store_true")
    parser.add_argument("--refine-rounds", type=int, default=1)
    args = parser.parse_args()
    source = args.source.resolve()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)

    model_path = source / "bedroom_giant_apple_livecompile.mjb"
    capture = source / "baseline_live"
    tape_path = capture / "baseline_control_tape.npz"
    state_path = capture / "switch_state.npz"
    live_diag_path = capture / "baseline_live" / "mouth_diagnostics.csv"
    for path in (model_path, tape_path, state_path, live_diag_path):
        if not path.is_file():
            raise FileNotFoundError(path)

    model = mujoco.MjModel.from_binary_path(str(model_path))
    data = mujoco.MjData(model)
    tape = np.load(tape_path)
    ctrls = np.asarray(tape["ctrl"], float)
    live_qpos = np.asarray(tape["qpos_after"], float)
    live_qvel = np.asarray(tape["qvel_after"], float)
    live_times = np.asarray(tape["time_after_s"], float)
    state = np.asarray(np.load(state_path)["mj_state_integration"], float)
    spec = mujoco.mjtState.mjSTATE_INTEGRATION
    if len(state) != mujoco.mj_stateSize(model, spec):
        raise ValueError("mjSTATE_INTEGRATION size does not match compiled model")
    if ctrls.ndim != 2 or ctrls.shape[1] != model.nu:
        raise ValueError(f"control tape {ctrls.shape} vs model nu {model.nu}")
    if not (len(ctrls) == len(live_qpos) == len(live_qvel) == len(live_times)):
        raise ValueError("control tape rows differ")

    def aid(name: str) -> int:
        return int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "walker/" + name))

    def jid(name: str) -> int:
        return int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "walker/" + name))

    apple_id = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, APPLE))
    apple_center = np.asarray(model.geom_pos[apple_id], float).copy()
    apple_radius = float(model.geom_size[apple_id, 0])
    geom_names = {gid: (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or f"geom_{gid}")
                  for gid in range(model.ngeom)}
    body_names = {bid: (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid) or "")
                  for bid in range(model.nbody)}
    mouth_ids = [gid for gid, name in geom_names.items()
                 if any(token in name.lower() for token in MOUTH_TOKENS)]
    distal_ids = {gid for gid in mouth_ids if geom_names[gid] in DISTAL}
    tip_ids = {gid for gid in mouth_ids
               if any(token in geom_names[gid].lower() for token in TIP_TOKENS)}
    masks = {geom_names[gid]: {"contype": int(model.geom_contype[gid]),
                               "conaffinity": int(model.geom_conaffinity[gid]),
                               "eligible_for_apple_contact_by_masks":
                                   bool((int(model.geom_contype[gid]) & int(model.geom_conaffinity[apple_id]))
                                        or (int(model.geom_contype[apple_id]) & int(model.geom_conaffinity[gid])))}
             for gid in mouth_ids}
    mouth_act_ids = {name: aid(name) for name in MOUTH_ACTUATORS}
    mouth_joint_addrs = {name: (int(model.jnt_qposadr[jid(name)]), int(model.jnt_dofadr[jid(name)]))
                         for name in MOUTH_ACTUATORS}
    joint_meta = {}
    for name in GRID_JOINTS:
        act, joint = aid(name), jid(name)
        joint_meta[name] = {"actuator_id": act, "joint_id": joint,
                            "actuator_ctrlrange": np.asarray(model.actuator_ctrlrange[act], float).tolist(),
                            "joint_range": np.asarray(model.jnt_range[joint], float).tolist(),
                            "joint_limited": bool(model.jnt_limited[joint]),
                            "qpos_address": int(model.jnt_qposadr[joint])}
    base_ctrl = np.asarray(ctrls[0], float)
    base_target = {name: float(base_ctrl[aid(name)]) for name in GRID_JOINTS}
    feasible = {name: float(joint_meta[name]["actuator_ctrlrange"][1] - base_target[name])
                for name in GRID_JOINTS}
    branch_time = float(live_times[0] - CTRL_DT)

    # Live per-tick distal gaps for the source-validation gate.
    live_gaps = {}
    with live_diag_path.open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            gaps = json.loads(row["mouth_geom_surface_gaps_cm_json"])
            live_gaps[float(row["sim_time_s"])] = (gaps.get(DISTAL[0], math.nan),
                                                   gaps.get(DISTAL[1], math.nan))

    def control_for(base: np.ndarray, deltas: dict[str, float]):
        ctrl = base.copy()
        applied = []
        for name in GRID_JOINTS:
            ix = aid(name)
            lo, hi = np.asarray(model.actuator_ctrlrange[ix], float)
            before = float(np.clip(ctrl[ix], lo, hi))
            desired = before + float(deltas.get(name, 0.0))
            after = float(np.clip(desired, lo, hi))
            ctrl[ix] = after
            applied.append({"actuator": name, "baseline_target_after_saturation": before,
                            "requested_delta_rad": float(deltas.get(name, 0.0)),
                            "applied_delta_rad": float(after - before),
                            "target_rad": after, "ctrlrange": [float(lo), float(hi)]})
        return ctrl, applied

    def replay(deltas: dict[str, float], record: bool, folder: Path | None):
        mujoco.mj_setState(model, data, state, spec)
        mujoco.mj_step1(model, data)
        initial = {"time_s": float(data.time),
                   "qpos": np.asarray(data.qpos, float).tolist(),
                   "qvel": np.asarray(data.qvel, float).tolist(),
                   "ctrl": np.asarray(data.ctrl, float).tolist()}
        near_gap, left_gap, right_gap, ext_cmd = [], [], [], []
        diag_rows, qpos_rows, contact_rows, state100 = [], [], [], []
        qpos_after, qvel_after = [], []
        max_external_force = 0.0
        limit_violation = 0.0
        applied_all = None
        for i, base in enumerate(ctrls):
            branch_ctrl, applied = control_for(base, deltas)
            if applied_all is None:
                applied_all = applied
            data.ctrl[:] = branch_ctrl
            for _ in range(STEPS):
                mujoco.mj_step2(model, data)
                mujoco.mj_step1(model, data)
            qpos_after.append(np.asarray(data.qpos, float).copy())
            qvel_after.append(np.asarray(data.qvel, float).copy())
            max_external_force = max(max_external_force,
                                     float(np.abs(data.xfrc_applied).max()),
                                     float(np.abs(data.qfrc_applied).max()))
            for name in GRID_JOINTS:
                qa = joint_meta[name]["qpos_address"]
                lo, hi = joint_meta[name]["joint_range"]
                q = float(data.qpos[qa])
                limit_violation = max(limit_violation, max(lo - q, q - hi, 0.0))
            t = float(data.time)
            gaps = {geom_names[gid]: float(mujoco.mj_geomDistance(model, data, gid, apple_id, 1e6, None))
                    for gid in mouth_ids}
            lgap, rgap = gaps[DISTAL[0]], gaps[DISTAL[1]]
            nearer = min(lgap, rgap)
            left_gap.append(lgap)
            right_gap.append(rgap)
            near_gap.append(nearer)
            ext = float(max(abs(branch_ctrl[mouth_act_ids[n]]) for n in ("labrum_left", "labrum_right")))
            ext_cmd.append(ext)
            mouth_contacts = []
            apple_names = set()
            support = False
            for ci in range(data.ncon):
                contact = data.contact[ci]
                g1, g2 = int(contact.geom1), int(contact.geom2)
                if apple_id not in (g1, g2):
                    continue
                other = g2 if g1 == apple_id else g1
                apple_names.add(geom_names[other])
                lname = geom_names[other].lower()
                if any(k in lname for k in ("tarsus", "claw", "tibia", "femur", "coxa")):
                    support = True
                if other not in mouth_ids:
                    continue
                efc = int(contact.efc_address)
                force = float(data.efc_force[efc]) if 0 <= efc < len(data.efc_force) else 0.0
                is_distal = other in distal_ids
                compressive = bool(is_distal and efc >= 0 and float(contact.dist) <= 0.0 and force > 1e-9)
                mouth_contacts.append({"geom1": geom_names[g1], "geom2": geom_names[g2],
                                       "dist_cm": float(contact.dist), "efc_address": efc,
                                       "normal_solver_force": force, "contact_dim": int(contact.dim),
                                       "distal_labrum": is_distal, "compressive_distal_contact": compressive})
                contact_rows.append({"sim_time_s": t, "tape_index": i, "geom": geom_names[other],
                                     "body": body_names[int(model.geom_bodyid[other])],
                                     "dist_cm": float(contact.dist), "efc_address": efc,
                                     "normal_solver_force": force, "contact_dim": int(contact.dim),
                                     "distal_labrum": is_distal, "compressive_distal_contact": compressive})
            distal_actual = any(c["distal_labrum"] for c in mouth_contacts)
            distal_force = any(c["compressive_distal_contact"] for c in mouth_contacts)
            if record:
                joints = {}
                for name in MOUTH_ACTUATORS:
                    qa, va = mouth_joint_addrs[name]
                    joints[name] = {"command": float(branch_ctrl[mouth_act_ids[name]]),
                                    "qpos": float(data.qpos[qa]), "qvel": float(data.qvel[va])}
                tip_gap = min((gaps[geom_names[gid]] for gid in tip_ids), default=math.inf)
                thorax_bid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "walker/thorax"))
                thorax = np.asarray(data.xpos[thorax_bid], float)
                mat = np.asarray(data.xmat[thorax_bid], float).reshape(3, 3)
                radial = thorax - apple_center
                radlen = float(np.linalg.norm(radial))
                normal = radial / radlen if radlen > 1e-12 else np.array([0.0, 0.0, 1.0])
                fwd = mat[:, 0]
                pn = float(np.dot(fwd, normal))
                pitch = math.atan2(pn, float(np.linalg.norm(fwd - pn * normal)))
                root = np.asarray(data.qpos[0:3], float)
                diag_rows.append({
                    "sim_time_s": t, "mode": "COME", "tape_index": i,
                    "proboscis_extension_command": ext,
                    "root_xyz_cm": json.dumps(root.tolist()),
                    "root_surface_gap_cm": float(np.linalg.norm(root - apple_center) - apple_radius),
                    "thorax_xyz_cm": json.dumps(thorax.tolist()),
                    "thorax_surface_gap_cm": radlen - apple_radius,
                    "thorax_pitch_vs_local_tangent_rad": pitch,
                    "proboscis_tip_surface_gap_cm": tip_gap,
                    "distal_left_labrum_gap_cm": lgap, "distal_right_labrum_gap_cm": rgap,
                    "mouth_geom_surface_gaps_cm_json": json.dumps(gaps, separators=(",", ":")),
                    "mouth_geom_contact_pairs_json": json.dumps(
                        [[APPLE, c["geom2"] if c["geom1"] == APPLE else c["geom1"]] for c in mouth_contacts],
                        separators=(",", ":")),
                    "mouth_apple_solver_contacts_json": json.dumps(mouth_contacts, separators=(",", ":")),
                    "all_apple_contact_geom_names_json": json.dumps(sorted(apple_names), separators=(",", ":")),
                    "mouth_geom_collision_masks_json": json.dumps(masks, separators=(",", ":")),
                    "distal_labrum_actual_contact": distal_actual,
                    "distal_labrum_compressive_contact": distal_force,
                    "feeding_proxy_contact_during_extension": bool(ext > 0 and distal_force),
                    "apple_leg_support_contact": support,
                    "proboscis_motor_rate_hz": 0.0,
                    "mouth_joint_command_actual_qpos_qvel_json": json.dumps(joints, separators=(",", ":")),
                })
                if i % 50 == 0:
                    state100.append({"sim_time_s": t, "tape_sample_index": i,
                                     "full_qpos_json": json.dumps(np.asarray(data.qpos, float).tolist(),
                                                                  separators=(",", ":")),
                                     "full_qvel_json": json.dumps(np.asarray(data.qvel, float).tolist(),
                                                                  separators=(",", ":"))})
        near_gap = np.asarray(near_gap, float)
        ext_cmd = np.asarray(ext_cmd, float)
        summary = {
            "condition": cell_name(deltas),
            "requested_deltas_rad": {k: float(deltas.get(k, 0.0)) for k in GRID_JOINTS},
            "applied_targets": applied_all,
            "extension_ticks": int((ext_cmd > 0).sum()),
            "scored_ticks": int(len(near_gap)),
            "mean_nearer_distal_gap_mm": float(near_gap.mean() * 10.0),
            "mean_nearer_distal_gap_extension_only_mm": float(near_gap[ext_cmd > 0].mean() * 10.0)
            if (ext_cmd > 0).any() else None,
            "min_nearer_distal_gap_mm": float(near_gap.min() * 10.0),
            "mean_left_distal_gap_mm": float(np.mean(left_gap) * 10.0),
            "mean_right_distal_gap_mm": float(np.mean(right_gap) * 10.0),
            "distal_contact_ticks": int(sum(bool(r.get("distal_labrum_actual_contact")) for r in diag_rows))
            if record else None,
            "distal_compressive_ticks": int(sum(bool(r.get("distal_labrum_compressive_contact")) for r in diag_rows))
            if record else None,
            "mouth_contact_ticks": len(contact_rows),
            "max_abs_normal_solver_force": float(max((r["normal_solver_force"] for r in contact_rows), default=0.0)),
            "max_abs_external_force": max_external_force,
            "max_joint_limit_violation_rad": limit_violation,
            "branch_time_s": branch_time,
            "first_time_s": float(live_times[0]),
            "last_time_s": float(live_times[-1]),
        }
        arrays = {"qpos_after": np.asarray(qpos_after, float), "qvel_after": np.asarray(qvel_after, float)}
        if record and folder is not None:
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "initial_state.json").write_text(json.dumps(initial, indent=2), encoding="utf-8")
            write_csv(folder / "mouth_diagnostics.csv", list(diag_rows[0].keys()), diag_rows)
            write_csv(folder / "qpos_100hz.csv", list(state100[0].keys()), state100)
            write_csv(folder / "contact_force_log.csv",
                      ["sim_time_s", "tape_index", "geom", "body", "dist_cm", "efc_address",
                       "normal_solver_force", "contact_dim", "distal_labrum",
                       "compressive_distal_contact"], contact_rows)
            write_csv(folder / "state_events.csv", ["sim_time_s", "event", "detail"],
                      [{"sim_time_s": branch_time, "event": "branch_start",
                        "detail": "validated 04 post-landing COME/extension/support state"}])
            cfg = {
                "condition": summary["condition"],
                "seed": 0,
                "branch_type": "post-landing offline MuJoCo tape replay from the validated 04 switch state; "
                                "original clipped control tape with only the two grid actuator targets offset",
                "grid_joints": list(GRID_JOINTS),
                "requested_deltas_rad": summary["requested_deltas_rad"],
                "applied_targets": applied_all,
                "joint_meta": joint_meta,
                "source": {
                    "report": str(source.relative_to(ROOT)).replace("\\", "/"),
                    "switch_state": "../baseline_live/switch_state.npz",
                    "switch_state_sha256": sha256(state_path),
                    "control_tape": "../baseline_live/baseline_control_tape.npz",
                    "control_tape_sha256": sha256(tape_path),
                    "model_mjb": "../bedroom_giant_apple_livecompile.mjb",
                    "model_mjb_sha256": sha256(model_path),
                },
                "branch_time_s": branch_time,
                "duration_s": float(live_times[-1] - live_times[0] + CTRL_DT),
                "control_dt_s": CTRL_DT, "physics_dt_s": PHYS_DT, "substeps_per_control": STEPS,
                "dm_control_legacy_step": True,
                "physics_step_sequence": "restore mjSTATE_INTEGRATION; mj_step1; per control tick 4 x (mj_step2; mj_step1)",
                "fruit": {"geom": APPLE, "center_model_units": apple_center.tolist(),
                          "radius_model_units": apple_radius},
                "scoring": "nearer of the two distal labrum collision geoms' mj_geomDistance to the apple, "
                           "mean over recorded extension ticks (same metric as 04)",
                "robot": "off: the bedroom scene contains no arm/robot actuators; none are commanded",
                "external_forces": "none applied; xfrc_applied and qfrc_applied are checked every tick",
                "mouth_proboscis_control_untouched": True,
            }
            (folder / "settings.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
            (folder / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return summary, arrays

    # --- Gate: the reused 04 branch state must reproduce the live baseline ---
    print("validating reused 04 branch state ...", flush=True)
    baseline_summary, baseline_arrays = replay({k: 0.0 for k in GRID_JOINTS}, True, output / "grid" / cell_name(
        {k: 0.0 for k in GRID_JOINTS}))
    qerr = np.max(np.abs(baseline_arrays["qpos_after"] - live_qpos), axis=1)
    verr = np.max(np.abs(baseline_arrays["qvel_after"] - live_qvel), axis=1)
    base_diag = list(csv.DictReader((output / "grid" / cell_name({k: 0.0 for k in GRID_JOINTS}) /
                                     "mouth_diagnostics.csv").open(newline="", encoding="utf-8")))
    gap_errors = []
    for row in base_diag:
        t = float(row["sim_time_s"])
        if t not in live_gaps:
            continue
        gaps = json.loads(row["mouth_geom_surface_gaps_cm_json"])
        for name, live_value in zip(DISTAL, live_gaps[t]):
            gap_errors.append(abs((gaps[name] - live_value) * 10.0))
    gap_errors = np.asarray(gap_errors, float)
    validation = {
        "status": "PASS" if (len(base_diag) == len(ctrls) and float(qerr.max()) < 1e-8
                             and float(verr.max()) < 1e-8 and float(gap_errors.max()) < 1e-6) else "FAILED",
        "source_report": str(source.relative_to(ROOT)).replace("\\", "/"),
        "source_04_baseline_replay_validation": json.loads(
            (source / "baseline_replay_validation.json").read_text(encoding="utf-8")),
        "ticks": int(len(ctrls)),
        "max_abs_qpos_error_every_tick": float(qerr.max()),
        "max_abs_qvel_error_every_tick": float(verr.max()),
        "max_abs_distal_gap_error_mm": float(gap_errors.max()),
        "baseline_mean_nearer_distal_gap_mm": baseline_summary["mean_nearer_distal_gap_mm"],
        "thresholds": {"max_abs_qpos_qvel_error": 1e-8, "max_abs_distal_gap_error_mm": 1e-6},
        "model_mjb_sha256": sha256(model_path),
        "control_tape_sha256": sha256(tape_path),
        "switch_state_sha256": sha256(state_path),
    }
    (output / "source_validation.json").write_text(json.dumps(validation, indent=2), encoding="utf-8")
    if validation["status"] != "PASS":
        raise RuntimeError("reused 04 branch state failed validation; grid not scored")
    print(f"branch state PASS; baseline mean nearer gap {baseline_summary['mean_nearer_distal_gap_mm']:.6f} mm",
          flush=True)

    results = {cell_name({k: 0.0 for k in GRID_JOINTS}): baseline_summary}
    cells = []
    for femur_fraction in FRACTIONS:
        for tibia_fraction in FRACTIONS:
            cells.append({"femur_T1_right": round(femur_fraction * feasible["femur_T1_right"], 6),
                          "tibia_T1_left": round(tibia_fraction * feasible["tibia_T1_left"], 6)})
    for cell in cells:
        name = cell_name(cell)
        if name in results:
            continue
        summary, _ = replay(cell, True, output / "grid" / name)
        results[name] = summary
        print(f"{name}: mean nearer gap {summary['mean_nearer_distal_gap_mm']:.6f} mm", flush=True)

    def best_of(names):
        return min(names, key=lambda n: (results[n]["mean_nearer_distal_gap_mm"],
                                         results[n]["min_nearer_distal_gap_mm"], n))

    coarse_best = best_of([cell_name(c) for c in cells])
    refine_cells = []
    refine_step = {name: REFINE_FRACTION * feasible[name] for name in GRID_JOINTS}
    if not args.no_refine:
        best_cell = next(c for c in cells if cell_name(c) == coarse_best)
        for df in (-refine_step["femur_T1_right"], 0.0, refine_step["femur_T1_right"]):
            for dt in (-refine_step["tibia_T1_left"], 0.0, refine_step["tibia_T1_left"]):
                if df == 0.0 and dt == 0.0:
                    continue
                cand = {"femur_T1_right": round(min(max(0.0, best_cell["femur_T1_right"] + df),
                                                   feasible["femur_T1_right"]), 6),
                        "tibia_T1_left": round(min(max(0.0, best_cell["tibia_T1_left"] + dt),
                                                   feasible["tibia_T1_left"]), 6)}
                if cell_name(cand) not in results and cell_name(cand) not in {cell_name(c) for c in refine_cells}:
                    refine_cells.append(cand)
        for cell in refine_cells:
            name = cell_name(cell)
            summary, _ = replay(cell, True, output / "grid" / name)
            results[name] = summary
            print(f"{name}: mean nearer gap {summary['mean_nearer_distal_gap_mm']:.6f} mm", flush=True)

    all_cells = cells + refine_cells
    best_name = best_of([cell_name(c) for c in all_cells])
    best_cell = next(c for c in all_cells if cell_name(c) == best_name)
    control_name = cell_name({k: 0.0 for k in GRID_JOINTS})
    control_mean = results[control_name]["mean_nearer_distal_gap_mm"]
    # Reference replay of the pair fixed by 04; scored for comparison only, never selected.
    reference = {"femur_T1_right": 0.215, "tibia_T1_left": 0.265}
    reference_summary, _ = replay(reference, True, output / "reference_04_pair")
    # Independent repeat of the winning cell proves the replay is deterministic.
    repeat_summary, _ = replay(best_cell, True, output / "selected_grid_tape")
    deterministic = bool(repeat_summary["mean_nearer_distal_gap_mm"]
                         == results[best_name]["mean_nearer_distal_gap_mm"])
    decision = {
        "metric": "mean over recorded extension ticks of the nearer distal left/right labrum collision "
                  "signed clearance to the virtual apple (mm)",
        "control_cell": control_name,
        "control_mean_nearer_distal_gap_mm": control_mean,
        "coarse_grid": {"fractions_of_feasible_range": list(FRACTIONS),
                        "feasible_delta_range_rad": feasible,
                        "deltas_rad": {j: [round(f * feasible[j], 6) for f in FRACTIONS] for j in GRID_JOINTS}},
        "refinement_ring": {"fraction_step": REFINE_FRACTION,
                            "step_rad": refine_step} if refine_cells else None,
        "scored_cells": len(all_cells),
        "best_cell": best_name,
        "best_requested_deltas_rad": {j: float(best_cell[j]) for j in GRID_JOINTS},
        "best_targets_rad": {j: float(base_target[j] + best_cell[j]) for j in GRID_JOINTS},
        "best_at_joint_limit": {j: bool(abs(best_cell[j] - feasible[j]) < 1e-9) for j in GRID_JOINTS},
        "best_mean_nearer_distal_gap_mm": results[best_name]["mean_nearer_distal_gap_mm"],
        "best_min_nearer_distal_gap_mm": results[best_name]["min_nearer_distal_gap_mm"],
        "improvement_vs_control_mm": control_mean - results[best_name]["mean_nearer_distal_gap_mm"],
        "selection_rule": "lowest mean nearer distal gap over all scored cells; ties broken by lower minimum gap, "
                          "then cell name",
        "fixes_joint_pair": True,
        "selected_grid_tape": "selected_grid_tape",
        "deterministic_repeat_match": deterministic,
        "reference_04_selected_pair": {
            "requested_deltas_rad": reference,
            "mean_nearer_distal_gap_mm": reference_summary["mean_nearer_distal_gap_mm"],
            "min_nearer_distal_gap_mm": reference_summary["min_nearer_distal_gap_mm"],
            "role": "04 pair replayed on the same grid metric for comparison; excluded from selection",
        },
        "all_cells_within_joint_limits": bool(max(r["max_joint_limit_violation_rad"] for r in results.values()) == 0.0),
        "max_abs_external_force_all_cells": float(max(r["max_abs_external_force"] for r in results.values())),
    }
    (output / "grid_decision.json").write_text(json.dumps(decision, indent=2), encoding="utf-8")

    rows = []
    for cell in all_cells:
        name = cell_name(cell)
        rows.append({"cell": name,
                     "femur_T1_right_delta_rad": cell["femur_T1_right"],
                     "tibia_T1_left_delta_rad": cell["tibia_T1_left"],
                     **{k: v for k, v in results[name].items()
                        if k in ("mean_nearer_distal_gap_mm", "min_nearer_distal_gap_mm",
                                 "mean_left_distal_gap_mm", "mean_right_distal_gap_mm",
                                 "mean_nearer_distal_gap_extension_only_mm", "scored_ticks",
                                 "extension_ticks", "distal_contact_ticks", "distal_compressive_ticks",
                                 "mouth_contact_ticks", "max_abs_normal_solver_force",
                                 "max_abs_external_force", "max_joint_limit_violation_rad")}})
    rows.sort(key=lambda r: (r["mean_nearer_distal_gap_mm"], r["min_nearer_distal_gap_mm"]))
    write_csv(output / "grid_results.csv", list(rows[0].keys()), rows)

    femurs = sorted({r["femur_T1_right_delta_rad"] for r in rows})
    tibias = sorted({r["tibia_T1_left_delta_rad"] for r in rows})
    by_key = {(r["femur_T1_right_delta_rad"], r["tibia_T1_left_delta_rad"]): r for r in rows}
    matrix = []
    for femur in femurs:
        row = {"femur_T1_right_delta_rad": femur}
        for tibia in tibias:
            hit = by_key.get((femur, tibia))
            row[f"tibia_{tibia:.3f}"] = "" if hit is None else f"{hit['mean_nearer_distal_gap_mm']:.6f}"
        matrix.append(row)
    write_csv(output / "grid_matrix_mean_gap_mm.csv", list(matrix[0].keys()), matrix)
    print(f"best cell {best_name} mean {decision['best_mean_nearer_distal_gap_mm']:.6f} mm "
          f"(control {control_mean:.6f} mm, improvement {decision['improvement_vs_control_mm']:.6f} mm)",
          flush=True)
    print(json.dumps({"decision": str((output / "grid_decision.json").relative_to(ROOT))}), flush=True)


if __name__ == "__main__":
    main()
