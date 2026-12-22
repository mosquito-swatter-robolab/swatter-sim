"""Reproduce the missing bedroom-fruit-joints-05 pilot in a separate folder.

The original pilot (CF=[0,.15,.30,.45,.60], CT=[0,.25,.50,.75,1.0], refine
absolute 0.075/0.125 rad) was not present under reports/ or the usual temporary
and session locations, so this wrapper reproduces it from the validated
``bedroom-fruit-joints-04`` snapshot.  It never writes under 04 or 05.

The physics/replay block is copied from ``bedroom_fruit_joint_grid.py`` so the
validated 04 branch state, control tape and scoring metric are identical.  Only
the pilot grid, the refinement rule and the output/report paths differ.
"""
from __future__ import annotations

import argparse
import csv
import ctypes
import json
import math
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "reports" / "bedroom-fruit-joints-04"
OUTPUT = ROOT / "reports" / "bedroom-fruit-joints-05-pilot"

sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "tools"))
import bedroom_fruit_joint_grid as base  # noqa: E402
import bedroom_fruit_joint_grid_review as grid_review  # noqa: E402
import bedroom_fruit_joints_review as jr  # noqa: E402

CTRL_DT = base.CTRL_DT
PHYS_DT = base.PHYS_DT
STEPS = base.STEPS
APPLE = base.APPLE
DISTAL = base.DISTAL
TIP_TOKENS = base.TIP_TOKENS
MOUTH_TOKENS = base.MOUTH_TOKENS
MOUTH_ACTUATORS = base.MOUTH_ACTUATORS
GRID_JOINTS = base.GRID_JOINTS
FEMUR_FRACTIONS = (0.0, 0.15, 0.30, 0.45, 0.60)
TIBIA_FRACTIONS = (0.0, 0.25, 0.50, 0.75, 1.00)
REFINE_ABSOLUTE_STEPS = (0.075, 0.125)
PILOT_NAME = "bedroom-fruit-joints-05-pilot"


class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, text):
        for stream in self.streams:
            stream.write(text)
            stream.flush()

    def flush(self):
        for stream in self.streams:
            stream.flush()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def tag_settings(folder: Path, role: str, grid: dict) -> None:
    path = folder / "settings.json"
    if not path.is_file():
        return
    cfg = read_json(path)
    cfg["pilot"] = {
        "report": f"reports/{PILOT_NAME}",
        "role": role,
        "coarse_femur_offsets_rad": list(FEMUR_FRACTIONS),
        "coarse_tibia_offsets_rad": list(TIBIA_FRACTIONS),
        "refine_absolute_steps_rad": list(REFINE_ABSOLUTE_STEPS),
        "grid": grid,
    }
    write_json(path, cfg)


def probe_opengl(model_path: Path) -> dict:
    info = {
        "mujoco_version": mujoco.__version__,
        "numpy_version": np.__version__,
        "platform": sys.platform,
    }
    try:
        import imageio
        import imageio_ffmpeg
        info["imageio_version"] = imageio.__version__
        info["imageio_ffmpeg_version"] = imageio_ffmpeg.__version__
    except Exception as exc:  # pragma: no cover - diagnostic only
        info["imageio_error"] = repr(exc)
    ffmpeg = shutil.which("ffmpeg")
    ffprobe = shutil.which("ffprobe")
    info["ffmpeg"] = ffmpeg
    info["ffprobe"] = ffprobe
    if ffmpeg:
        result = subprocess.run([ffmpeg, "-version"], capture_output=True, text=True)
        info["ffmpeg_version_line"] = (result.stdout or result.stderr).splitlines()[0] if (
            result.stdout or result.stderr) else ""
    if ffprobe:
        result = subprocess.run([ffprobe, "-version"], capture_output=True, text=True)
        info["ffprobe_version_line"] = (result.stdout or result.stderr).splitlines()[0] if (
            result.stdout or result.stderr) else ""

    model = mujoco.MjModel.from_binary_path(str(model_path))
    renderer = mujoco.Renderer(model, height=64, width=64)
    try:
        renderer._gl_context.make_current()
        if sys.platform == "win32":
            gl = ctypes.WinDLL("opengl32")
        else:  # pragma: no cover - the project runs on Windows
            gl = ctypes.CDLL("libGL.so.1")
        gl.glGetString.restype = ctypes.c_char_p
        info["opengl_vendor"] = (gl.glGetString(0x1F00) or b"").decode("utf-8", "replace")
        info["opengl_renderer"] = (gl.glGetString(0x1F01) or b"").decode("utf-8", "replace")
        info["opengl_version"] = (gl.glGetString(0x1F02) or b"").decode("utf-8", "replace")
        info["opengl_context"] = "MuJoCo GLFW offscreen context (mujoco.Renderer)"
    except Exception as exc:  # pragma: no cover - diagnostic only
        info["opengl_error"] = repr(exc)
    finally:
        renderer.close()
    return info


def replay_cell(model, data, tape, state, live_qpos, live_qvel, live_times,
                ctrls, state_spec, aid, jid, apple_id, apple_center, apple_radius,
                geom_names, body_names, mouth_ids, distal_ids, tip_ids, masks,
                mouth_act_ids, mouth_joint_addrs, joint_meta, base_target,
                branch_time, live_gaps, deltas, record, folder, source, model_path,
                tape_path, state_path):
    """Verbatim replay from bedroom_fruit_joint_grid.py, with pilot metadata."""
    def control_for(base_ctrl: np.ndarray, requested: dict[str, float]):
        ctrl = base_ctrl.copy()
        applied = []
        for name in GRID_JOINTS:
            ix = aid(name)
            lo, hi = np.asarray(model.actuator_ctrlrange[ix], float)
            before = float(np.clip(ctrl[ix], lo, hi))
            desired = before + float(requested.get(name, 0.0))
            after = float(np.clip(desired, lo, hi))
            ctrl[ix] = after
            applied.append({"actuator": name, "baseline_target_after_saturation": before,
                            "requested_delta_rad": float(requested.get(name, 0.0)),
                            "applied_delta_rad": float(after - before),
                            "target_rad": after, "ctrlrange": [float(lo), float(hi)]})
        return ctrl, applied

    mujoco.mj_setState(model, data, state, state_spec)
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
    for i, base_ctrl in enumerate(ctrls):
        branch_ctrl, applied = control_for(base_ctrl, deltas)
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
        "condition": base.cell_name(deltas),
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
        write_json(folder / "initial_state.json", initial)
        base.write_csv(folder / "mouth_diagnostics.csv", list(diag_rows[0].keys()), diag_rows)
        base.write_csv(folder / "qpos_100hz.csv", list(state100[0].keys()), state100)
        base.write_csv(folder / "contact_force_log.csv",
                       ["sim_time_s", "tape_index", "geom", "body", "dist_cm", "efc_address",
                        "normal_solver_force", "contact_dim", "distal_labrum",
                        "compressive_distal_contact"], contact_rows)
        base.write_csv(folder / "state_events.csv", ["sim_time_s", "event", "detail"],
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
                "switch_state": str(state_path.relative_to(ROOT)).replace("\\", "/"),
                "switch_state_sha256": base.sha256(state_path),
                "control_tape": str(tape_path.relative_to(ROOT)).replace("\\", "/"),
                "control_tape_sha256": base.sha256(tape_path),
                "model_mjb": str(model_path.relative_to(ROOT)).replace("\\", "/"),
                "model_mjb_sha256": base.sha256(model_path),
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
        write_json(folder / "settings.json", cfg)
        write_json(folder / "summary.json", summary)
    return summary, arrays


def build_model_context(source: Path):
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
    state_spec = mujoco.mjtState.mjSTATE_INTEGRATION
    if len(state) != mujoco.mj_stateSize(model, state_spec):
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

    live_gaps = {}
    with live_diag_path.open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            gaps = json.loads(row["mouth_geom_surface_gaps_cm_json"])
            live_gaps[float(row["sim_time_s"])] = (gaps.get(DISTAL[0], math.nan),
                                                   gaps.get(DISTAL[1], math.nan))
    return {
        "model": model, "data": data, "tape": tape, "ctrls": ctrls,
        "live_qpos": live_qpos, "live_qvel": live_qvel, "live_times": live_times,
        "state": state, "state_spec": state_spec, "aid": aid, "jid": jid,
        "apple_id": apple_id, "apple_center": apple_center, "apple_radius": apple_radius,
        "geom_names": geom_names, "body_names": body_names, "mouth_ids": mouth_ids,
        "distal_ids": distal_ids, "tip_ids": tip_ids, "masks": masks,
        "mouth_act_ids": mouth_act_ids, "mouth_joint_addrs": mouth_joint_addrs,
        "joint_meta": joint_meta, "base_target": base_target, "feasible": feasible,
        "branch_time": branch_time, "live_gaps": live_gaps,
        "model_path": model_path, "tape_path": tape_path, "state_path": state_path,
        "live_diag_path": live_diag_path,
    }


def run_simulation(source: Path, output: Path, resume: bool = False):
    ctx = build_model_context(source)
    model = ctx["model"]
    data = ctx["data"]
    run_log = []
    started = time.time()

    def run(kind: str, deltas: dict, folder: Path):
        if resume and (folder / "summary.json").is_file() and all(
                (folder / name).is_file() for name in
                ("mouth_diagnostics.csv", "qpos_100hz.csv", "contact_force_log.csv", "settings.json")):
            summary = read_json(folder / "summary.json")
            actual_deltas = summary.get("requested_deltas_rad", {})
            deltas_match = all(abs(float(actual_deltas.get(j, math.inf)) - float(deltas[j])) < 1e-9
                               for j in GRID_JOINTS)
            if summary.get("condition") == folder.name and deltas_match:
                print(f"reuse {kind}: {summary['condition']} mean "
                      f"{summary['mean_nearer_distal_gap_mm']:.6f} mm", flush=True)
                run_log.append({
                    "sequence": len(run_log) + 1, "kind": kind, "condition": summary["condition"],
                    "folder": str(folder.relative_to(ROOT)).replace("\\", "/"),
                    "requested_deltas_rad": summary.get("requested_deltas_rad", {}),
                    "applied_targets": summary.get("applied_targets", []),
                    "mean_nearer_distal_gap_mm": summary["mean_nearer_distal_gap_mm"],
                    "min_nearer_distal_gap_mm": summary["min_nearer_distal_gap_mm"],
                    "extension_ticks": summary["extension_ticks"],
                    "mouth_contact_ticks": summary["mouth_contact_ticks"],
                    "max_abs_external_force": summary["max_abs_external_force"],
                    "max_joint_limit_violation_rad": summary["max_joint_limit_violation_rad"],
                    "reused_existing_output": True,
                })
                return summary, None
        t0 = time.time()
        summary, arrays = replay_cell(
            model, data, ctx["tape"], ctx["state"], ctx["live_qpos"], ctx["live_qvel"],
            ctx["live_times"], ctx["ctrls"], ctx["state_spec"], ctx["aid"], ctx["jid"],
            ctx["apple_id"], ctx["apple_center"], ctx["apple_radius"], ctx["geom_names"],
            ctx["body_names"], ctx["mouth_ids"], ctx["distal_ids"], ctx["tip_ids"], ctx["masks"],
            ctx["mouth_act_ids"], ctx["mouth_joint_addrs"], ctx["joint_meta"], ctx["base_target"],
            ctx["branch_time"], ctx["live_gaps"], deltas, True, folder, source,
            ctx["model_path"], ctx["tape_path"], ctx["state_path"])
        elapsed = time.time() - t0
        run_log.append({
            "sequence": len(run_log) + 1,
            "kind": kind,
            "condition": summary["condition"],
            "folder": str(folder.relative_to(ROOT)).replace("\\", "/"),
            "requested_deltas_rad": summary["requested_deltas_rad"],
            "applied_targets": summary["applied_targets"],
            "mean_nearer_distal_gap_mm": summary["mean_nearer_distal_gap_mm"],
            "min_nearer_distal_gap_mm": summary["min_nearer_distal_gap_mm"],
            "extension_ticks": summary["extension_ticks"],
            "mouth_contact_ticks": summary["mouth_contact_ticks"],
            "max_abs_external_force": summary["max_abs_external_force"],
            "max_joint_limit_violation_rad": summary["max_joint_limit_violation_rad"],
            "started_utc": utc_now(),
            "duration_s": round(elapsed, 3),
        })
        print(f"[{len(run_log):02d}] {kind}: {summary['condition']} "
              f"mean {summary['mean_nearer_distal_gap_mm']:.6f} mm "
              f"({elapsed:.1f} s)", flush=True)
        return summary, arrays

    # --- Gate: the reused 04 branch state must reproduce the live baseline ---
    print("validating reused 04 branch state ...", flush=True)
    control = {k: 0.0 for k in GRID_JOINTS}
    control_name = base.cell_name(control)
    validation_folder = output / "_resume_validation" if resume else output / "grid" / control_name
    baseline_summary, baseline_arrays = run("baseline_validation", control, validation_folder)
    qerr = np.max(np.abs(baseline_arrays["qpos_after"] - ctx["live_qpos"]), axis=1)
    verr = np.max(np.abs(baseline_arrays["qvel_after"] - ctx["live_qvel"]), axis=1)
    base_diag = list(csv.DictReader((output / "grid" / control_name / "mouth_diagnostics.csv").open(
        newline="", encoding="utf-8")))
    gap_errors = []
    for row in base_diag:
        t = float(row["sim_time_s"])
        if t not in ctx["live_gaps"]:
            continue
        gaps = json.loads(row["mouth_geom_surface_gaps_cm_json"])
        for name, live_value in zip(DISTAL, ctx["live_gaps"][t]):
            gap_errors.append(abs((gaps[name] - live_value) * 10.0))
    gap_errors = np.asarray(gap_errors, float)
    validation = {
        "status": "PASS" if (len(base_diag) == len(ctx["ctrls"]) and float(qerr.max()) < 1e-8
                             and float(verr.max()) < 1e-8 and float(gap_errors.max()) < 1e-6) else "FAILED",
        "source_report": str(source.relative_to(ROOT)).replace("\\", "/"),
        "source_04_baseline_replay_validation": read_json(source / "baseline_replay_validation.json"),
        "ticks": int(len(ctx["ctrls"])),
        "max_abs_qpos_error_every_tick": float(qerr.max()),
        "max_abs_qvel_error_every_tick": float(verr.max()),
        "max_abs_distal_gap_error_mm": float(gap_errors.max()),
        "baseline_mean_nearer_distal_gap_mm": baseline_summary["mean_nearer_distal_gap_mm"],
        "thresholds": {"max_abs_qpos_qvel_error": 1e-8, "max_abs_distal_gap_error_mm": 1e-6},
        "model_mjb_sha256": base.sha256(ctx["model_path"]),
        "control_tape_sha256": base.sha256(ctx["tape_path"]),
        "switch_state_sha256": base.sha256(ctx["state_path"]),
    }
    write_json(output / "source_validation.json", validation)
    if validation["status"] != "PASS":
        raise RuntimeError("reused 04 branch state failed validation; pilot not scored")
    print(f"branch state PASS; baseline mean nearer gap "
          f"{baseline_summary['mean_nearer_distal_gap_mm']:.6f} mm", flush=True)

    results = {control_name: baseline_summary}
    kind_by_name = {control_name: "baseline_validation"}
    cells = []
    for femur_fraction in FEMUR_FRACTIONS:
        for tibia_fraction in TIBIA_FRACTIONS:
            # This pilot's named levels are absolute actuator offsets in radians.
            cells.append({"femur_T1_right": round(femur_fraction, 6),
                          "tibia_T1_left": round(tibia_fraction, 6)})
    for cell in cells:
        name = base.cell_name(cell)
        if name in results:
            continue
        existing = output / "grid" / name
        if resume and (existing / "summary.json").is_file() and all(
                abs(float(read_json(existing / "summary.json").get("requested_deltas_rad", {}).get(j, math.inf))
                    - float(cell[j])) < 1e-9 for j in GRID_JOINTS):
            summary, _ = run("coarse_grid", cell, existing)
            results[name] = summary
            kind_by_name[name] = "coarse_grid"
            continue
        summary, _ = run("coarse_grid", cell, output / "grid" / name)
        results[name] = summary
        kind_by_name[name] = "coarse_grid"
        tag_settings(output / "grid" / name, "coarse_grid", {
            "femur_offset_rad": cell["femur_T1_right"],
            "tibia_offset_rad": cell["tibia_T1_left"],
        })
    tag_settings(output / "grid" / control_name, "coarse_grid_control", {
        "femur_fraction": 0.0, "tibia_fraction": 0.0})

    def best_of(names):
        return min(names, key=lambda n: (results[n]["mean_nearer_distal_gap_mm"],
                                         results[n]["min_nearer_distal_gap_mm"], n))

    coarse_best = best_of([base.cell_name(c) for c in cells])
    best_cell = next(c for c in cells if base.cell_name(c) == coarse_best)
    refine_cells: list[dict] = []
    refine_roles: dict[str, str] = {}
    seen = set(results)

    def add_refine(candidate: dict, role: str) -> bool:
        cand = {j: round(min(max(0.0, candidate[j]), ctx["feasible"][j]), 6) for j in GRID_JOINTS}
        name = base.cell_name(cand)
        if name in seen:
            return False
        seen.add(name)
        refine_cells.append(cand)
        refine_roles[name] = role
        return True

    # Original pilot refinement: 3x3 local Cartesian grid, excluding center.
    femur_steps = (-REFINE_ABSOLUTE_STEPS[0], 0.0, REFINE_ABSOLUTE_STEPS[0])
    tibia_steps = (-REFINE_ABSOLUTE_STEPS[1], 0.0, REFINE_ABSOLUTE_STEPS[1])
    for df in femur_steps:
        for dt in tibia_steps:
            if df == 0.0 and dt == 0.0:
                continue
            add_refine({"femur_T1_right": best_cell["femur_T1_right"] + df,
                        "tibia_T1_left": best_cell["tibia_T1_left"] + dt},
                       f"cartesian_{df:+.3f}_{dt:+.3f}")
    fallback_used = False
    if len(refine_cells) < 8:
        fallback_used = True
        # Boundary-safe fill: add the nearest unique diagonal/orthogonal cells.
        offsets = []
        for df in (-0.125, -0.075, 0.075, 0.125):
            for dt in (-0.125, -0.075, 0.075, 0.125):
                if df and dt:
                    offsets.append((df, dt))
        for df, dt in offsets:
            if len(refine_cells) >= 8:
                break
            add_refine({"femur_T1_right": best_cell["femur_T1_right"] + df,
                        "tibia_T1_left": best_cell["tibia_T1_left"] + dt}, f"fallback_{df:+.3f}_{dt:+.3f}")
        for df, dt in ((0.2, 0.0), (-0.2, 0.0), (0.0, 0.2), (0.0, -0.2)):
            if len(refine_cells) >= 8:
                break
            add_refine({"femur_T1_right": best_cell["femur_T1_right"] + df,
                        "tibia_T1_left": best_cell["tibia_T1_left"] + dt}, f"fallback_{df:+.3f}_{dt:+.3f}")

    for cell in refine_cells:
        name = base.cell_name(cell)
        existing = output / "grid" / name
        if resume and (existing / "summary.json").is_file() and all(
                abs(float(read_json(existing / "summary.json").get("requested_deltas_rad", {}).get(j, math.inf))
                    - float(cell[j])) < 1e-9 for j in GRID_JOINTS):
            summary, _ = run("refinement", cell, existing)
            results[name] = summary
            kind_by_name[name] = "refinement"
            continue
        summary, _ = run("refinement", cell, output / "grid" / name)
        results[name] = summary
        kind_by_name[name] = "refinement"
        tag_settings(output / "grid" / name, "refinement", {"role": refine_roles.get(name, "")})

    all_cells = cells + refine_cells
    best_name = best_of([base.cell_name(c) for c in all_cells])
    best_cell = next(c for c in all_cells if base.cell_name(c) == best_name)
    control_mean = results[control_name]["mean_nearer_distal_gap_mm"]

    # Reference replay of the pair fixed by 04; scored for comparison only, never selected.
    reference = {"femur_T1_right": 0.215, "tibia_T1_left": 0.265}
    reference_summary, _ = run("reference_04_pair", reference, output / "reference_04_pair")
    tag_settings(output / "reference_04_pair", "reference_04_pair", {"excluded_from_selection": True})
    # Independent repeat of the winning cell proves the replay is deterministic.
    repeat_summary, _ = run("selected_grid_tape", best_cell, output / "selected_grid_tape")
    tag_settings(output / "selected_grid_tape", "selected_grid_tape", {"selected": True})
    deterministic = bool(repeat_summary["mean_nearer_distal_gap_mm"]
                         == results[best_name]["mean_nearer_distal_gap_mm"])

    decision = {
        "pilot": {
            "name": PILOT_NAME,
            "reason": "original pilot output was not found; reproduced from the validated 04 snapshot",
            "coarse_femur_offsets_rad": list(FEMUR_FRACTIONS),
            "coarse_tibia_offsets_rad": list(TIBIA_FRACTIONS),
            "feasible_delta_range_rad": ctx["feasible"],
            "coarse_deltas_rad": {"femur_T1_right": list(FEMUR_FRACTIONS),
                                   "tibia_T1_left": list(TIBIA_FRACTIONS)},
            "refine_absolute_steps_rad": list(REFINE_ABSOLUTE_STEPS),
            "refinement_rule": "cross around the coarse best: each joint +/-0.075 and +/-0.125 rad, "
                               "clamped to the feasible range and deduplicated against all cells",
            "refinement_fallback_used": fallback_used,
            "refinement_cells": [
                {"cell": base.cell_name(c), "requested_deltas_rad": c,
                 "role": refine_roles.get(base.cell_name(c), "")} for c in refine_cells],
        },
        "metric": "mean over recorded extension ticks of the nearer distal left/right labrum collision "
                  "signed clearance to the virtual apple (mm)",
        "control_cell": control_name,
        "control_mean_nearer_distal_gap_mm": control_mean,
        "coarse_grid": {"absolute_offsets_rad": {
                            "femur_T1_right": list(FEMUR_FRACTIONS),
                            "tibia_T1_left": list(TIBIA_FRACTIONS)},
                        "feasible_delta_range_rad": ctx["feasible"],
                        "deltas_rad": {
                            "femur_T1_right": list(FEMUR_FRACTIONS),
                            "tibia_T1_left": list(TIBIA_FRACTIONS)}},
        "refinement_ring": {"absolute_steps_rad": list(REFINE_ABSOLUTE_STEPS),
                            "cells": [base.cell_name(c) for c in refine_cells],
                            "fallback_used": fallback_used},
        "scored_cells": len(all_cells),
        "pilot_cells": len(all_cells),
        "best_cell": best_name,
        "best_requested_deltas_rad": {j: float(best_cell[j]) for j in GRID_JOINTS},
        "best_targets_rad": {j: float(ctx["base_target"][j] + best_cell[j]) for j in GRID_JOINTS},
        "best_at_joint_limit": {j: bool(abs(best_cell[j] - ctx["feasible"][j]) < 1e-9) for j in GRID_JOINTS},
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
        "all_cells_within_joint_limits": bool(max(r["max_joint_limit_violation_rad"]
                                                  for r in results.values()) == 0.0),
        "max_abs_external_force_all_cells": float(max(r["max_abs_external_force"]
                                                      for r in results.values())),
    }
    write_json(output / "grid_decision.json", decision)

    rows = []
    for cell in all_cells:
        name = base.cell_name(cell)
        rows.append({"cell": name, "kind": kind_by_name.get(name, "coarse_grid"),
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
    base.write_csv(output / "pilot_grid_results.csv", list(rows[0].keys()), rows)

    grid_cells = []
    for cell in all_cells:
        name = base.cell_name(cell)
        femur_offset = cell["femur_T1_right"] if cell in cells else None
        tibia_offset = cell["tibia_T1_left"] if cell in cells else None
        grid_cells.append({"cell": name, "kind": kind_by_name.get(name, "coarse_grid"),
                           "femur_offset_rad": femur_offset, "tibia_offset_rad": tibia_offset,
                           "femur_T1_right_delta_rad": cell["femur_T1_right"],
                           "tibia_T1_left_delta_rad": cell["tibia_T1_left"],
                           "role": refine_roles.get(name, "")})
    base.write_csv(output / "pilot_grid_cells.csv",
                   ["cell", "kind", "femur_offset_rad", "tibia_offset_rad",
                    "femur_T1_right_delta_rad", "tibia_T1_left_delta_rad", "role"], grid_cells)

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
    base.write_csv(output / "pilot_matrix_mean_gap_mm.csv", list(matrix[0].keys()), matrix)

    manifest = {
        "pilot": PILOT_NAME,
        "created_utc": utc_now(),
        "status": "simulation_complete",
        "source_report": str(source.relative_to(ROOT)).replace("\\", "/"),
        "source_validation": validation,
        "original_pilot_archive_search": {
            "result": "not_found",
            "paths_checked": [
                "reports/bedroom-fruit-joints-05-pilot",
                "reports/bedroom-fruit-joints-05/pilot",
                "reports/bedroom-fruit-joints-05 (recursive)",
            ],
            "note": "No original pilot directory or pilot cell folders were found; "
                    "the pilot was reproduced from the validated 04 snapshot.",
        },
        "grid": decision["pilot"],
        "decision": {
            "control_cell": control_name,
            "control_mean_nearer_distal_gap_mm": control_mean,
            "best_cell": best_name,
            "best_requested_deltas_rad": decision["best_requested_deltas_rad"],
            "best_mean_nearer_distal_gap_mm": decision["best_mean_nearer_distal_gap_mm"],
            "improvement_vs_control_mm": decision["improvement_vs_control_mm"],
            "deterministic_repeat_match": deterministic,
            "reference_04_pair_mean_nearer_distal_gap_mm": reference_summary["mean_nearer_distal_gap_mm"],
        },
        "counts": {
            "pilot_cells": len(all_cells),
            "replays": len(run_log),
            "coarse_cells": len(cells),
            "refinement_cells": len(refine_cells),
            "reference_and_repeat": 2,
        },
        "runs": run_log,
        "total_simulation_s": round(time.time() - started, 3),
    }
    write_json(output / "pilot_manifest.json", manifest)
    write_json(output / "pilot_status.json", {
        "status": "simulation_complete",
        "pilot_cells": len(all_cells),
        "replays": len(run_log),
        "source_validation": validation["status"],
        "best_cell": best_name,
        "best_mean_nearer_distal_gap_mm": decision["best_mean_nearer_distal_gap_mm"],
        "control_mean_nearer_distal_gap_mm": control_mean,
        "deterministic_repeat_match": deterministic,
        "render": "pending",
        "created_utc": utc_now(),
    })
    print(f"pilot complete: {len(all_cells)} cells, {len(run_log)} replays; "
          f"best {best_name} {decision['best_mean_nearer_distal_gap_mm']:.6f} mm "
          f"(control {control_mean:.6f} mm)", flush=True)
    return decision, manifest


def aggregate_render(output: Path):
    render_env_path = output / "render_environment.json"
    env = read_json(render_env_path) if render_env_path.is_file() else {}
    index = read_json(output / "review_index.json")
    entries = index["conditions"]
    checks = []
    encoders = {}
    total_frames = 0
    for entry in entries:
        condition = entry["condition"]
        folder = output / condition
        comparison = read_json(folder / "comparison.json")
        video = comparison["review_video"]
        decode = video.get("decode_verified", {})
        path = ROOT / video["path"]
        frames = int(decode.get("nb_read_frames", 0))
        total_frames += frames
        encoders[video.get("encoder", "unknown")] = encoders.get(video.get("encoder", "unknown"), 0) + 1
        ok = bool(
            path.is_file() and path.stat().st_size > 0
            and decode.get("ffmpeg_full_decode_exit_code") == 0
            and decode.get("ffprobe_exit_code") == 0
            and frames >= 2
            and not decode.get("decode_errors")
            and int(video.get("frames", 0)) == frames
        )
        checks.append({
            "condition": condition,
            "video": video["path"],
            "bytes": path.stat().st_size if path.is_file() else 0,
            "encoder": video.get("encoder"),
            "frames": int(video.get("frames", 0)),
            "decoded_frames": frames,
            "duration_s": video.get("duration_s"),
            "ffmpeg_decode_exit": decode.get("ffmpeg_full_decode_exit_code"),
            "ffprobe_exit": decode.get("ffprobe_exit_code"),
            "decode_errors": decode.get("decode_errors", ""),
            "ok": ok,
        })
    failed = [c for c in checks if not c["ok"]]
    status = {
        "status": "complete" if not failed else "render_verification_failed",
        "pilot_cells": None,
        "replays": None,
        "videos": {
            "expected": len(entries),
            "checked": len(checks),
            "decoded_ok": len(checks) - len(failed),
            "failed": failed,
            "encoders": encoders,
            "total_decoded_frames": total_frames,
        },
        "render_environment": env,
        "created_utc": utc_now(),
    }
    manifest_path = output / "pilot_manifest.json"
    if manifest_path.is_file():
        manifest = read_json(manifest_path)
        status["pilot_cells"] = manifest["counts"]["pilot_cells"]
        status["replays"] = manifest["counts"]["replays"]
        status["source_validation"] = manifest["source_validation"]["status"]
        status["best_cell"] = manifest["decision"]["best_cell"]
        status["best_mean_nearer_distal_gap_mm"] = manifest["decision"]["best_mean_nearer_distal_gap_mm"]
        status["control_mean_nearer_distal_gap_mm"] = manifest["decision"]["control_mean_nearer_distal_gap_mm"]
        status["deterministic_repeat_match"] = manifest["decision"]["deterministic_repeat_match"]
    write_json(output / "pilot_video_checks.json", checks)
    write_json(output / "pilot_status.json", status)
    print(f"videos: {status['videos']['decoded_ok']}/{status['videos']['expected']} decoded OK; "
          f"encoders {encoders}", flush=True)
    if failed:
        raise RuntimeError(f"{len(failed)} video(s) failed decode verification")
    return status


def write_readme(output: Path, status: dict):
    decision = read_json(output / "grid_decision.json")
    manifest = read_json(output / "pilot_manifest.json")
    lines = [
        "# Bedroom fruit joints 05 pilot",
        "",
        "Reproduced pilot for the missing original run. It uses the validated "
        "`reports/bedroom-fruit-joints-04` post-landing state and control tape; "
        "the main `reports/bedroom-fruit-joints-05` worker is untouched.",
        "",
        f"- Status: **{status['status']}**",
        f"- Pilot cells: **{manifest['counts']['pilot_cells']}** "
        f"({manifest['counts']['coarse_cells']} coarse + {manifest['counts']['refinement_cells']} refinement)",
        f"- Replays: **{manifest['counts']['replays']}** (33 cells + 04 reference + selected repeat)",
        f"- Source validation: **{manifest['source_validation']['status']}** "
        f"(max |qpos| {manifest['source_validation']['max_abs_qpos_error_every_tick']:.1e}, "
        f"max gap error {manifest['source_validation']['max_abs_distal_gap_error_mm']:.1e} mm)",
        f"- Control mean nearer gap: **{decision['control_mean_nearer_distal_gap_mm']:.6f} mm**",
        f"- Best cell: **`{decision['best_cell']}`** "
        f"(femur {decision['best_requested_deltas_rad']['femur_T1_right']:+.6f} rad, "
        f"tibia {decision['best_requested_deltas_rad']['tibia_T1_left']:+.6f} rad) "
        f"at **{decision['best_mean_nearer_distal_gap_mm']:.6f} mm** "
        f"(improvement {decision['improvement_vs_control_mm']:+.6f} mm)",
        f"- 04 reference pair: {decision['reference_04_selected_pair']['mean_nearer_distal_gap_mm']:.6f} mm "
        f"(excluded from selection)",
        f"- Deterministic selected repeat: **{decision['deterministic_repeat_match']}**",
        f"- Videos decoded: **{status['videos']['decoded_ok']}/{status['videos']['expected']}** "
        f"(encoders: {status['videos']['encoders']})",
        f"- OpenGL renderer: {status['render_environment'].get('opengl_renderer', 'unknown')}",
        "",
        "## Exact grid",
        "",
        f"- Femur absolute offset levels: `{list(FEMUR_FRACTIONS)}` rad "
        f"({decision['coarse_grid']['feasible_delta_range_rad']['femur_T1_right']:.6f} rad)",
        f"- Tibia absolute offset levels: `{list(TIBIA_FRACTIONS)}` rad "
        f"({decision['coarse_grid']['feasible_delta_range_rad']['tibia_T1_left']:.6f} rad)",
        f"- Refinement: cross around the coarse best, absolute +/-0.075 and +/-0.125 rad; "
        f"fallback used: `{decision['pilot']['refinement_fallback_used']}`",
        "",
        "## Files",
        "",
        "- [review_index.md](review_index.md) - per-condition videos, gaps, contacts",
        "- [pilot_manifest.json](pilot_manifest.json) - exact grid and every actual replay",
        "- [pilot_grid_cells.csv](pilot_grid_cells.csv) - 33 pilot cells",
        "- [pilot_grid_results.csv](pilot_grid_results.csv) - per-cell metrics",
        "- [pilot_matrix_mean_gap_mm.csv](pilot_matrix_mean_gap_mm.csv) - coarse matrix",
        "- [grid_decision.json](grid_decision.json) - selection and reference",
        "- [source_validation.json](source_validation.json) - 04 branch replay gate",
        "- [pilot_status.json](pilot_status.json) - final status",
        "- [pilot_video_checks.json](pilot_video_checks.json) - per-video decode checks",
        "- [render_environment.json](render_environment.json) - OpenGL/encoder environment",
        "",
        "Source: [reports/bedroom-fruit-joints-04](../bedroom-fruit-joints-04). "
        "Main full-range worker (read-only reference): [reports/bedroom-fruit-joints-05](../bedroom-fruit-joints-05).",
        "",
    ]
    (output / "README.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--render-only", action="store_true")
    parser.add_argument("--skip-render", action="store_true")
    parser.add_argument("--resume", action="store_true",
                        help="reuse complete per-condition outputs and run only missing conditions")
    parser.add_argument("--no-log", action="store_true")
    args = parser.parse_args()
    source = args.source.resolve()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)

    log_stream = None
    old_stdout, old_stderr = sys.stdout, sys.stderr
    if not args.no_log:
        log_stream = (output / "run.log").open("a", encoding="utf-8")
        sys.stdout = Tee(old_stdout, log_stream)
        sys.stderr = Tee(old_stderr, log_stream)
    try:
        print(f"pilot output: {output}", flush=True)
        print(f"source: {source}", flush=True)
        if not args.render_only:
            run_simulation(source, output, resume=args.resume)
        if not args.skip_render:
            env = probe_opengl(source / "bedroom_giant_apple_livecompile.mjb")
            write_json(output / "render_environment.json", env)
            print(f"OpenGL renderer: {env.get('opengl_renderer', 'unknown')}", flush=True)
            grid_review.REPORT = output
            jr.REPORT = output
            old_argv = sys.argv
            sys.argv = ["bedroom_fruit_joint_grid_review.py"]
            try:
                grid_review.main()
            finally:
                sys.argv = old_argv
            status = aggregate_render(output)
            write_readme(output, status)
        else:
            status = read_json(output / "pilot_status.json") if (output / "pilot_status.json").is_file() else {}
            status["status"] = "simulation_complete_render_skipped"
            write_json(output / "pilot_status.json", status)
    finally:
        sys.stdout, sys.stderr = old_stdout, old_stderr
        if log_stream is not None:
            log_stream.close()


if __name__ == "__main__":
    main()
