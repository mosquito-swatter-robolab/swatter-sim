"""Frozen-pose, 20-strip pitch-offset authority calibration for wingbeat-05.

This is a cycle-averaged diagnostic, not a free-flight simulation or evidence
that any controller achieves the height gate.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import mujoco
import numpy as np
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports" / "mosquito-wingbeat-05"
GEOMETRY = ROOT / "reports" / "mosquito-wingbeat-04" / "cycle-geometry-check" / "geometry-calibration.json"
MAT = ROOT / "reports" / "mosquito-wingbeat-02" / "source" / "coefficients" / "databaseS2_FourierSeries.mat"
MODEL = ROOT / "src" / "swatter" / "assets" / "anopheles_coluzzii" / "model.xml"
REFERENCE_OBJ = ROOT / "reports" / "mosquito-wingbeat-04" / "source" / "reference-wing.obj"
FREQ = 576.60155275
RHO = 1.225
C_ROT = 1.55
MASS_KG = 1.23e-6
BODY_PITCH = math.radians(48.0)
SPEED_X = 0.23
OFFSETS_DEG = (-45.0, -30.0, -15.0, 0.0, 15.0)


def fourier(c: np.ndarray, phase: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    harmonics = (len(c) - 1) // 2
    angle = np.full_like(phase, c[0], dtype=float)
    rate_deg_s = np.zeros_like(phase)
    for k in range(1, harmonics + 1):
        w = 2 * np.pi * FREQ * k
        angle += c[k] * np.cos(k * phase) + c[harmonics + k] * np.sin(k * phase)
        rate_deg_s += w * (-c[k] * np.sin(k * phase) + c[harmonics + k] * np.cos(k * phase))
    return np.deg2rad(angle), np.deg2rad(rate_deg_s)


def main() -> None:
    sections = json.loads(GEOMETRY.read_text(encoding="utf-8"))["paper_panel_geometry"]["sections"]
    if len(sections) != 20:
        raise ValueError(f"Expected 20 reference strips, found {len(sections)}")
    strips = []
    for sec in sections:
        y0, y1 = (float(x) / 1000 for x in sec["span_interval_rescaled_mm"])
        xa, xb = (float(x) / 1000 for x in sec["x_model_interval_mm"])
        x0, x1 = sorted((xa, xb))
        chord, width = x1 - x0, y1 - y0
        strips.append((np.array([(x0 + x1) / 2, (y0 + y1) / 2, 0.0]), chord * width, chord, width))

    coeffs = {k: np.asarray(loadmat(MAT)[f"{k}_steadyUnfed_fourier_coeffs"], float).reshape(-1)
              for k in ("stroke", "deviation", "rotation")}
    spec = mujoco.MjSpec.from_file(str(MODEL))
    # Match the wingbeat-05 run configuration: the intended proboscis mass is
    # applied at compile time rather than using the source XML's raw geom mass.
    spec.geom("proboscis").mass = 5e-9
    mesh = spec.mesh("wing_outline")
    mesh.file = str(REFERENCE_OBJ)
    mesh.scale = np.ones(3)
    spec.compiler.settotalmass = 0
    for side in "LR":
        spec.body(f"wing_{side}").quat = (math.cos(math.radians(47.5) / 2), 0,
                                             math.sin(math.radians(47.5) / 2), 0)
    model = spec.compile()
    mujoco.mj_setTotalmass(model, MASS_KG)
    model.body_mass[:] *= 1e6
    model.body_inertia[:] *= 1e6
    for j in range(model.njnt):
        if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE:
            model.jnt_limited[j] = 0
            model.jnt_range[j] = [-1e6, 1e6]
            dof = model.jnt_dofadr[j]
            model.dof_armature[dof] = 0
            model.dof_damping[dof] = 0
    joints = {f"{side}_{kind}": mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_JOINT, f"wing_{side}_{kind}_j")
        for side in "LR" for kind in ("stroke", "deviation", "feather")}
    qadr = {key: model.jnt_qposadr[jid] for key, jid in joints.items()}
    dadr = {key: model.jnt_dofadr[jid] for key, jid in joints.items()}
    for side in "LR":
        for kind, axis in zip(("stroke", "deviation", "feather"),
                              ((0, 0, 1), (1, 0, 0), (0, 1, 0))):
            model.jnt_axis[joints[f"{side}_{kind}"]] = axis
    root_joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "root_free")
    root_q, root_d = model.jnt_qposadr[root_joint], model.jnt_dofadr[root_joint]
    root_body = int(model.jnt_bodyid[root_joint])
    descendants = []
    for bid in range(1, model.nbody):
        ancestor = bid
        while ancestor and ancestor != root_body:
            ancestor = int(model.body_parentid[ancestor])
        if ancestor == root_body:
            descendants.append(bid)
    geoms = {s: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"wing_{s}_outline") for s in "LR"}
    nphase = 200
    phase = 2 * np.pi * np.arange(nphase) / nphase
    angles, rates = {}, {}
    for k, c in coeffs.items():
        angles[k], rates[k] = fourier(c, phase)
    body_rotation = np.array([[math.cos(math.radians(47.5) - BODY_PITCH), 0,
                               math.sin(math.radians(47.5) - BODY_PITCH)],
                              [0, 1, 0],
                              [-math.sin(math.radians(47.5) - BODY_PITCH), 0,
                               math.cos(math.radians(47.5) - BODY_PITCH)]])
    results = []
    for offset_deg in OFFSETS_DEG:
        offset = math.radians(offset_deg)
        forces = []
        moments_y = []
        com_offsets = []
        com_reference = None
        for i in range(nphase):
            data = mujoco.MjData(model)
            data.qpos[root_q:root_q + 3] = [0, 0, 0.01]
            data.qpos[root_q + 3:root_q + 7] = [math.cos(BODY_PITCH / 2), 0,
                                                 -math.sin(BODY_PITCH / 2), 0]
            data.qvel[root_d:root_d + 6] = [SPEED_X, 0, 0, 0, 0, 0]
            for side, sign in (("L", 1.0), ("R", -1.0)):
                vals = {
                    "stroke": sign * (angles["stroke"][i] + offset),
                    "deviation": sign * angles["deviation"][i],
                    "feather": math.radians(90) - angles["rotation"][i],
                }
                vels = {"stroke": sign * rates["stroke"][i],
                        "deviation": sign * rates["deviation"][i],
                        "feather": -rates["rotation"][i]}
                for kind in vals:
                    data.qpos[qadr[f"{side}_{kind}"]] = vals[kind]
                    data.qvel[dadr[f"{side}_{kind}"]] = vels[kind]
            mujoco.mj_forward(model, data)
            masses = model.body_mass[descendants]
            com = np.average(data.xipos[descendants], axis=0, weights=masses)
            if com_reference is None:
                com_reference = com.copy()
            com_offsets.append(com - data.qpos[root_q:root_q + 3])
            net_force = np.zeros(3)
            net_my = 0.0
            for side in "LR":
                gid = geoms[side]
                body = int(model.geom_bodyid[gid])
                rot = data.xmat[body].reshape(3, 3)
                origin = data.xpos[body]
                mirror = np.eye(3) if side == "L" else np.diag([1.0, -1.0, -1.0])
                chord_axis = rot @ mirror @ np.array([1., 0., 0.])
                normal_axis = rot @ mirror @ np.array([0., 0., 1.])
                span_axis = rot @ mirror @ np.array([0., 1., 0.])
                local_points = np.asarray([item[0] for item in strips])
                points = origin + (rot @ mirror @ local_points.T).T
                jac = np.zeros((3, model.nv)); jac_rot = np.zeros((3, model.nv))
                velocities = []
                for point in points:
                    mujoco.mj_jac(model, data, jac, jac_rot, point, body)
                    velocities.append(jac @ data.qvel)
                vel = np.asarray(velocities)
                vc, vn = vel @ chord_axis, vel @ normal_axis
                speed = np.hypot(vc, vn) + 1e-12
                alpha_deg = np.rad2deg(np.arctan2(np.abs(vn), np.abs(vc)))
                cl = .225 + 1.58 * np.sin(np.deg2rad(2.13 * alpha_deg - 7.2))
                cd = 1.92 - 1.55 * np.cos(np.deg2rad(2.04 * alpha_deg - 9.82))
                flow = (vc[:, None] * chord_axis + vn[:, None] * normal_axis) / speed[:, None]
                lift = -np.sign(vn)[:, None] * (normal_axis[None, :] -
                                                 (flow @ normal_axis)[:, None] * flow)
                lift /= np.maximum(np.linalg.norm(lift, axis=1)[:, None], 1e-12)
                area = np.asarray([item[1] for item in strips])
                chord = np.asarray([item[2] for item in strips])
                width = np.asarray([item[3] for item in strips])
                ftrans = (.5 * RHO * area * speed**2)[:, None] * (cl[:, None] * lift - cd[:, None] * flow)
                omega = data.qvel[dadr[f"{side}_feather"]]
                feather_axis = data.xaxis[joints[f"{side}_feather"]]
                omega_span = omega * np.dot(feather_axis, span_axis)
                frot = (-C_ROT * RHO * chord**2 * width * omega_span * np.sign(vc) * speed)[:, None] * normal_axis
                fpatch = ftrans + frot
                net_force += fpatch.sum(axis=0)
                net_my += float(np.sum((points[:, 2] - com_reference[2]) * fpatch[:, 0] -
                                       (points[:, 0] - com_reference[0]) * fpatch[:, 2]))
            forces.append(net_force)
            moments_y.append(net_my)
        force = np.asarray(forces)
        my = np.asarray(moments_y)
        results.append({
            "symmetric_mean_stroke_offset_deg": offset_deg,
            "mean_force_xyz_N": force.mean(axis=0).tolist(),
            "mean_Fz_N": float(force[:, 2].mean()),
            "mean_My_Nm_world_positive_nose_down": float(my.mean()),
            "mean_pitch_moment_nose_up_Nm": float(-my.mean()),
            "mean_equivalent_pitch_torque_nN_m_nose_up": float(-my.mean() * 1e9),
            "mean_vertical_force_over_weight": float(force[:, 2].mean() / (MASS_KG * 9.81)),
            "phase_sd_My_Nm": float(my.std()),
            "initial_whole_assembly_com_offset_from_root_m": com_offsets[0].tolist(),
        })
    zero = next(row for row in results if row["symmetric_mean_stroke_offset_deg"] == 0)
    pos = next(row for row in results if row["symmetric_mean_stroke_offset_deg"] == 15)
    neg = next(row for row in results if row["symmetric_mean_stroke_offset_deg"] == -15)
    payload = {
        "experiment": "mosquito-wingbeat-05 frozen initial-pose calibration",
        "status": "independent cycle-averaged calibration; not free-run evidence",
        "setup": {"body_pitch_nose_up_deg": 48.0, "forward_speed_world_x_m_s": SPEED_X,
                  "stroke_plane_mount_pitch_deg": 47.5, "phase_samples": nphase,
                  "frequency_hz": FREQ, "spanwise_strip_count": 20,
                  "geometry_source": str(GEOMETRY.relative_to(ROOT)),
                  "aerodynamic_model": "same quasi-steady strip polar and rotational term as wingbeat_public_hover.py",
                  "mass_kg": MASS_KG, "force_points": "each strip centroid; moments about the whole-assembly COM at phase 0 for each tested offset"},
        "zero_offset_mean_world_y_torque_Nm": zero["mean_My_Nm_world_positive_nose_down"],
        "zero_offset_pitch_bias_nose_up_nN_m": zero["mean_equivalent_pitch_torque_nN_m_nose_up"],
        "symmetric_offset_mean_pitch_authority_nN_m_per_deg_local_15deg":
            (pos["mean_equivalent_pitch_torque_nN_m_nose_up"] -
             neg["mean_equivalent_pitch_torque_nN_m_nose_up"]) / 30.0,
        "offset_sweep": results,
        "limitations": [
            "Body attitude and forward speed are held fixed while wing phase is sampled.",
            "Offset is held constant over the cycle; transient controller lag and stroke-rate changes are absent.",
            "The aerodynamic model is quasi-steady and omits body aerodynamics and unsteady effects.",
            "This calibration does not predict free-flight pitch, altitude, or whether a run reaches its gate.",
        ],
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    output = REPORT / "initial-pose-offset-calibration.json"
    output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(output), "bias_nN_m": payload["zero_offset_pitch_bias_nose_up_nN_m"],
                      "authority_nN_m_per_deg": payload["symmetric_offset_mean_pitch_authority_nN_m_per_deg_local_15deg"],
                      "sweep": results}, indent=2))


if __name__ == "__main__":
    main()
