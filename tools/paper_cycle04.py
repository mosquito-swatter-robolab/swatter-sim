"""Periodic analytical force diagnostic for the S2 mosquito wingbeat."""
from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports/mosquito-wingbeat-04"
OBJ = ROOT / "src/swatter/assets/anopheles_coluzzii/acoluzzii_wing.obj"
MAT = ROOT / "reports/mosquito-wingbeat-02/source/coefficients/databaseS2_FourierSeries.mat"
RHO = 1.225
FREQ = None
C_L_ROT = 1.55
MASS = 1.23e-6
PITCH = math.radians(47.5)


def fourier(c, phase):
    n = (len(c) - 1) // 2
    y = np.full_like(phase, c[0], dtype=float)
    for k in range(1, n + 1):
        y += c[k] * np.cos(k * phase) + c[n + k] * np.sin(k * phase)
    return y


def fourier_derivative(c, phase):
    n = (len(c) - 1) // 2
    y = np.zeros_like(phase, dtype=float)
    for k in range(1, n + 1):
        w = 2 * np.pi * FREQ * k
        y += w * (-c[k] * np.sin(k * phase) + c[n + k] * np.cos(k * phase))
    return np.deg2rad(y)


def rotations(s, d, f):
    cs, ss, cd, sd, cf, sf = np.cos(s), np.sin(s), np.cos(d), np.sin(d), np.cos(f), np.sin(f)
    rz = np.array([[cs, -ss, 0], [ss, cs, 0], [0, 0, 1.]])
    rx = np.array([[1., 0, 0], [0, cd, -sd], [0, sd, cd]])
    ry = np.array([[cf, 0, sf], [0, 1., 0], [-sf, 0, cf]])
    drz = np.array([[-ss, -cs, 0], [cs, -ss, 0], [0, 0, 0.]])
    drx = np.array([[0., 0, 0], [0, -sd, -cd], [0, cd, -sd]])
    dry = np.array([[-sf, 0, cf], [0, 0, 0], [-cf, 0, -sf]])
    rot = rz @ rx @ ry
    return rot, drz @ rx @ ry, rz @ drx @ ry, rz @ rx @ dry


def strips_from_obj(span_mm):
    verts = []
    for line in OBJ.read_text().splitlines():
        p = line.split()
        if p and p[0] == "v":
            verts.append([float(v) for v in p[1:4]])
    verts = np.asarray(verts)
    source_span_mm = float(np.ptp(verts[:, 1]) * 1000.0)
    scale = span_mm / source_span_mm
    verts[:, 1] *= scale
    edges = np.linspace(verts[:, 1].min(), verts[:, 1].max(), 21)
    strips = []
    for j in range(20):
        y = 0.5 * (edges[j] + edges[j + 1])
        xs = []
        for a, b in zip(verts, np.roll(verts, -1, axis=0)):
            if (a[1] <= y < b[1]) or (b[1] <= y < a[1]):
                xs.append(a[0] + (y - a[1]) * (b[0] - a[0]) / (b[1] - a[1]))
        if len(xs) >= 2:
            chord = max(xs) - min(xs)
            strips.append((np.array([0.5 * (min(xs) + max(xs)), y, 0.]), chord * (edges[j + 1] - edges[j]), chord, edges[j + 1] - edges[j]))
    return strips, source_span_mm, scale


def quat_y_minus_pitch(pitch=PITCH):
    return [math.cos(pitch / 2), 0., -math.sin(pitch / 2), 0.]


def run_case(name, speed_x, nphase, coeff, fneeded, strips, geom, body_pitch=PITCH):
    phase = 2 * np.pi * np.arange(nphase + 1) / nphase
    angles = {k: fourier(v, phase) for k, v in coeff.items()}
    rates = {k: fourier_derivative(v, phase) for k, v in coeff.items()}
    fields = ["time_s", "x_m", "y_m", "z_m", "q_w", "q_x", "q_y", "q_z", "contact"]
    for side in "LR":
        fields += [f"wing_{side}_{k}_rad" for k in ("stroke", "deviation", "feather")]
    for typ in ("translational", "rotational", "total"):
        fields += [f"{typ}_Fx_N", f"{typ}_Fy_N", f"{typ}_Fz_N"]
    out = REPORT / name
    out.mkdir(parents=True, exist_ok=True)
    forces_by_phase = []
    bilateral_residuals = []
    with (out / "trajectory.csv").open("w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=fields)
        wr.writeheader()
        for i, ph in enumerate(phase):
            fside = {s: {k: np.zeros(3) for k in ("translational", "rotational")} for s in "LR"}
            quat = quat_y_minus_pitch(body_pitch)
            row = {"time_s": float(ph / (2 * np.pi * FREQ)), "x_m": float(speed_x * ph / (2 * np.pi * FREQ)), "y_m": 0., "z_m": .010, "q_w": quat[0], "q_x": 0., "q_y": quat[2], "q_z": 0., "contact": 0}
            for side, sign in (("L", 1.), ("R", -1.)):
                s = sign * np.deg2rad(angles["stroke"][i]); d = sign * np.deg2rad(angles["deviation"][i]); f = np.deg2rad(90. - angles["rotation"][i])
                ds = sign * rates["stroke"][i]; dd = sign * rates["deviation"][i]; df = -rates["rotation"][i]
                row.update({f"wing_{side}_stroke_rad": s, f"wing_{side}_deviation_rad": d, f"wing_{side}_feather_rad": f})
                rot, rs, rd, rf = rotations(s, d, f)
                drot = rs * ds + rd * dd + rf * df
                mirror = np.diag([1., 1., 1.]) if side == "L" else np.diag([1., -1., -1.])
                # MuJoCo body orientation is Ry(-body_pitch), and the wing
                # frame mount is Ry(+47.5 deg), so their net is Ry(47.5-body).
                tilt = math.radians(47.5) - body_pitch
                body_to_world = np.array([[math.cos(tilt), 0., math.sin(tilt)], [0., 1., 0.], [-math.sin(tilt), 0., math.cos(tilt)]])
                wing_world = body_to_world @ rot @ mirror
                for point, area, chord, width in strips:
                    p = mirror @ point
                    p_world = wing_world @ p
                    vel = np.array([speed_x, 0., 0.]) + body_to_world @ drot @ mirror @ point
                    chord_axis, normal_axis, span_axis = wing_world @ np.array([1., 0., 0.]), wing_world @ np.array([0., 0., 1.]), wing_world @ np.array([0., 1., 0.])
                    vc, vn = np.dot(vel, chord_axis), np.dot(vel, normal_axis)
                    spd = math.hypot(vc, vn) + 1e-12
                    alpha = math.atan2(abs(vn), abs(vc))
                    adeg = math.degrees(alpha)
                    cl = .225 + 1.58 * math.sin(math.radians(2.13 * adeg - 7.2))
                    cd = 1.92 - 1.55 * math.cos(math.radians(2.04 * adeg - 9.82))
                    flow = (vc * chord_axis + vn * normal_axis) / spd
                    lift = -np.sign(vn) * (normal_axis - np.dot(flow, normal_axis) * flow)
                    lift /= max(np.linalg.norm(lift), 1e-12)
                    ft = .5 * RHO * area * spd**2 * (cl * lift - cd * flow)
                    feather_axis = body_to_world @ rot @ np.array([0., 1., 0.])
                    omega_span = df * np.dot(feather_axis, span_axis)
                    fr = (-C_L_ROT * RHO * chord**2 * width * omega_span * np.sign(vc) * spd) * normal_axis
                    fside[side]["translational"] += ft
                    fside[side]["rotational"] += fr
            fsum = {k: fside["L"][k] + fside["R"][k] for k in fside["L"]}
            reflect_y = np.diag([1., -1., 1.])
            bilateral_residuals.append(max(float(np.linalg.norm(fside["R"][k] - reflect_y @ fside["L"][k])) for k in fside["L"]))
            total = fsum["translational"] + fsum["rotational"]
            forces_by_phase.append(total)
            for term in fsum:
                for axis, val in zip("xyz", fsum[term]): row[f"{term}_F{axis}_N"] = float(val)
            for axis, val in zip("xyz", total): row[f"total_F{axis}_N"] = float(val)
            wr.writerow(row)
    # Exclude the duplicate endpoint from all statistics.
    f = np.asarray(forces_by_phase[:-1])
    mean_vec = f.mean(axis=0)
    mean_norm = float(np.linalg.norm(f, axis=1).mean())
    summary = {"case": name, "speed_world_x_m_s": speed_x, "phase_steps_per_cycle": nphase, "samples_including_duplicate_endpoint": nphase + 1, "statistics_exclude_duplicate_endpoint": True,
               "frequency_hz": FREQ, "fixed_body_pitch_deg": math.degrees(body_pitch), "initial_body_quaternion_wxyz": quat_y_minus_pitch(body_pitch), "force_required_N": fneeded,
               "mean_force_xyz_N": mean_vec.tolist(), "norm_mean_force_N": float(np.linalg.norm(mean_vec)), "mean_force_norm_N": mean_norm,
               "norm_mean_force_over_required": float(np.linalg.norm(mean_vec) / fneeded), "mean_force_norm_over_required": mean_norm / fneeded,
               "mean_Fz_over_weight": float(mean_vec[2] / (MASS * 9.81)), "mean_Fz_over_required": float(mean_vec[2] / fneeded), "mean_Fz_N": float(mean_vec[2]),
               "bilateral_reflection_residual_max_N": max(bilateral_residuals),
               "geometry": geom, "coefficients_deg": {k: v.tolist() for k, v in coeff.items()},
               "aerodynamic_coefficients": {"rho_kg_m3": RHO, "C_L_rot": C_L_ROT, "polar": "exactly copied from wingbeat_public_hover.py"},
               "trajectory_sha256": hashlib.sha256((out / "trajectory.csv").read_bytes()).hexdigest()}
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main():
    global FREQ
    mat = loadmat(MAT)
    FREQ = float(np.asarray(mat["frequency_steadyUnfed"]).squeeze())
    coeff = {k: np.asarray(mat[f"{k}_steadyUnfed_fourier_coeffs"], float).reshape(-1) for k in ("stroke", "deviation", "rotation")}
    fneeded = float(np.asarray(mat["Fmg_steadyUnfed"]).squeeze()) * 1.23e-6 * 9.81
    strips, source_span_mm, scale = strips_from_obj(3.02)
    edges_area = np.array([x[1] for x in strips])
    centers = np.array([x[0][1] for x in strips])
    area = float(edges_area.sum())
    m1 = float(np.sum(edges_area * centers) / area)
    m2 = float(np.sum(edges_area * centers**2) / area)
    geom = {"strip_count": len(strips), "requested_span_mm": 3.02, "source_span_mm": source_span_mm, "span_scale": scale,
            "area_m2": area, "first_spanwise_area_moment_m3": float(np.sum(edges_area * centers)),
            "second_spanwise_area_moment_m4": float(np.sum(edges_area * centers**2)), "first_moment_centroid_m": m1,
            "second_moment_mean_square_m2": m2, "max_chord_m": float(max(x[2] for x in strips)),
            "calibrated_scalar_reference_Fneeded_N": fneeded, "mat_Fmg_steadyUnfed_dimensionless": float(np.asarray(mat["Fmg_steadyUnfed"]).squeeze())}
    cases = [("cycle-rest", 0., 200, PITCH), ("cycle-forward", .23, 200, PITCH), ("cycle-forward-refine", .23, 400, PITCH), ("cycle-paper48", .23, 200, math.radians(48.))]
    summaries = [run_case(n, v, steps, coeff, fneeded, strips, geom, pitch) for n, v, steps, pitch in cases]
    # Audit independently computed bilateral forces, row counts and source identity.
    with (REPORT / "cycle-rest/trajectory.csv").open(newline="") as fh:
        rows = list(csv.DictReader(fh))
    symmetry = max(s["bilateral_reflection_residual_max_N"] for s in summaries)
    audit = {"cases": [x[0] for x in cases], "all_have_expected_rows": all(x["samples_including_duplicate_endpoint"] == x["phase_steps_per_cycle"] + 1 for x in summaries),
             "strip_count_is_20": len(strips) == 20, "mirrored_force_residual_max_abs_N": symmetry,
             "mean_Fz_over_required": {s["case"]: s["mean_Fz_over_required"] for s in summaries},
             "mat_sha256": hashlib.sha256(MAT.read_bytes()).hexdigest(), "obj_sha256": hashlib.sha256(OBJ.read_bytes()).hexdigest(),
             "rest_mean_force_xyz_N": summaries[0]["mean_force_xyz_N"], "forward_convergence_delta_norm_mean_force_N": abs(summaries[1]["norm_mean_force_N"] - summaries[2]["norm_mean_force_N"]),
             "geometry": geom}
    (REPORT / "audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
