"""Analyze the first 17 ms of the wingbeat-05 active runs.

Moments are world-frame MuJoCo Y moments. Positive Y is nose-down for the
recorded body convention, so the nose-up pitch impulse is the negative of the
integrated Y moment. The equivalent force line is a planar resultant
construction, not a claim about a physical point of application.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports" / "mosquito-wingbeat-05"
RUNS = ("fixed", "feedback", "fixed-refine", "feedback-refine")
WINDOW_S = 0.017


def read_csv(path: Path, *, max_time_s: float | None = None) -> tuple[list[str], dict[str, np.ndarray]]:
    """Read a complete small file, or stream only the requested time prefix."""
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames or []
        rows = []
        for row in reader:
            stamp = float(row["time_s"])
            if max_time_s is not None and stamp > max_time_s + 1e-12:
                break
            rows.append(row)
    if not rows:
        raise ValueError(f"No data rows in {path}")
    return fields, {name: np.asarray([float(row[name]) for row in rows]) for name in fields}


def require(data: dict[str, np.ndarray], names: list[str], path: Path) -> None:
    missing = [name for name in names if name not in data]
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")


def integrate(values: np.ndarray, dt: np.ndarray) -> float:
    return float(np.sum(values * dt))


def analyze(name: str) -> dict[str, object]:
    active = REPORT / name / "active"
    torque_path, trajectory_path = active / "torque.csv", active / "trajectory.csv"
    _, tq = read_csv(torque_path, max_time_s=WINDOW_S)
    _, tr = read_csv(trajectory_path, max_time_s=WINDOW_S)
    common = ["time_s", "dt_s"]
    per_wing = [f"pitch_moment_y_{term}_Nm" for term in
                ("from_zFx", "from_minus_xFz", "total")]
    require(tq, common + ["pitch_nose_up_rad", "pitch_rate_nose_up_rad_s",
                          "angular_momentum_y_Nms", "com_x_m", "com_y_m", "com_z_m",
                          "total_Fx_N", "total_Fy_N", "total_Fz_N"] +
            [f"wing_{side}_{field}" for side in "LR" for field in per_wing], torque_path)
    require(tr, ["time_s", "q_w", "q_x", "q_y", "q_z", "x_m", "y_m", "z_m"], trajectory_path)

    time, dt = tq["time_s"], tq["dt_s"]
    end = time + dt
    mask = (time < WINDOW_S) & (end <= WINDOW_S + 1e-12)
    if not np.any(mask):
        raise ValueError(f"{name}: no torque intervals within first {WINDOW_S*1000:g} ms")
    t, d = time[mask], dt[mask]
    if np.any(d <= 0) or np.any(np.diff(t) <= 0):
        raise ValueError(f"{name}: non-positive dt or non-monotonic timestamps")
    close = np.isclose(tr["time_s"][:len(t)], t, atol=1e-12, rtol=0)
    if not np.all(close):
        raise ValueError(f"{name}: trajectory timestamps do not align with torque pre-step timestamps")
    if not np.allclose(d, tq["dt_s"][mask], rtol=0, atol=0):
        raise ValueError(f"{name}: dt mismatch")

    # Each CSV row is an actually applied interval, timestamped at its start.
    total_pitch_y = sum(tq[f"wing_{side}_pitch_moment_y_total_Nm"][mask] for side in "LR")
    impulse_y = integrate(total_pitch_y, d)
    gross_moment_impulse_y = integrate(np.abs(total_pitch_y), d)
    pitch_impulse_nose_up = -impulse_y
    end_y = float(tq["angular_momentum_y_Nms"][np.flatnonzero(mask)[-1]] +
                  # angular momentum was sampled pre-step; use the next row when it exists
                  (tq["angular_momentum_y_Nms"][np.flatnonzero(mask)[-1] + 1] -
                   tq["angular_momentum_y_Nms"][np.flatnonzero(mask)[-1]]
                   if np.flatnonzero(mask)[-1] + 1 < len(time) else 0.0))
    start_y = float(tq["angular_momentum_y_Nms"][np.flatnonzero(mask)[0]])
    delta_h_y = end_y - start_y
    momentum_residual = delta_h_y - impulse_y
    relative_momentum_residual = abs(momentum_residual) / max(abs(delta_h_y), abs(impulse_y), 1e-30)
    fx, fz = tq["total_Fx_N"][mask], tq["total_Fz_N"][mask]
    mean_fx = integrate(fx, d) / float(np.sum(d))
    mean_fz = integrate(fz, d) / float(np.sum(d))
    denom = mean_fx**2 + mean_fz**2
    # For a planar force, My = z Fx - x Fz. This is only an equivalent
    # resultant line point, not a measured wing-force location.
    tau_y = integrate(total_pitch_y, d) / float(np.sum(d))
    equivalent = None if denom <= 1e-30 else {
        "x_m": -mean_fz * tau_y / denom,
        "z_m": mean_fx * tau_y / denom,
    }
    wings: dict[str, object] = {}
    for side in "LR":
        components = {}
        for term in ("from_zFx", "from_minus_xFz", "total"):
            key = f"wing_{side}_pitch_moment_y_{term}_Nm"
            components[term] = integrate(tq[key][mask], d)
        wings[side] = {
            "world_y_impulse_Nms": components["total"],
            "nose_up_pitch_impulse_Nms": -components["total"],
            "components_world_y_impulse_Nms": components,
        }
    summary_path = active / "summary.json"
    gate = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else None
    # Align attitude samples by exact timestamp for independently observed pitch change.
    idx = np.flatnonzero(mask)
    traj_idx = np.searchsorted(tr["time_s"], time[idx])
    quat = np.column_stack([tr[k][traj_idx] for k in ("q_w", "q_x", "q_y", "q_z")])
    # World/body pitch about Y, reported in the experiment convention (nose-up positive).
    pitch = np.unwrap(-2 * np.arctan2(quat[:, 2], quat[:, 0]))
    trajectory_pitch_delta = float(pitch[-1] - pitch[0])
    return {
        "run": name,
        "files": {"torque": str(torque_path.relative_to(ROOT)),
                  "trajectory": str(trajectory_path.relative_to(ROOT))},
        "window": {"start_s": float(t[0]), "requested_end_s": WINDOW_S,
                   "covered_end_s": float(t[-1] + d[-1]), "interval_count": int(len(t)),
                   "timestamp_basis": "pre-step; each row integrates its following dt_s"},
        "pitch_sign_convention": "world +Y moment is nose-down; nose-up impulse is -integral(My dt)",
        "angular_momentum_check_note": "Momentum and integrated recorded aerodynamic torque are compared as a numerical consistency diagnostic. This does not claim an exact physical decomposition of observed pitch angular velocity.",
        "moment_arm_validation_note": "The recorded per-wing split follows My=Σ((z-zCOM)Fx)+Σ(-(x-xCOM)Fz), so its signed terms validate the world +Y convention. Strip-level force positions are not retained in the CSV, so the moment arms cannot be independently reconstructed from trajectory positions.",
        "per_wing": wings,
        "combined": {
            "world_y_pitch_impulse_Nms": impulse_y,
            "gross_absolute_world_y_moment_impulse_Nms": gross_moment_impulse_y,
            "nose_up_pitch_impulse_Nms": pitch_impulse_nose_up,
            "mean_force_xz_N": {"Fx": mean_fx, "Fz": mean_fz},
            "mean_world_y_moment_Nm": tau_y,
            "equivalent_force_line_point_about_com_m": equivalent,
            "equivalent_point_note": "Mathematical point reproducing the planar resultant moment; not a physical wing force point.",
            "angular_momentum_y_delta_Nms": delta_h_y,
            "momentum_minus_torque_residual_Nms": momentum_residual,
            "momentum_torque_residual_dimensionless": relative_momentum_residual,
            "momentum_torque_residual_over_gross_absolute_moment_dimensionless":
                abs(momentum_residual) / max(gross_moment_impulse_y, 1e-30),
            "trajectory_pitch_delta_nose_up_rad": trajectory_pitch_delta,
            "wing_component_sum_check_world_y_Nms": sum(
                float(wings[side]["components_world_y_impulse_Nms"]["from_zFx"] +
                      wings[side]["components_world_y_impulse_Nms"]["from_minus_xFz"] -
                      wings[side]["components_world_y_impulse_Nms"]["total"])
                for side in "LR"
            ),
        },
        "gate": None if gate is None else {
            "passed_height_gate": gate.get("passed_height_gate"),
            "gate_applies": gate.get("gate_applies"),
            "simulated_duration_s": gate.get("simulated_duration_s"),
            "first_ground_contact_s": gate.get("first_ground_contact_s"),
            "summary_file": str(summary_path.relative_to(ROOT)),
        },
    }


def make_figure(results: list[dict[str, object]]) -> None:
    colors = {"fixed": "#277da1", "feedback": "#f3722c"}
    fig, axes = plt.subplots(2, 1, figsize=(11, 8), sharex=True, facecolor="#fbfbf8")
    for ax in axes:
        ax.set_facecolor("#fbfbf8")
        ax.grid(True, color="#d8d8d2", linewidth=.7, alpha=.8)
        ax.spines[["top", "right"]].set_visible(False)
    for result in results:
        name = str(result["run"])
        stem = name.removesuffix("-refine")
        path = REPORT / name / "active" / "torque.csv"
        _, d = read_csv(path, max_time_s=WINDOW_S)
        mask = (d["time_s"] < WINDOW_S) & (d["time_s"] + d["dt_s"] <= WINDOW_S + 1e-12)
        time_ms = d["time_s"][mask] * 1000
        label = f"{stem} ({'refined dt' if name.endswith('-refine') else 'base dt'})"
        style = "--" if name.endswith("-refine") else "-"
        # This is the pitch state recorded alongside the force/moment interval.
        pitch = np.unwrap(d["pitch_nose_up_rad"][mask])
        axes[0].plot(time_ms, np.rad2deg(pitch), color=colors[stem], linestyle=style,
                     linewidth=1.8, label=label)
        moments = sum(d[f"wing_{side}_pitch_moment_y_total_Nm"][mask] for side in "LR")
        # Show nose-up-positive torque so positive traces match pitch convention.
        axes[1].plot(time_ms, -moments * 1e9, color=colors[stem], linestyle=style,
                     linewidth=1.45, label=label)
    axes[0].set_ylabel("Body pitch (deg, nose-up +)")
    axes[0].set_title("Wingbeat 05 · first 17 ms", loc="left", weight="bold")
    axes[1].set_ylabel("Net pitch torque (nN·m, nose-up +)")
    axes[1].set_xlabel("Time (ms)")
    for ax in axes:
        ax.legend(frameon=False, ncol=2, loc="best")
    fig.tight_layout()
    fig.savefig(REPORT / "pitch-torque-diagnostic.png", dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)


def main() -> None:
    results = [analyze(name) for name in RUNS]
    make_figure(results)
    payload = {
        "experiment": "mosquito-wingbeat-05",
        "analysis_window_s": WINDOW_S,
        "torque_schema": "world-frame Y moments; time_s is pre-step; dt_s is the applied interval",
        "results": results,
        "diagnostic_figure": "reports/mosquito-wingbeat-05/pitch-torque-diagnostic.png",
    }
    (REPORT / "analysis.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"analysis": str(REPORT / "analysis.json"),
                      "figure": str(REPORT / "pitch-torque-diagnostic.png"),
                      "runs": [{"name": r["run"], "window": r["window"], "gate": r["gate"]}
                               for r in results]}, indent=2))


if __name__ == "__main__":
    main()
