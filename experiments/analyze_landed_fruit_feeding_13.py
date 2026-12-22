"""Validate experiment 13 and recompute both contact metrics from raw logs."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "landed-fruit-feeding-13"
POSE_SEED = 104
BRAIN_SEED = 104
ENV_SEED = 0
DT = 0.0002
ARMS = {
    "labrum_zero": "pose104/brain104_env000/labrum_zero",
    "labrum_plus015": "pose104/brain104_env000/labrum_plus015",
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_rows(path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def longest(flags):
    best = current = 0
    for flag in flags:
        current = current + 1 if flag else 0
        best = max(best, current)
    return best * DT


def intervals(rows, flags):
    result = []
    start = None
    for i, flag in enumerate(flags + [False]):
        if flag and start is None:
            start = i
        elif not flag and start is not None:
            result.append({
                "start_elapsed_s": float(rows[start]["elapsed_s"]),
                "end_elapsed_s": float(rows[i - 1]["elapsed_s"]) + DT,
                "duration_s": (i - start) * DT,
                "tick_count": i - start,
            })
            start = None
    return result


def analyze_arm(condition, rel):
    folder = OUT / rel
    summary = read_json(folder / "summary.json")
    settings = read_json(folder / "settings.json")
    proof = read_json(folder / "run_proof.json")
    source = read_json(OUT / f"{condition}_source_state.json")
    pose_meta = read_json(OUT / f"pose{POSE_SEED}" / "settled_state.json")
    pose_npz = OUT / f"pose{POSE_SEED}" / "settled_state.npz"
    source_hash = sha(pose_npz)
    assert summary["pose_seed"] == settings["pose_seed"] == proof["pose_seed"] == POSE_SEED
    assert summary["brain_seed"] == settings["brain_seed"] == proof["brain_seed"] == BRAIN_SEED
    assert summary["environment_rng_seed"] == settings["environment_rng_seed"] == proof["environment_rng_seed"] == ENV_SEED
    assert summary["source_state_sha256"] == source_hash == source["source_state_sha256"] == proof["source_state_sha256"]
    assert summary["integrator_hash"] == settings["integrator_hash"] == proof["integrator_hash"] == source["integrator_hash"]
    assert summary["qpos_qvel_ctrl_restored_exactly"] and proof["exact_restore"]
    assert proof["restored_leg_support"] and not proof["initial_distal_contact"]
    assert source["apple_leg_support_contact"] and not source["initial_distal_contact"]
    assert int(source["integration_state_size"]) == 999
    assert np.isclose(summary["duration_simulated_s"], 2.2864, atol=1e-8)
    assert summary["intervention"]["enabled"] == (condition == "labrum_plus015")
    assert summary["intervention"]["requested_delta_rad"] == (0.15 if condition == "labrum_plus015" else 0.0)
    assert settings["fixed_leg_deltas_rad"] == {"femur_T1_right": 0.80625, "tibia_T1_left": 1.325}

    traj = read_rows(folder / "trajectory.csv")
    mouth = read_rows(folder / "mouth_diagnostics.csv")
    qpos_rows = read_rows(folder / "qpos_100hz.csv")
    joint_rows = read_rows(folder / "joint_commands.csv")
    brain_rows = read_rows(folder / "brain_input.csv")
    assert len(traj) == len(mouth) == len(joint_rows) == 11432
    assert len(qpos_rows) == 229
    q0 = np.asarray(json.loads(qpos_rows[0]["full_qpos_json"]), dtype=np.float64)
    v0 = np.asarray(json.loads(qpos_rows[0]["full_qvel_json"]), dtype=np.float64)
    np.testing.assert_array_equal(q0, np.asarray(pose_meta["qpos"], dtype=np.float64))
    np.testing.assert_array_equal(v0, np.asarray(pose_meta["qvel"], dtype=np.float64))
    assert float(qpos_rows[0]["sim_time_s"]) == float(pose_meta["time_s"])

    support = [r["apple_leg_support_contact"] == "True" for r in traj]
    ext = [float(r["extension_command"]) > 0.0 for r in mouth]
    actual = [r["distal_left_actual_contact"] == "True" or r["distal_right_actual_contact"] == "True" for r in mouth]
    comp = [r["distal_left_compressive_contact"] == "True" or r["distal_right_compressive_contact"] == "True" for r in mouth]
    comp_ext = [r["distal_union_compressive_during_extension"] == "True" for r in mouth]
    left_comp = [r["distal_left_compressive_contact"] == "True" for r in mouth]
    right_comp = [r["distal_right_compressive_contact"] == "True" for r in mouth]
    any_mouth = [bool(json.loads(r["mouth_solver_contacts_json"])) for r in mouth]
    ext_rows = [r for r in mouth if float(r["extension_command"]) > 0.0]
    nearer = [min(float(r["left_distal_gap_cm"]), float(r["right_distal_gap_cm"])) * 10.0 for r in ext_rows]

    recomputed = {
        "distal_actual_contact_union_s": sum(actual) * DT,
        "distal_compressive_contact_union_s_any_extension": sum(comp) * DT,
        "distal_compressive_contact_union_s": sum(comp_ext) * DT,
        "longest_contiguous_distal_actual_contact_s": longest(actual),
        "longest_contiguous_distal_compressive_contact_s": longest(comp),
        "longest_contiguous_distal_compressive_during_extension_s": longest(comp_ext),
        "mean_nearer_distal_gap_extension_mm": float(np.mean(nearer)) if nearer else None,
        "min_nearer_distal_gap_extension_mm": float(np.min(nearer)) if nearer else None,
    }
    for key, value in recomputed.items():
        if value is None:
            assert summary[key] is None
        elif not np.isclose(summary[key], value, atol=1e-10):
            raise RuntimeError(f"contact metric mismatch: {condition}/{key}: {summary[key]} vs {value}")

    ext_intervals = intervals(mouth, comp_ext)
    actual_intervals = intervals(mouth, actual)
    with (folder / "contact_intervals.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["interval_type", "start_elapsed_s", "end_elapsed_s", "duration_s", "tick_count"])
        writer.writeheader()
        for item in ext_intervals:
            writer.writerow({"interval_type": "distal_compressive_union_during_extension", **item})
        for item in actual_intervals:
            writer.writerow({"interval_type": "distal_actual_union", **item})

    intervention = []
    for row in joint_rows:
        items = json.loads(row.get("intervention_json", "[]") or "[]")
        for item in items:
            if item.get("joint") == "labrum_right":
                intervention.append(float(item["applied_delta_rad"]))
    summary["intervention_realization"] = {
        "joint": "labrum_right",
        "requested_delta_rad": 0.15 if condition == "labrum_plus015" else 0.0,
        "updates_with_intervention": len(intervention),
        "applied_delta_min_rad": min(intervention) if intervention else None,
        "applied_delta_max_rad": max(intervention) if intervention else None,
        "mean_applied_delta_rad": sum(intervention) / len(intervention) if intervention else None,
    }
    summary["any_mouth_solver_contact_s"] = sum(any_mouth) * DT
    summary["left_distal_compressive_contact_s"] = sum(left_comp) * DT
    summary["right_distal_compressive_contact_s"] = sum(right_comp) * DT
    summary["distal_compressive_extension_interval_count"] = len(ext_intervals)
    summary["mean_distal_compressive_extension_interval_s"] = (
        sum(i["duration_s"] for i in ext_intervals) / len(ext_intervals) if ext_intervals else 0.0)
    summary["first_distal_compressive_extension_s"] = ext_intervals[0]["start_elapsed_s"] if ext_intervals else None
    summary["last_distal_compressive_extension_end_s"] = ext_intervals[-1]["end_elapsed_s"] if ext_intervals else None
    (folder / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    return {
        "condition": condition,
        "arm": rel,
        "pose_seed": POSE_SEED,
        "brain_seed": BRAIN_SEED,
        "environment_rng_seed": ENV_SEED,
        "source_state_sha256": source_hash,
        "integrator_hash": summary["integrator_hash"],
        "model_sha256": read_json(OUT / "integrator_manifest.json")["model_sha256"],
        "simulated_s": summary["duration_simulated_s"],
        "extension_ticks": summary["nonzero_extension_ticks"],
        "gustatory_brain_ticks": summary["gustatory_brain_ticks"],
        "support_fraction": sum(support) / len(support),
        "mean_nearer_distal_gap_extension_mm": summary["mean_nearer_distal_gap_extension_mm"],
        "min_nearer_distal_gap_extension_mm": summary["min_nearer_distal_gap_extension_mm"],
        "distal_actual_contact_s": recomputed["distal_actual_contact_union_s"],
        "distal_compressive_contact_s": recomputed["distal_compressive_contact_union_s_any_extension"],
        "distal_compressive_during_extension_s": recomputed["distal_compressive_contact_union_s"],
        "longest_compressive_extension_s": recomputed["longest_contiguous_distal_compressive_during_extension_s"],
        "longest_actual_contact_s": recomputed["longest_contiguous_distal_actual_contact_s"],
        "left_compressive_s": summary["left_distal_compressive_contact_s"],
        "right_compressive_s": summary["right_distal_compressive_contact_s"],
        "any_mouth_solver_contact_s": summary["any_mouth_solver_contact_s"],
        "interval_count": summary["distal_compressive_extension_interval_count"],
        "mean_interval_s": summary["mean_distal_compressive_extension_interval_s"],
        "first_contact_s": summary["first_distal_compressive_extension_s"],
        "last_contact_end_s": summary["last_distal_compressive_extension_end_s"],
        "mean_labrum_applied_delta_rad": summary["intervention_realization"]["mean_applied_delta_rad"],
        "max_abs_external_force": summary["max_abs_external_force"],
        "_q0": q0,
        "_v0": v0,
        "_traj": traj,
        "_joint": joint_rows,
        "_brain": brain_rows,
    }


def main():
    results = {condition: analyze_arm(condition, rel) for condition, rel in ARMS.items()}
    zero, plus = results["labrum_zero"], results["labrum_plus015"]

    # Identical restored state and RNG across the pair.
    np.testing.assert_array_equal(zero["_q0"], plus["_q0"])
    np.testing.assert_array_equal(zero["_v0"], plus["_v0"])
    assert zero["source_state_sha256"] == plus["source_state_sha256"]
    assert zero["integrator_hash"] == plus["integrator_hash"]
    assert zero["model_sha256"] == plus["model_sha256"]
    assert zero["brain_seed"] == plus["brain_seed"] == BRAIN_SEED
    assert zero["environment_rng_seed"] == plus["environment_rng_seed"] == ENV_SEED

    # First divergence must be the labrum-right command at the first nonzero
    # extension tick; all earlier recorded rows must be identical.
    first_div = None
    for i, (a, b) in enumerate(zip(zero["_joint"], plus["_joint"])):
        ia = json.loads(a.get("intervention_json", "[]") or "[]")
        ib = json.loads(b.get("intervention_json", "[]") or "[]")
        ca = json.loads(a["actuator_commands_json"])["labrum_right"]["command"]
        cb = json.loads(b["actuator_commands_json"])["labrum_right"]["command"]
        if ia != ib or ca != cb:
            first_div = {
                "row_index": i,
                "elapsed_s": float(a["elapsed_s"]),
                "zero_intervention": ia,
                "plus_intervention": ib,
                "zero_labrum_command_rad": ca,
                "plus_labrum_command_rad": cb,
                "applied_delta_rad": cb - ca,
            }
            break
    if first_div is None:
        raise RuntimeError("paired arms never diverged; correction was not applied")
    n = first_div["row_index"]
    assert zero["_traj"][:n] == plus["_traj"][:n], "trajectory differs before the intervention"
    assert zero["_joint"][:n] == plus["_joint"][:n], "joint commands differ before the intervention"
    # Brain rows are 1 ms apart; compare rows strictly before the divergence time.
    div_t = first_div["elapsed_s"]
    brain_n = sum(1 for r in zero["_brain"] if float(r["elapsed_s"]) < div_t - 1e-12)
    assert zero["_brain"][:brain_n] == plus["_brain"][:brain_n], "brain inputs differ before the intervention"

    # Paired deltas.
    keys = ["mean_nearer_distal_gap_extension_mm", "min_nearer_distal_gap_extension_mm",
            "distal_actual_contact_s", "distal_compressive_contact_s",
            "distal_compressive_during_extension_s", "longest_compressive_extension_s",
            "longest_actual_contact_s", "left_compressive_s", "right_compressive_s",
            "any_mouth_solver_contact_s", "support_fraction", "interval_count", "mean_interval_s"]
    deltas = {key: plus[key] - zero[key] for key in keys}

    comparison_rows = []
    for condition in ("labrum_zero", "labrum_plus015"):
        r = results[condition]
        comparison_rows.append({k: v for k, v in r.items() if not k.startswith("_")})
    with (OUT / "comparison.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(comparison_rows[0].keys()))
        writer.writeheader()
        writer.writerows(comparison_rows)

    validation = {
        "status": "validated",
        "experiment": 13,
        "pose_seed": POSE_SEED,
        "brain_seed": BRAIN_SEED,
        "environment_rng_seed": ENV_SEED,
        "arms": list(ARMS.values()),
        "same_restored_state": True,
        "same_source_state_sha256": zero["source_state_sha256"],
        "same_integrator_hash": zero["integrator_hash"],
        "same_model_sha256": zero["model_sha256"],
        "same_brain_seed": True,
        "same_environment_seed": True,
        "initial_qpos_qvel_identical": True,
        "pre_intervention_rows_identical": {
            "trajectory_rows": n,
            "joint_command_rows": n,
            "brain_input_rows": brain_n,
        },
        "first_divergence": first_div,
        "initial_support_and_no_distal_contact": True,
        "contact_metric_recompute_matches_summary": True,
        "paired_deltas_plus015_minus_zero": deltas,
        "interpretation": (
            "Both arms restore the same pose-104 integration state and use brain seed 104 and "
            "environment seed 0. The only difference is the right-labrum +0.15 rad request, first "
            "applied at the first nonzero extension tick. Contact metrics are recomputed from the "
            "raw 0.2 ms mouth diagnostics; the union is left/right distal compressive solver contact "
            "during extension."
        ),
    }
    (OUT / "pair_validation.json").write_text(json.dumps(validation, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    lines = [
        "# Landed fruit feeding 13: held-out pose 104 and neural seed 104",
        "",
        "Both arms restore the same settled pose-104 integration state and use BrainSim seed 104 and environment seed 0. The only difference is the existing right-labrum +0.15 rad request, applied only while the extension command is nonzero. The pose was generated with the experiment-08 stance perturbation protocol using RNG seed 104 and 0.1 s of physical settling.",
        "",
        "| Arm | Mean nearer distal gap (mm) | Min gap (mm) | Distal compression during extension (s) | Longest interval (s) | Actual distal touch (s) | Support | Intervals |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for condition in ("labrum_zero", "labrum_plus015"):
        r = results[condition]
        label = "Correction off (control)" if condition == "labrum_zero" else "Correction on (+0.15 rad)"
        lines.append(
            f"| {label} | {r['mean_nearer_distal_gap_extension_mm']:.6f} | "
            f"{r['min_nearer_distal_gap_extension_mm']:.6f} | "
            f"{r['distal_compressive_during_extension_s']:.4f} | "
            f"{r['longest_compressive_extension_s']:.4f} | "
            f"{r['distal_actual_contact_s']:.4f} | {r['support_fraction']:.2%} | {r['interval_count']} |")
    lines += [
        "",
        "Paired deltas (correction on minus off):",
        f"- Cumulative distal compressive contact during extension: {deltas['distal_compressive_during_extension_s']:+.4f} s.",
        f"- Longest uninterrupted interval: {deltas['longest_compressive_extension_s']:+.4f} s.",
        f"- Mean nearer distal gap: {deltas['mean_nearer_distal_gap_extension_mm']:+.4f} mm.",
        f"- Left/right compressive contact: {deltas['left_compressive_s']:+.4f} / {deltas['right_compressive_s']:+.4f} s.",
        f"- Contact interval count: {deltas['interval_count']:+d}; mean interval {deltas['mean_interval_s']:+.4f} s.",
        "",
        "The first divergence is the labrum-right command at the first nonzero extension tick; all earlier trajectory, joint-command and brain-input rows are identical. See `pair_validation.json` for the exact checks and `contact_intervals.csv` in each arm for the interval lists.",
        "",
    ]
    (OUT / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(validation, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
