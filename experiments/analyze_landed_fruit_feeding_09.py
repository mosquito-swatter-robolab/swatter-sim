"""Validate source-state/RNG replays and build the 09 crossed comparison."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "landed-fruit-feeding-09"
ARMS = {
    "pose07_brain000": ("pose07", None, 0, 0),
    "pose07_brain101": ("pose07", None, 101, 0),
    "pose07_brain102": ("pose07", None, 102, 0),
    "pose07_brain103": ("pose07", None, 103, 0),
    "pose08_seed101_brain000": ("pose08", 101, 0, 101),
    "pose08_seed102_brain000": ("pose08", 102, 0, 102),
    "pose08_seed103_brain000": ("pose08", 103, 0, 103),
    "pose08_seed101_brain101": ("pose08", 101, 101, 101),
    "pose08_seed102_brain102": ("pose08", 102, 102, 102),
    "pose08_seed103_brain103": ("pose08", 103, 103, 103),
    "pose08_seed101_brain000_env000": ("pose08", 101, 0, 0),
    "pose08_seed102_brain000_env000": ("pose08", 102, 0, 0),
    "pose08_seed103_brain000_env000": ("pose08", 103, 0, 0),
}
DT = 0.0002


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as f:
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


def analyze_arm(name, expected):
    folder = OUT / name
    summary = read_json(folder / "summary.json")
    settings = read_json(folder / "settings.json")
    proof = read_json(folder / "run_proof.json")
    source = read_json(OUT / f"{name}_source_state.json")
    source_file = ROOT / source["source_state"]
    source_hash = sha(source_file)
    pose_kind, pose_seed, brain_seed, environment_seed = expected
    assert summary["source_pose"] == pose_kind and summary["source_pose_seed"] == pose_seed
    assert summary["brain_seed"] == brain_seed and summary["environment_rng_seed"] == environment_seed
    assert summary["source_state_sha256"] == source_hash == source["source_state_sha256"]
    assert summary["integrator_hash"] == settings["integrator_hash"] == proof["integrator_hash"]
    assert summary["qpos_qvel_ctrl_restored_exactly"] and proof["exact_restore"]
    assert proof["restored_leg_support"] and not proof["initial_distal_contact"]
    assert source["apple_leg_support_contact"] and not source["initial_distal_contact"]
    assert int(source["integration_state_size"]) == 999
    assert np.isclose(summary["duration_simulated_s"], 2.2864, atol=1e-8)
    assert summary["intervention"] == {"joint": "labrum_right", "requested_delta_rad": 0.15}
    state_meta = read_json(source_file.with_suffix(".json"))
    traj = read_rows(folder / "trajectory.csv")
    mouth = read_rows(folder / "mouth_diagnostics.csv")
    qpos_rows = read_rows(folder / "qpos_100hz.csv")
    joint_rows = read_rows(folder / "joint_commands.csv")
    assert len(traj) == len(mouth) == 11432 and len(qpos_rows) == 229
    q0 = np.asarray(json.loads(qpos_rows[0]["full_qpos_json"]), dtype=np.float64)
    np.testing.assert_array_equal(q0, np.asarray(state_meta["qpos"], dtype=np.float64))
    assert float(qpos_rows[0]["sim_time_s"]) == float(state_meta["time_s"])
    if pose_kind == "pose07":
        contacts = source.get("apple_contact_geoms", [])
    else:
        contacts = state_meta.get("apple_contact_geoms", [])
    initial_mouth_geoms = [n for n in contacts if any(k in n.lower() for k in
                                                      ("rostrum", "haustellum", "labrum", "labellum"))]
    if initial_mouth_geoms:
        raise RuntimeError(f"initial source pose has mouth support/contact: {name}: {initial_mouth_geoms}")
    support = [r["apple_leg_support_contact"] == "True" for r in traj]
    ext = [float(r["extension_command"]) > 0.0 for r in mouth]
    actual = [r["distal_left_actual_contact"] == "True" or r["distal_right_actual_contact"] == "True" for r in mouth]
    comp = [r["distal_left_compressive_contact"] == "True" or r["distal_right_compressive_contact"] == "True" for r in mouth]
    comp_ext = [r["distal_union_compressive_during_extension"] == "True" for r in mouth]
    any_mouth = [bool(json.loads(r["mouth_solver_contacts_json"])) for r in mouth]
    expected_s = {
        "distal_actual_contact_union_s": sum(actual) * DT,
        "distal_compressive_contact_union_s_any_extension": sum(comp) * DT,
        "distal_compressive_contact_union_s": sum(comp_ext) * DT,
        "longest_contiguous_distal_compressive_during_extension_s": longest(comp_ext),
    }
    for key, value in expected_s.items():
        if not np.isclose(summary[key], value, atol=1e-10):
            raise RuntimeError(f"contact metric mismatch: {name}/{key}")
    intervention = []
    q_actual = []
    for row in joint_rows:
        items = json.loads(row.get("intervention_json", "[]") or "[]")
        for item in items:
            if item.get("joint") == "labrum_right":
                intervention.append(float(item["applied_delta_rad"]))
                q_actual.append(float(json.loads(row["actual_joint_state_json"])["labrum_right"]["qpos_rad"]))
    summary["intervention_realization"] = {
        "joint": "labrum_right", "requested_delta_rad": 0.15,
        "updates_with_intervention": len(intervention),
        "applied_delta_min_rad": min(intervention) if intervention else None,
        "applied_delta_max_rad": max(intervention) if intervention else None,
        "mean_applied_delta_rad": sum(intervention) / len(intervention) if intervention else None,
        "actual_qpos_min_rad": min(q_actual) if q_actual else None,
        "actual_qpos_max_rad": max(q_actual) if q_actual else None,
    }
    summary["any_mouth_solver_contact_s"] = sum(any_mouth) * DT
    summary["initial_mouth_contact_count"] = len(initial_mouth_geoms)
    (folder / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return {
        "arm": name, "source_pose": pose_kind, "source_pose_seed": pose_seed,
        "brain_seed": brain_seed, "environment_rng_seed": environment_seed,
        "source_state_sha256": source_hash, "integrator_hash": summary["integrator_hash"],
        "simulated_s": summary["duration_simulated_s"], "extension_ticks": summary["nonzero_extension_ticks"],
        "gustatory_brain_ticks": summary["gustatory_brain_ticks"],
        "support_fraction": sum(support) / len(support),
        "mean_nearer_distal_gap_extension_mm": summary["mean_nearer_distal_gap_extension_mm"],
        "min_nearer_distal_gap_extension_mm": summary["min_nearer_distal_gap_extension_mm"],
        "distal_actual_contact_s": expected_s["distal_actual_contact_union_s"],
        "distal_compressive_contact_s": expected_s["distal_compressive_contact_union_s_any_extension"],
        "distal_compressive_during_extension_s": expected_s["distal_compressive_contact_union_s"],
        "longest_compressive_extension_s": expected_s["longest_contiguous_distal_compressive_during_extension_s"],
        "any_mouth_solver_contact_s": sum(any_mouth) * DT,
        "mean_labrum_applied_delta_rad": summary["intervention_realization"]["mean_applied_delta_rad"],
    }


def main():
    results = {name: analyze_arm(name, meta) for name, meta in ARMS.items()}
    integrators = {r["integrator_hash"] for r in results.values()}
    if len(integrators) != 1:
        raise RuntimeError(f"integrator hash mismatch: {integrators}")
    # Exact checkpoint equality across all arms using the same source pose.
    source_groups = {}
    for name, expected in ARMS.items():
        kind, pose_seed, _, _ = expected
        key = (kind, pose_seed)
        source_groups.setdefault(key, set()).add(results[name]["source_state_sha256"])
    if any(len(v) != 1 for v in source_groups.values()):
        raise RuntimeError(f"source checkpoint hashes differ within a pose group: {source_groups}")
    # Environment-seed controls should be exactly replay-equivalent if no global
    # random draws reach the deterministic mean policy or saved-state dynamics.
    env_equivalence = {}
    for seed in (101, 102, 103):
        source_env = OUT / f"pose08_seed{seed}_brain000"
        env0 = OUT / f"pose08_seed{seed}_brain000_env000"
        files = ("trajectory.csv", "mouth_diagnostics.csv", "joint_commands.csv", "brain_input.csv", "qpos_100hz.csv")
        digests = {file: {"source_env": sha(source_env / file), "env0": sha(env0 / file),
                          "identical": sha(source_env / file) == sha(env0 / file)} for file in files}
        env_equivalence[str(seed)] = {"identical_all_recorded_files": all(d["identical"] for d in digests.values()),
                                      "files": digests}
    # The 07/seed0 arm must recreate the earlier positive execution control.
    old07 = read_json(ROOT / "reports" / "landed-fruit-feeding-07" / "confirmed_best" / "summary.json")
    new07 = read_json(OUT / "pose07_brain000" / "summary.json")
    replay_checks = {
        "pose07_brain000_vs_07_confirmed_best": {
            "mean_gap_delta_mm": new07["mean_nearer_distal_gap_extension_mm"] - old07["mean_nearer_distal_gap_extension_mm"],
            "compressive_extension_duration_delta_s": new07["distal_compressive_contact_union_s"] - old07["distal_compressive_contact_union_s"],
            "longest_interval_delta_s": new07["longest_contiguous_distal_compressive_during_extension_s"] - old07["longest_contiguous_distal_compressive_during_extension_s"],
        }
    }
    if any(abs(v) > 1e-10 for v in replay_checks["pose07_brain000_vs_07_confirmed_best"].values()):
        raise RuntimeError(f"07 positive control replay mismatch: {replay_checks}")
    old08 = read_json(ROOT / "reports" / "landed-fruit-feeding-08" / "seed101" / "labrum_plus015" / "summary.json")
    new08 = read_json(OUT / "pose08_seed101_brain101" / "summary.json")
    replay_checks["pose08_seed101_brain101_vs_08_seed101_original"] = {
        "mean_gap_delta_mm": new08["mean_nearer_distal_gap_extension_mm"] - old08["mean_nearer_distal_gap_extension_mm"],
        "compressive_extension_duration_delta_s": new08["distal_compressive_contact_union_s"] - old08["distal_compressive_contact_union_s"],
        "longest_interval_delta_s": new08["longest_contiguous_distal_compressive_during_extension_s"] - old08["longest_contiguous_distal_compressive_during_extension_s"],
    }
    if any(abs(v) > 1e-10 for v in replay_checks["pose08_seed101_brain101_vs_08_seed101_original"].values()):
        raise RuntimeError(f"08 seed101 replay mismatch: {replay_checks}")
    for r in results.values():
        with (OUT / r["arm"] / "summary.json").open(encoding="utf-8") as f:
            summary = json.load(f)
        summary["replay_validation"] = {
            "source_state_exact_hash": r["source_state_sha256"],
            "integrator_hash": r["integrator_hash"],
            "positive_control_replay_checks": replay_checks,
            "environment_seed_controls": env_equivalence,
        }
        (OUT / r["arm"] / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    with (OUT / "crossed_comparison.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(next(iter(results.values())).keys()))
        writer.writeheader(); writer.writerows(results.values())
    crossed = {}
    for seed in (101, 102, 103):
        p07_0 = results["pose07_brain000"]
        p07_n = results[f"pose07_brain{seed}"]
        p08_0 = results[f"pose08_seed{seed}_brain000"]
        p08_n = results[f"pose08_seed{seed}_brain{seed}"]
        crossed[str(seed)] = {
            "cells": {"pose07_brain0": p07_0, "pose07_brainN": p07_n,
                      "pose08_brain0_source_env": p08_0, "pose08_brainN": p08_n,
                      "pose08_brain0_env0": results[f"pose08_seed{seed}_brain000_env000"]},
            "brain_seed_effect_at_pose07_mean_gap_delta_mm": p07_n["mean_nearer_distal_gap_extension_mm"] - p07_0["mean_nearer_distal_gap_extension_mm"],
            "pose_effect_at_brain0_mean_gap_delta_mm": p08_0["mean_nearer_distal_gap_extension_mm"] - p07_0["mean_nearer_distal_gap_extension_mm"],
            "pose_effect_at_brainN_mean_gap_delta_mm": p08_n["mean_nearer_distal_gap_extension_mm"] - p07_n["mean_nearer_distal_gap_extension_mm"],
        }
    validation = {
        "status": "validated",
        "arms": list(results),
        "unique_integrator_hash": next(iter(integrators)),
        "source_checkpoint_hashes_by_pose": {f"{k[0]}_{k[1]}": next(iter(v)) for k, v in source_groups.items()},
        "source_checkpoint_same_within_pose_group": True,
        "initial_support_and_no_mouth_contact": True,
        "source_state_exact_restores": True,
        "brain_rng_separated_from_environment_rng": True,
        "policy_initialization": "Janelia load_policy('walking') before seeding; deterministic dist.mean action",
        "random_initialization_order": "seed TF/Python/NumPy with environment_rng_seed; restore exact state; clear sens_hist; call WPG.reset; construct Cerebro; assign fresh BrainSim.rng=np.random.default_rng(brain_seed)",
        "environment_seed_equivalence_checks": env_equivalence,
        "replay_checks": replay_checks,
        "crossed_comparison_by_seed": crossed,
    }
    (OUT / "validation.json").write_text(json.dumps(validation, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    lines = [
        "# Fruit feeding 09: source-pose and brain-seed replay", "",
        "All arms use the same isolated fruit model, original Flybody/Cerebro/BrainSim plus Janelia walking policy, 2.2864 s duration, right-labrum +0.15 rad request, and fixed leg corrections. Each arm restores an exact source integration state without settling or pose adjustment. The 07 positive control uses source environment seed0; 07 brain-seed arms use brain RNG 101/102/103. The three 08 source states are each replayed with brain seed0 and the corresponding source environment seed, with additional environment seed0 controls and matched brain-seed replays.", "",
        "Policy loading precedes RNG seeding, matching 07/08. The deterministic Janelia `dist.mean()` action is used. Environment TF/Python/NumPy RNGs are set separately from BrainSim's RNG. For 08 pose, the added environment seed0 recordings are numerically compared to source-seed environment recordings; see validation.json for exact file-hash checks.", "",
        "| Arm | Source pose | Brain seed | Env seed | Mean gap (mm) | Support | Distal compression + extension (s) | Longest interval (s) |", "|---|---|---:|---:|---:|---:|---:|---:|"
    ]
    for r in results.values():
        pose_label = "07 source" if r["source_pose"] == "pose07" else f"08 seed {r['source_pose_seed']}"
        lines.append(f"| {r['arm']} | {pose_label} | {r['brain_seed']} | {r['environment_rng_seed']} | {r['mean_nearer_distal_gap_extension_mm']:.6f} | {r['support_fraction']:.1%} | {r['distal_compressive_during_extension_s']:.4f} | {r['longest_compressive_extension_s']:.4f} |")
    lines += ["", "The 07/brain0 positive execution control must match the 07 confirmed_best summary. The 08/seed101/brain101 replay must match the corresponding 08 original arm. These exact replay checks are recorded in validation.json. Contact score is unioned left/right distal solver-compressive contact during extension; there is no claim of food consumption.", ""]
    (OUT / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(validation, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
