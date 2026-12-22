"""Validate paired checkpoints and summarize the 08 seeded fruit trials."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "landed-fruit-feeding-08"
SEEDS = (101, 102, 103)
ARMS = ("labrum_zero", "labrum_plus015")
DT = 0.0002


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rows(path):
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


def main():
    poses, hashes, summaries = {}, [], {}
    result_rows = []
    validations = {}
    for seed in SEEDS:
        folder = OUT / f"seed{seed}"
        checkpoint_path = folder / "settled_state.npz"
        meta = read_json(folder / "settled_state.json")
        initial = read_json(folder / "initial_state_verification.json")
        state = np.asarray(np.load(checkpoint_path)["mj_state_integration"], dtype=np.float64)
        poses[seed] = np.asarray(meta["qpos"], dtype=np.float64)
        state_hash = sha(checkpoint_path)
        if not meta["supported"] or not initial["apple_leg_support_contact"]:
            raise RuntimeError(f"seed {seed} checkpoint did not prove support")
        if meta["initial_distal_solver_contact_count"] != 0 or initial["initial_distal_contact"]:
            raise RuntimeError(f"seed {seed} checkpoint begins with distal contact")
        if state.size != meta["state_vector_size"]:
            raise RuntimeError(f"seed {seed} integration state size mismatch")
        pair_arm = {}
        for arm in ARMS:
            trial = folder / arm
            summary = read_json(trial / "summary.json")
            settings = read_json(trial / "settings.json")
            proof = read_json(trial / "run_proof.json")
            if summary["seed"] != seed or settings["seed"] != seed:
                raise RuntimeError(f"seed mismatch in {seed}/{arm}")
            if not proof["exact_restore"] or not proof["restored_leg_support"] or proof["initial_distal_contact"]:
                raise RuntimeError(f"checkpoint restore/support proof failed in {seed}/{arm}")
            if not np.isclose(summary["duration_simulated_s"], 2.2864, atol=1e-8):
                raise RuntimeError(f"duration mismatch in {seed}/{arm}")
            if summary["state_checkpoint_time_s"] != meta["time_s"]:
                raise RuntimeError(f"arm did not start at the exact seed checkpoint in {seed}/{arm}")
            traj = rows(trial / "trajectory.csv")
            diag = rows(trial / "mouth_diagnostics.csv")
            qpos_rows = rows(trial / "qpos_100hz.csv")
            if len(traj) != 11432 or len(diag) != len(traj) or not qpos_rows:
                raise RuntimeError(f"incomplete raw logs in {seed}/{arm}")
            first_qpos = np.asarray(json.loads(qpos_rows[0]["full_qpos_json"]), dtype=np.float64)
            np.testing.assert_array_equal(first_qpos, poses[seed])
            actual_union = [r["distal_left_actual_contact"] == "True" or
                            r["distal_right_actual_contact"] == "True" for r in diag]
            comp_union = [r["distal_left_compressive_contact"] == "True" or
                          r["distal_right_compressive_contact"] == "True" for r in diag]
            comp_ext_union = [r["distal_union_compressive_during_extension"] == "True" for r in diag]
            any_mouth = [bool(json.loads(r["mouth_solver_contacts_json"])) for r in diag]
            expected = {
                "distal_actual_union_s": sum(actual_union) * DT,
                "distal_compressive_union_s": sum(comp_union) * DT,
                "distal_compressive_union_during_extension_s": sum(comp_ext_union) * DT,
                "longest_contiguous_distal_compressive_during_extension_s": longest(comp_ext_union),
            }
            legacy_names = {
                "distal_actual_union_s": "distal_actual_contact_union_s",
                "distal_compressive_union_s": "distal_compressive_contact_union_s_any_extension",
                "distal_compressive_union_during_extension_s": "distal_compressive_contact_union_s",
                "longest_contiguous_distal_compressive_during_extension_s": "longest_contiguous_distal_compressive_during_extension_s",
            }
            for key, value in expected.items():
                if key in summary and not np.isclose(summary[key], value, atol=1e-10):
                    raise RuntimeError(f"derived {key} mismatch in {seed}/{arm}")
                legacy = legacy_names.get(key)
                if legacy in summary and not np.isclose(summary[legacy], value, atol=1e-10):
                    raise RuntimeError(f"derived {legacy} mismatch in {seed}/{arm}")
                summary[key] = value
            applied = []
            actual_qpos = []
            for row in rows(trial / "joint_commands.csv"):
                entries = json.loads(row.get("intervention_json", "[]") or "[]")
                if isinstance(entries, dict):
                    entries = [entries] if entries else []
                for item in entries:
                    if item.get("joint") == "labrum_right":
                        applied.append(float(item["applied_delta_rad"]))
                        state_row = json.loads(row["actual_joint_state_json"])
                        actual_qpos.append(float(state_row["labrum_right"]["qpos_rad"]))
            summary["intervention_realization"] = {
                "joint": "labrum_right",
                "requested_delta_rad": 0.15 if arm == "labrum_plus015" else 0.0,
                "updates_with_intervention": len(applied),
                "applied_delta_min_rad": min(applied) if applied else 0.0,
                "applied_delta_max_rad": max(applied) if applied else 0.0,
                "mean_applied_delta_rad": sum(applied) / len(applied) if applied else 0.0,
                "updates_with_nonzero_applied_delta": sum(abs(x) > 1e-12 for x in applied),
                "actual_qpos_min_rad": min(actual_qpos) if actual_qpos else None,
                "actual_qpos_max_rad": max(actual_qpos) if actual_qpos else None,
            }
            (trial / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            if summary["integrator_hash"] != settings["integrator_hash"]:
                raise RuntimeError(f"integrator provenance mismatch in {seed}/{arm}")
            hashes.append(summary["integrator_hash"])
            support_fraction = sum(r["apple_leg_support_contact"] == "True" for r in traj) / len(traj)
            row = {
                "seed": seed, "condition": arm,
                "settled_state_sha256": state_hash,
                "integrator_hash": summary["integrator_hash"],
                "duration_simulated_s": summary["duration_simulated_s"],
                "extension_ticks": summary["nonzero_extension_ticks"],
                "gustatory_brain_ticks": summary["gustatory_brain_ticks"],
                "support_fraction": support_fraction,
                "mean_nearer_distal_gap_extension_mm": summary["mean_nearer_distal_gap_extension_mm"],
                "min_nearer_distal_gap_extension_mm": summary["min_nearer_distal_gap_extension_mm"],
                "distal_actual_union_s": expected["distal_actual_union_s"],
                "distal_compressive_union_s": expected["distal_compressive_union_s"],
                "distal_compressive_during_extension_s": expected["distal_compressive_union_during_extension_s"],
                "longest_distal_compressive_during_extension_s": expected["longest_contiguous_distal_compressive_during_extension_s"],
                "labrum_right_requested_delta_rad": summary["intervention_realization"]["requested_delta_rad"],
                "labrum_right_mean_applied_delta_rad": summary["intervention_realization"]["mean_applied_delta_rad"],
                "labrum_right_actual_qpos_min_rad": summary["intervention_realization"]["actual_qpos_min_rad"],
                "labrum_right_actual_qpos_max_rad": summary["intervention_realization"]["actual_qpos_max_rad"],
                "any_mouth_solver_contact_s": sum(any_mouth) * DT,
                "initial_support": True, "initial_distal_contact": False,
            }
            result_rows.append(row)
            pair_arm[arm] = {"seed": seed, "brain_seed": settings["brain"]["fresh_seed"],
                             "checkpoint_sha256": state_hash,
                             "duration_simulated_s": summary["duration_simulated_s"],
                             "exact_initial_qpos_match": True,
                             "actual_distal_contact_s": expected["distal_actual_union_s"],
                             "compressive_extension_contact_s": expected["distal_compressive_union_during_extension_s"]}
            summaries[(seed, arm)] = summary
        if pair_arm[ARMS[0]]["checkpoint_sha256"] != pair_arm[ARMS[1]]["checkpoint_sha256"]:
            raise RuntimeError(f"paired checkpoint hashes differ for seed {seed}")
        if pair_arm[ARMS[0]]["brain_seed"] != pair_arm[ARMS[1]]["brain_seed"]:
            raise RuntimeError(f"paired neural seeds differ for seed {seed}")
        validations[str(seed)] = {
            "settled_state_sha256": state_hash,
            "supported": bool(meta["supported"]),
            "initial_distal_contact_count": int(meta["initial_distal_solver_contact_count"]),
            "root_pose": meta["root_pose"],
            "seeded_stance_perturbations": meta["seeded_stance_perturbations"],
            "settle_duration_s": meta["settle_duration_s"],
            "pair": pair_arm,
        }
    if len(set(hashes)) != 1:
        raise RuntimeError(f"integrator hashes differ across arms: {sorted(set(hashes))}")
    pose_differences = {}
    for i, a in enumerate(SEEDS):
        for b in SEEDS[i + 1:]:
            delta = poses[a] - poses[b]
            pose_differences[f"{a}_vs_{b}"] = {"qpos_l2": float(np.linalg.norm(delta)),
                                                 "qpos_max_abs": float(np.max(np.abs(delta))),
                                                 "distinct": bool(np.max(np.abs(delta)) > 1e-3)}
            if not pose_differences[f"{a}_vs_{b}"]["distinct"]:
                raise RuntimeError(f"seed poses are not objectively distinct: {a} vs {b}")
    with (OUT / "comparison.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(result_rows[0]))
        writer.writeheader(); writer.writerows(result_rows)
    validation = {
        "status": "validated",
        "arms": [f"seed{seed}/{arm}" for seed in SEEDS for arm in ARMS],
        "integrator_hash_unique": hashes[0],
        "same_checkpoint_within_each_pair": True,
        "same_neural_seed_within_each_pair": True,
        "distinct_settled_poses_between_seeds": pose_differences,
        "seed_checkpoints": validations,
    }
    (OUT / "pair_validation.json").write_text(json.dumps(validation, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    report = [
        "# Landed fruit feeding 08: seeded pose pairs", "",
        "Six 2.2864 s Flybody runs compare original right-labrum target with and without a bounded +0.15 rad request. Each seed uses one common fresh supported settled state for both arms. The three states use fixed algorithmic ±0.04 rad stance perturbations drawn from RNG seeds 101, 102, and 103, then 0.1 s of physical settling through the upstream `Cuerpo.paso` integrator. All settled checkpoints were supported by apple/fly geom contacts and had zero distal labrum contact before the paired trial.", "",
        "The paired arms share an exact integration-state file hash and same BrainSim RNG seed within each seed. All six runs use one compiled model/integrator hash. No root or mouth contact is forced; no odor, navigation, robot, human, external forces, adhesion, or model changes are used. The source controller, physical fruit contact, gustatory gating, and fixed leg correction remain active.", "",
        "Mean gap is the extension-window mean of the nearer distal left/right labrum signed clearance. Contact duration requires real MuJoCo solver-compressive contact and is unioned across the two sides per 0.2 ms step. The +0.15 rad request is added to the upstream target and clipped by the original actuator control range; each per-arm summary records its realized delta and measured qpos.", "",
        "| Seed | Labrum target | Mean gap (mm) | Support | Distal compression during extension (s) | Longest contiguous (s) |", "|---:|---|---:|---:|---:|---:|"
    ]
    for r in result_rows:
        report.append(f"| {r['seed']} | {r['condition']} | {r['mean_nearer_distal_gap_extension_mm']:.6f} | {r['support_fraction']:.1%} | {r['distal_compressive_during_extension_s']:.4f} | {r['longest_distal_compressive_during_extension_s']:.4f} |")
    report += ["", "See `pair_validation.json` for checkpoint hashes, pose-difference proof, settle perturbations and support proof. Each arm folder contains the raw trajectory, brain inputs, mouth clearances/contacts, joint commands, contact force log, 100 Hz full qpos/qvel, events, settings and summary.", ""]
    (OUT / "REPORT.md").write_text("\n".join(report), encoding="utf-8")
    print(json.dumps(validation, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
