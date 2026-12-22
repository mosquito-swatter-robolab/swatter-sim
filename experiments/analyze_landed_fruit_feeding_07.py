"""Derive matched-arm support, contact and intervention summaries for 07."""
from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "landed-fruit-feeding-07"
TRIALS = [
    "baseline",
    "head_pitch_m015", "head_pitch_p015",
    "rostrum_m015", "rostrum_p015",
    "haustellum_abduct_m015", "haustellum_abduct_p015",
    "haustellum_m015", "haustellum_p015",
    "labrum_left_m015", "labrum_left_p015",
    "labrum_right_m015", "labrum_right_p015",
    "confirmed_best",
    "selected_combined",
]
DT = 0.0002


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def longest(values):
    best = current = 0
    for value in values:
        current = current + 1 if value else 0
        best = max(best, current)
    return best * DT


def summarize(name):
    folder = OUT / name
    summary_path = folder / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    traj = read_csv(folder / "trajectory.csv")
    mouth = read_csv(folder / "mouth_diagnostics.csv")
    joint_rows = read_csv(folder / "joint_commands.csv")
    ext = [float(r["extension_command"]) > 0 for r in mouth]
    support = [r["apple_leg_support_contact"] == "True" for r in traj]
    distal_actual = [r["distal_left_actual_contact"] == "True" or
                     r["distal_right_actual_contact"] == "True" for r in mouth]
    distal_comp = [r["distal_left_compressive_contact"] == "True" or
                   r["distal_right_compressive_contact"] == "True" for r in mouth]
    distal_comp_ext = [c and e for c, e in zip(distal_comp, ext)]
    any_mouth_solver = [bool(json.loads(r["mouth_solver_contacts_json"])) for r in mouth]
    any_nearer = [min(float(r["left_distal_gap_cm"]), float(r["right_distal_gap_cm"])) * 10.0
                  for r, e in zip(mouth, ext) if e]
    support_fraction = sum(support) / max(1, len(support))
    union_actual_s = sum(distal_actual) * DT
    union_comp_s = sum(distal_comp) * DT
    union_comp_ext_s = sum(distal_comp_ext) * DT
    any_mouth_s = sum(any_mouth_solver) * DT
    metrics = {
        "support_ticks": sum(support),
        "support_fraction": support_fraction,
        "distal_actual_union_s": union_actual_s,
        "distal_compressive_union_s": union_comp_s,
        "distal_compressive_union_during_extension_s": union_comp_ext_s,
        "any_mouth_solver_contact_s": any_mouth_s,
        "longest_contiguous_distal_actual_contact_s": longest(distal_actual),
        "longest_contiguous_distal_compressive_contact_s": longest(distal_comp),
        "longest_contiguous_distal_compressive_during_extension_s": longest(distal_comp_ext),
        "longest_contiguous_any_mouth_solver_contact_s": longest(any_mouth_solver),
        "mean_nearer_distal_gap_extension_mm": sum(any_nearer) / len(any_nearer) if any_nearer else None,
        "min_nearer_distal_gap_extension_mm": min(any_nearer) if any_nearer else None,
    }
    summary.update(metrics)
    # Report how often each requested adjustment survived the actual actuator
    # ctrlrange. A clipped request is not described as a full applied offset.
    requested = {}
    qpos = {}
    actual_targets = {}
    fixed = {}
    for row in joint_rows:
        actual_state = json.loads(row["actual_joint_state_json"])
        for joint, state in actual_state.items():
            qpos.setdefault(joint, []).append(float(state["qpos_rad"]))
        intervention_items = json.loads(row.get("intervention_json", "[]") or "[]")
        if isinstance(intervention_items, dict):
            intervention_items = [intervention_items] if intervention_items else []
        for item in intervention_items:
            joint = item["joint"]
            rec = requested.setdefault(joint, {"requested_delta_rad": item["requested_delta_rad"],
                                                "applied_delta_rad": [], "qpos_rad": []})
            rec["applied_delta_rad"].append(float(item["applied_delta_rad"]))
            rec["qpos_rad"].append(float(actual_state[joint]["qpos_rad"]))
        for joint, item in json.loads(row.get("fixed_leg_targets_json", "{}") or "{}").items():
            fixed.setdefault(joint, []).append(float(item["applied_delta_rad"]))
    realization = {}
    for joint, rec in requested.items():
        vals = rec["applied_delta_rad"]
        realization[joint] = {
            "requested_delta_rad": rec["requested_delta_rad"],
            "ticks_with_intervention": len(vals),
            "ticks_with_nonzero_applied_delta": sum(abs(x) > 1e-12 for x in vals),
            "fraction_nonzero_applied": sum(abs(x) > 1e-12 for x in vals) / max(1, len(vals)),
            "applied_delta_min_rad": min(vals), "applied_delta_max_rad": max(vals),
            "mean_applied_delta_rad": sum(vals) / len(vals),
            "actual_qpos_min_rad": min(rec["qpos_rad"]), "actual_qpos_max_rad": max(rec["qpos_rad"]),
        }
    fixed_realization = {}
    for joint, vals in fixed.items():
        fixed_realization[joint] = {
            "ticks_with_target": len(vals),
            "ticks_with_nonzero_applied_delta": sum(abs(x) > 1e-12 for x in vals),
            "fraction_nonzero_applied": sum(abs(x) > 1e-12 for x in vals) / len(vals),
            "applied_delta_min_rad": min(vals), "applied_delta_max_rad": max(vals),
        }
    summary["intervention_realization"] = realization
    summary["fixed_leg_realization"] = fixed_realization
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return summary


def main():
    summaries = {name: summarize(name) for name in TRIALS}
    baseline = summaries["baseline"]["mean_nearer_distal_gap_extension_mm"]
    joint_best = {}
    specs = {
        "head_pitch": ("head_pitch_m015", "head_pitch_p015"),
        "rostrum": ("rostrum_m015", "rostrum_p015"),
        "haustellum_abduct": ("haustellum_abduct_m015", "haustellum_abduct_p015"),
        "haustellum": ("haustellum_m015", "haustellum_p015"),
        "labrum_left": ("labrum_left_m015", "labrum_left_p015"),
        "labrum_right": ("labrum_right_m015", "labrum_right_p015"),
    }
    rows = []
    for name, summary in summaries.items():
        value = summary["mean_nearer_distal_gap_extension_mm"]
        rows.append({
            "condition": name,
            "mean_nearer_distal_gap_extension_mm": value,
            "delta_vs_baseline_mm": value - baseline,
            "min_nearer_distal_gap_extension_mm": summary["min_nearer_distal_gap_extension_mm"],
            "apple_leg_support_fraction": summary["support_fraction"],
            "distal_actual_union_s": summary["distal_actual_union_s"],
            "distal_compressive_union_s": summary["distal_compressive_union_s"],
            "distal_compressive_during_extension_s": summary["distal_compressive_union_during_extension_s"],
            "longest_distal_compressive_ext_contact_s": summary["longest_contiguous_distal_compressive_during_extension_s"],
            "any_mouth_solver_contact_s": summary["any_mouth_solver_contact_s"],
            "nonzero_extension_ticks": summary["nonzero_extension_ticks"],
            "gustatory_brain_ticks": summary["gustatory_brain_ticks"],
        })
    with (OUT / "screening_comparison.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    for joint, arms in specs.items():
        eligible = []
        for arm in arms:
            gap = summaries[arm]["mean_nearer_distal_gap_extension_mm"]
            reduction = baseline - gap
            if reduction > 0.001:
                eligible.append({"condition": arm, "mean_gap_mm": gap, "reduction_vs_baseline_mm": reduction,
                                 "support_fraction": summaries[arm]["support_fraction"],
                                 "distal_compressive_during_extension_s": summaries[arm]["distal_compressive_union_during_extension_s"]})
        joint_best[joint] = min(eligible, key=lambda r: r["mean_gap_mm"]) if eligible else None
    decision = {
        "selection_rule": "For each of the six DOFs, select the signed 0.15 rad request only when it lowers the mean of the nearer distal left/right labrum gap during ext>0 by >0.001 mm versus common baseline; then combine selected DOFs and rerun live from the exact state.",
        "baseline_mean_nearer_distal_gap_extension_mm": baseline,
        "per_joint_selected_arm": joint_best,
        "selected_combination": [joint for joint, item in joint_best.items() if item is not None],
        "combined_live_result": {k: summaries["selected_combined"][k] for k in (
            "mean_nearer_distal_gap_extension_mm", "min_nearer_distal_gap_extension_mm", "support_fraction",
            "distal_actual_union_s", "distal_compressive_union_s",
            "distal_compressive_union_during_extension_s", "longest_contiguous_distal_compressive_during_extension_s",
            "nonzero_extension_ticks", "gustatory_brain_ticks", "intervention_realization", "fixed_leg_realization")},
        "confirmed_best_repeat": {k: summaries["confirmed_best"][k] for k in (
            "mean_nearer_distal_gap_extension_mm", "min_nearer_distal_gap_extension_mm", "support_fraction",
            "distal_actual_union_s", "distal_compressive_union_s",
            "distal_compressive_union_during_extension_s", "longest_contiguous_distal_compressive_during_extension_s",
            "nonzero_extension_ticks", "gustatory_brain_ticks", "intervention_realization", "fixed_leg_realization")},
        "confirmed_best_mean_gap_difference_from_first_single_mm": summaries["confirmed_best"]["mean_nearer_distal_gap_extension_mm"] - summaries["labrum_right_p015"]["mean_nearer_distal_gap_extension_mm"],
        "comparison_note": "Single-DOF mean-gap screening is descriptive. A large gap and reduced support indicate slip/fall, not intentional feeding; solver-compressive distal contact during extension is the contact-only score. No claim of consumption is made.",
    }
    (OUT / "selection.json").write_text(json.dumps(decision, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(decision, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
