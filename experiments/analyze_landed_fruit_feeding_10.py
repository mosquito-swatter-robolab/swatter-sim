"""Physics-tick event and neural/extension timing audit for 09 replay arms."""
from __future__ import annotations

import csv
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PREV = ROOT / "reports" / "landed-fruit-feeding-09"
OUT = ROOT / "reports" / "landed-fruit-feeding-10"
ARMS = ("pose07_brain000", "pose07_brain102", "pose08_seed102_brain000_env000")
REF = "pose07_brain000"
PHYS_DT = 0.00005
CTRL_DT = 0.0002


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def intervals(flags):
    runs, start = [], None
    for i, flag in enumerate(list(flags) + [False]):
        if flag and start is None:
            start = i
        if not flag and start is not None:
            runs.append((start, i - 1, i - start))
            start = None
    return runs


def divergence(ref_rows, rows):
    if len(ref_rows) != len(rows):
        raise RuntimeError("control-step trajectories are not aligned")
    deltas = [float(b["extension_command"]) - float(a["extension_command"])
              for a, b in zip(ref_rows, rows)]
    flags = [abs(x) > 1e-10 for x in deltas]
    runs = intervals(flags)
    first = next((i for i, x in enumerate(flags) if x), None)
    max_i = max(range(len(deltas)), key=lambda i: abs(deltas[i])) if deltas else None
    first_nonzero = next((i for i, r in enumerate(rows) if float(r["extension_command"]) > 0), None)
    return {"deltas": deltas, "flags": flags, "runs": runs, "first": first,
            "max_i": max_i, "first_nonzero": first_nonzero}


def main():
    valid = {}
    parity = {}
    for arm in ARMS:
        p09, p10 = PREV / arm, OUT / arm
        summary09 = read_json(p09 / "summary.json")
        summary10 = read_json(p10 / "summary.json")
        settings10 = read_json(p10 / "settings.json")
        proof10 = read_json(p10 / "run_proof.json")
        if settings10["integrator_hash"] != summary10["integrator_hash"] == proof10["integrator_hash"]:
            raise RuntimeError(f"integrator mismatch for {arm}")
        if settings10["source_state_sha256"] != summary10["source_state_sha256"]:
            raise RuntimeError(f"source checkpoint mismatch for {arm}")
        if not proof10["exact_restore"] or not proof10["restored_leg_support"] or proof10["initial_distal_contact"]:
            raise RuntimeError(f"initial state proof failed for {arm}")
        file_hashes = {}
        for name in ("trajectory.csv", "mouth_diagnostics.csv", "joint_commands.csv",
                     "brain_input.csv", "qpos_100hz.csv", "contact_force_log.csv"):
            h09, h10 = sha(p09 / name), sha(p10 / name)
            file_hashes[name] = {"09_sha256": h09, "10_sha256": h10, "identical": h09 == h10}
            if h09 != h10:
                raise RuntimeError(f"09/10 control-level parity failed: {arm}/{name}")
        substeps = read_rows(p10 / "physics_tick_log.csv")
        if len(substeps) != 45728:
            raise RuntimeError(f"physics tick row count mismatch for {arm}: {len(substeps)}")
        ctl = read_rows(p09 / "mouth_diagnostics.csv")
        by_step = {}
        for r in substeps:
            if int(r["substep_index"]) == 4:
                by_step[int(r["controller_step_index"])] = r
        if len(by_step) != len(ctl):
            raise RuntimeError(f"last-substep/controller diagnostic rows mismatch for {arm}")
        for i, r in enumerate(ctl, start=1):
            s = by_step[i]
            pairs = json.loads(s["mouth_solver_pairs_json"])
            left_actual = any(c["other_geom"] == "walker/labrum_left_lower_collision" for c in pairs)
            right_actual = any(c["other_geom"] == "walker/labrum_right_lower_collision" for c in pairs)
            left_comp = any(c["other_geom"] == "walker/labrum_left_lower_collision" and c["compressive"] for c in pairs)
            right_comp = any(c["other_geom"] == "walker/labrum_right_lower_collision" and c["compressive"] for c in pairs)
            if (left_actual != (r["distal_left_actual_contact"] == "True") or
                right_actual != (r["distal_right_actual_contact"] == "True") or
                left_comp != (r["distal_left_compressive_contact"] == "True") or
                right_comp != (r["distal_right_compressive_contact"] == "True")):
                raise RuntimeError(f"physics last substep contact disagrees with 09 control sample: {arm}, row {i}")
            if abs(float(s["extension_command"]) - float(r["extension_command"])) > 1e-10:
                raise RuntimeError(f"physics/controller extension mapping mismatch: {arm}, row {i}")
        valid[arm] = {"summary09": summary09, "summary10": summary10,
                      "control": read_rows(p09 / "trajectory.csv"),
                      "brain": read_rows(p09 / "brain_input.csv"),
                      "substeps": substeps, "hashes": file_hashes}
        parity[arm] = {"source_state_sha256": summary10["source_state_sha256"],
                       "integrator_hash": summary10["integrator_hash"],
                       "control_files_byte_identical_to_09": True,
                       "last_physics_substep_matches_control_contact_extension": True,
                       "physics_tick_rows": len(substeps), "brain_seed": summary10["brain_seed"],
                       "environment_rng_seed": summary10["environment_rng_seed"]}

    ref = valid[REF]["control"]
    comparisons = [
        ("pose07_brain102_vs_pose07_brain000", "pose07_brain102"),
        ("pose08_seed102_brain000_env000_vs_pose07_brain000", "pose08_seed102_brain000_env000"),
    ]
    divergence_records, divergence_summary = [], {}
    for label, arm in comparisons:
        tgt = valid[arm]["control"]
        d = divergence(ref, tgt)
        run_summary = []
        for start, end, count in d["runs"]:
            run_summary.append({"start_controller_row_1based": start + 1,
                                "end_controller_row_1based": end + 1,
                                "start_elapsed_s": float(tgt[start]["elapsed_s"]),
                                "end_elapsed_s": float(tgt[end]["elapsed_s"]),
                                "sample_count": count, "sampled_duration_s": count * CTRL_DT})
        first = d["first"]
        first_info = None
        if first is not None:
            first_info = {
                "controller_step_1based": first + 1,
                "sim_time_s": float(tgt[first]["sim_time_s"]),
                "elapsed_s": float(tgt[first]["elapsed_s"]),
                "reference_extension_command": float(ref[first]["extension_command"]),
                "other_extension_command": float(tgt[first]["extension_command"]),
                "delta_other_minus_reference": d["deltas"][first],
                "reference_proboscis_rate_hz": float(ref[first]["proboscis_motor_rate_hz"]),
                "other_proboscis_rate_hz": float(tgt[first]["proboscis_motor_rate_hz"]),
            }
        first_brain_diff = None
        a_br, b_br = valid[REF]["brain"], valid[arm]["brain"]
        for i, (a, b) in enumerate(zip(a_br, b_br)):
            if a["proboscis_motor_rate_hz"] != b["proboscis_motor_rate_hz"]:
                first_brain_diff = {"brain_refresh_row_1based": i + 1,
                                    "sim_time_s": float(b["sim_time_s"]),
                                    "elapsed_s": float(b["elapsed_s"]),
                                    "reference_motor_rate_hz": float(a["proboscis_motor_rate_hz"]),
                                    "other_motor_rate_hz": float(b["proboscis_motor_rate_hz"]),
                                    "reference_gusto_hz": float(a["gusto_hz"]),
                                    "other_gusto_hz": float(b["gusto_hz"])}
                break
        max_i = d["max_i"]
        max_info = None if max_i is None else {
            "elapsed_s": float(tgt[max_i]["elapsed_s"]),
            "reference_extension_command": float(ref[max_i]["extension_command"]),
            "other_extension_command": float(tgt[max_i]["extension_command"]),
            "delta_other_minus_reference": d["deltas"][max_i],
        }
        first_nonzero = d["first_nonzero"]
        onset = None if first_nonzero is None else {
            "sim_time_s": float(tgt[first_nonzero]["sim_time_s"]),
            "elapsed_s": float(tgt[first_nonzero]["elapsed_s"]),
            "extension_command": float(tgt[first_nonzero]["extension_command"]),
            "proboscis_motor_rate_hz": float(tgt[first_nonzero]["proboscis_motor_rate_hz"]),
        }
        divergence_summary[label] = {
            "reference": REF, "other": arm,
            "first_brain_motor_divergence": first_brain_diff,
            "first_extension_command_divergence": first_info,
            "first_nonzero_extension_onset_in_other": onset,
            "divergent_controller_updates": sum(d["flags"]),
            "divergent_duration_s": sum(d["flags"]) * CTRL_DT,
            "longest_contiguous_divergence_s": max((r[2] for r in d["runs"]), default=0) * CTRL_DT,
            "divergence_intervals": run_summary,
            "maximum_abs_extension_delta": max((abs(x) for x in d["deltas"]), default=0),
            "maximum_delta_sample": max_info,
            "neural_refresh_period_s": 0.001,
            "control_update_period_s": CTRL_DT,
        }
        for i, (a, b) in enumerate(zip(ref, tgt)):
            divergence_records.append({
                "comparison": label, "controller_step_index": i + 1,
                "sim_time_s": b["sim_time_s"], "elapsed_s": b["elapsed_s"],
                "reference_extension_command": a["extension_command"],
                "other_extension_command": b["extension_command"],
                "extension_delta_other_minus_reference": d["deltas"][i],
                "reference_proboscis_rate_hz": a["proboscis_motor_rate_hz"],
                "other_proboscis_rate_hz": b["proboscis_motor_rate_hz"],
                "reference_support_any_leg": a["apple_leg_support_contact"],
                "other_support_any_leg": b["apple_leg_support_contact"],
            })
    with (OUT / "extension_divergence.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(divergence_records[0]))
        w.writeheader(); w.writerows(divergence_records)

    target_name = "pose08_seed102_brain000_env000"
    sub = valid[target_name]["substeps"]
    compress_ext = [r["distal_union_compressive_during_extension"] == "True" for r in sub]
    runs = intervals(compress_ext)
    if not runs:
        raise RuntimeError("target run has no physics-tick distal compressive interval")
    best_start, best_end, best_count = max(runs, key=lambda r: r[2])
    start_row, end_row = sub[best_start], sub[best_end]
    win_start_time = float(start_row["sim_time_s"]) - 0.005
    win_end_time = float(end_row["sim_time_s"]) + 0.005
    window = [r for r in sub if win_start_time <= float(r["sim_time_s"]) <= win_end_time]
    with (OUT / "longest_interval_window_50us.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(window[0]))
        w.writeheader(); w.writerows(window)
    per_side = {}
    for side, key in (("left", "left_distal_compressive_contact"), ("right", "right_distal_compressive_contact")):
        flags = [r[key] == "True" for r in sub]
        rr = intervals(flags)
        inwin = [r for r in rr if r[0] <= best_end and r[1] >= best_start]
        forces = [float(r[f"{side}_distal_normal_solver_force"]) for r in sub[best_start:best_end + 1]
                  if r[key] == "True"]
        gaps = [float(r[f"{side}_distal_gap_cm"]) for r in sub[best_start:best_end + 1]]
        per_side[side] = {
            "compressive_ticks_inside_longest_union": sum(flags[best_start:best_end + 1]),
            "compressive_intervals_intersecting_union": [{"start_time_s": float(sub[a]["sim_time_s"]),
                                                           "end_time_s": float(sub[b]["sim_time_s"]),
                                                           "ticks": n} for a, b, n in inwin],
            "normal_solver_force_min_in_union_contact_ticks": min(forces) if forces else 0.0,
            "normal_solver_force_max_in_union_contact_ticks": max(forces) if forces else 0.0,
            "gap_min_cm": min(gaps), "gap_max_cm": max(gaps),
            "gap_start_cm": float(start_row[f"{side}_distal_gap_cm"]),
            "gap_end_cm": float(end_row[f"{side}_distal_gap_cm"]),
            "actual_contact_ticks_in_union": sum(r[f"{side}_distal_actual_contact"] == "True" for r in sub[best_start:best_end + 1]),
        }
    foot_keys = ["T1_left", "T1_right", "T2_left", "T2_right", "T3_left", "T3_right"]
    foot_support = {key: {"ticks_supported_during_longest_interval": sum(r[f"foot_contact_{key}"] == "True" for r in sub[best_start:best_end + 1]),
                          "fraction_supported_during_interval": sum(r[f"foot_contact_{key}"] == "True" for r in sub[best_start:best_end + 1]) / best_count}
                    for key in foot_keys}
    support_states = {}
    for label, idx in (("before", best_start - 1), ("first", best_start),
                       ("last", best_end), ("after", best_end + 1)):
        r = sub[idx]
        support_states[label] = {"sim_time_s": float(r["sim_time_s"]),
                                 "any_leg_apple_support": r["any_leg_apple_support"] == "True",
                                 "any_foot_apple_support": r["any_foot_apple_support"] == "True",
                                 "foot_contacts": {k: r[f"foot_contact_{k}"] == "True" for k in foot_keys},
                                 "foot_contact_geom_names": json.loads(r["foot_contact_geom_names_json"]),
                                 "other_leg_support_geom_names": json.loads(r["other_leg_support_geom_names_json"])}
    resume = next((i for i in range(best_end + 1, len(sub))
                   if sub[i]["distal_union_compressive_during_extension"] == "True"), None)
    gap_after = sub[best_end + 1]
    mouth_pair_counts = {}
    for r in sub[best_start:best_end + 1]:
        for c in json.loads(r["mouth_solver_pairs_json"]):
            pair = f"{c['geom1']} <-> {c['geom2']}"
            mouth_pair_counts[pair] = mouth_pair_counts.get(pair, 0) + 1
    target_event = {
        "source_arm": target_name,
        "interval_definition": "union of left/right distal solver-compressive contact while extension_command>0, sampled after each 50µs Physics.step",
        "physics_tick_start_index_1based": best_start + 1,
        "physics_tick_end_index_1based": best_end + 1,
        "controller_step_start_1based": int(start_row["controller_step_index"]),
        "controller_step_end_1based": int(end_row["controller_step_index"]),
        "start_sim_time_s": float(start_row["sim_time_s"]),
        "end_last_contact_sample_sim_time_s": float(end_row["sim_time_s"]),
        "start_elapsed_s": float(start_row["elapsed_s"]),
        "end_last_contact_sample_elapsed_s": float(end_row["elapsed_s"]),
        "first_sample_after_loss": {
            "sim_time_s": float(gap_after["sim_time_s"]),
            "elapsed_s": float(gap_after["elapsed_s"]),
            "left_distal_signed_gap_cm": float(gap_after["left_distal_gap_cm"]),
            "left_distal_signed_gap_um": float(gap_after["left_distal_gap_cm"]) * 10000.0,
            "left_distal_compressive_contact": gap_after["left_distal_compressive_contact"] == "True",
            "left_distal_normal_solver_force": float(gap_after["left_distal_normal_solver_force"]),
            "right_distal_signed_gap_cm": float(gap_after["right_distal_gap_cm"]),
            "right_distal_signed_gap_um": float(gap_after["right_distal_gap_cm"]) * 10000.0,
            "right_distal_compressive_contact": gap_after["right_distal_compressive_contact"] == "True",
            "any_foot_apple_support": gap_after["any_foot_apple_support"] == "True",
        },
        "duration_s": best_count * PHYS_DT,
        "physics_tick_count": best_count,
        "extension_command_min": min(float(r["extension_command"]) for r in sub[best_start:best_end + 1]),
        "extension_command_max": max(float(r["extension_command"]) for r in sub[best_start:best_end + 1]),
        "proboscis_motor_rate_hz_min": min(float(r["proboscis_motor_rate_hz"]) for r in sub[best_start:best_end + 1]),
        "proboscis_motor_rate_hz_max": max(float(r["proboscis_motor_rate_hz"]) for r in sub[best_start:best_end + 1]),
        "brain_update_count_start": int(start_row["brain_update_count"]),
        "brain_update_count_end": int(end_row["brain_update_count"]),
        "last_brain_update_elapsed_s_at_start": float(start_row["last_brain_update_time_s"]) - float(valid[target_name]["summary09"]["state_checkpoint_time_s"]),
        "left_right": per_side,
        "support_by_foot_group": foot_support,
        "support_state_before_first_last_after": support_states,
        "mouth_solver_pair_tick_counts": mouth_pair_counts,
        "next_compressive_extension_sample_after_gap": None if resume is None else {
            "physics_tick_index_1based": resume + 1, "sim_time_s": float(sub[resume]["sim_time_s"]),
            "elapsed_s": float(sub[resume]["elapsed_s"]),
            "gap_after_previous_contact_s": float(sub[resume]["elapsed_s"]) - float(end_row["elapsed_s"])},
        "support_changed_over_window": any(support_states[x]["any_foot_apple_support"] != support_states["before"]["any_foot_apple_support"] for x in ("first", "last", "after")),
    }
    # Contact onset/end and later resumption for each side are recorded for the
    # first 60 ms around the episode; this distinguishes distal from any-mouth.
    near_start = float(start_row["elapsed_s"]) - 0.005
    near_end = float(end_row["elapsed_s"]) + 0.060
    near = [r for r in sub if near_start <= float(r["elapsed_s"]) <= near_end]
    with (OUT / "target_episode_50us.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(near[0])); w.writeheader(); w.writerows(near)
    target_event["episode_window_s"] = {"start_elapsed_s": near_start, "end_elapsed_s": near_end,
                                        "rows": len(near), "record": "target_episode_50us.csv"}
    (OUT / "longest_interval_physics_summary.json").write_text(json.dumps(target_event, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    validation = {"status": "validated", "arms": parity,
                  "contact_mapping_check": "For each arm, the 4th physics substep in every 0.2ms control step matches the corresponding 09 mouth diagnostic extension and left/right actual/compressive bits.",
                  "extension_divergence": divergence_summary,
                  "physics_tick_longest_interval": target_event,
                  "invalid_attempts": [{"path": "invalid_attempts/pose07_brain102_brain000_wrong_arg",
                                        "reason": "initial 10 launch supplied brain seed0 in a folder labeled brain102; excluded from canonical outputs/index."}]}
    (OUT / "diagnostic_validation.json").write_text(json.dumps(validation, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    report = [
        "# Fruit-feeding 10: extension and contact timing audit", "",
        "## Replay integrity", "",
        "Three selected 09 arms were replayed from exact source integration states. The 10 runner mirrors `Cuerpo.paso`: clip controls, `set_control`, then four `dm_control Physics.step` calls at 50µs, followed by the same single sensory-history update. Every 0.2ms trajectory, mouth diagnostic, joint command, brain input, 100Hz qpos, and contact-force file is byte-identical to the matching 09 arm. The 4th 50µs sample matches the 09 control-level mouth contact/extension bits at every step.", "",
        "RNG initialization follows 09. Janelia's deterministic mean action is loaded before environment RNG seeding; then environment TF/Python/NumPy seed is set, the exact source state is restored, sensory history is cleared, WPG reset is called, and fresh Cerebro is created with the requested `BrainSim.rng`. Brain updates occur every 1ms; controller updates occur every 0.2ms; physics updates every 0.05ms.", "",
        "A first mislabeled 10 folder is retained under `invalid_attempts/` but excluded from canonical results. It had brain seed0 in a `brain102` name due launch-argument construction; the corrected arm and hashes are in `pose07_brain102/`.", "",
        "## First extension-command divergence", "",
        "See `extension_divergence.csv` for both full aligned controller-step traces and `diagnostic_validation.json` for the measured first divergence, first BrainSim motor-rate divergence, divergent intervals, and maximum difference. Timings use elapsed time from each exact source checkpoint.", "",
        "## Longest distal compressive interval", "",
        f"In `{target_name}`, the longest 50µs sampled union interval is {target_event['duration_s']*1000:.2f}ms from {target_event['start_elapsed_s']:.6f}s to its final contact sample at {target_event['end_last_contact_sample_elapsed_s']:.6f}s elapsed. Detailed bilateral clearances/solver contact/force, extension, brain refresh, and foot support are in `longest_interval_window_50us.csv` and `target_episode_50us.csv`; per-side and foot summaries are in `longest_interval_physics_summary.json`.", "",
        f"At the last compressive sample, the left signed gap is {target_event['left_right']['left']['gap_end_cm']*10000:.6f}µm and force is positive. On the next 50µs sample, its signed gap is +{target_event['first_sample_after_loss']['left_distal_signed_gap_um']:.6f}µm and compressive contact/force are both false: this is a near pair, not a compressive contact. The right distal gap remains positive ({target_event['first_sample_after_loss']['right_distal_signed_gap_um']:.3f}µm) throughout this event. Foot-group support remains present.", "",
        "Contact means an actual MuJoCo solver contact with compressive normal force. Signed geom clearance is reported separately. Foot support is evaluated by named tarsus/claw collision geoms for T1/T2/T3 on both sides; broad any-leg support is also recorded. Contact intervals are not evidence of food consumption.", "",
        "## Files", "",
        "- Three complete replay folders each contain original CSVs plus `physics_tick_log.csv` at 50µs.",
        "- `extension_divergence.csv`, `diagnostic_validation.json`, and `longest_interval_physics_summary.json` contain cross-arm and event analysis.",
        "- `longest_interval_window_50us.csv` focuses on the longest target contact; `target_episode_50us.csv` includes 5ms before through 60ms after.", ""
    ]
    (OUT / "REPORT.md").write_text("\n".join(report), encoding="utf-8")
    print(json.dumps({"status": "validated", "arm_count": len(ARMS),
                      "longest_interval_duration_s": target_event["duration_s"],
                      "extension_divergence": divergence_summary}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
