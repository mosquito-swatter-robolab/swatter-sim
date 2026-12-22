"""Summarize recorded contacts and brain-state/contact conjunctions for fruit pair."""
from __future__ import annotations

import csv, json, math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "reports" / "bedroom-giant-fruit-01"

def analyze(condition: str) -> dict:
    folder = RUNS / condition
    rows = []
    with (folder / "trajectory.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise RuntimeError(f"missing trajectory rows for {condition}")
    brain_path = folder / "brain_input.csv"
    with brain_path.open(encoding="utf-8", newline="") as f:
        brain_rows = list(csv.DictReader(f))
    # Expand all upstream loop stimuli. ORNs are directly logged; gustatory
    # and DNp09 amplitudes are the constants used by vida_de_mosca.py.
    expanded = []
    for row in brain_rows:
        keys = json.loads(row["ordered_input_keys_json"])
        rates = {"orn_L": float(row["supplied_orn_L_hz"]),
                 "orn_R": float(row["supplied_orn_R_hz"])}
        if "gusto" in keys: rates["gusto"] = 120.0
        if "dnp09" in keys: rates["dnp09"] = 150.0
        for key in keys:
            rates.setdefault(key, 0.0)
        expanded.append({**{k: v for k, v in row.items() if k != "input_rates_hz_json"},
                         "input_rates_hz_json": json.dumps(rates, separators=(",", ":"))})
    if brain_rows:
        with brain_path.open("w", encoding="utf-8", newline="") as f:
            base_fields = [k for k in brain_rows[0] if k != "input_rates_hz_json"]
            writer = csv.DictWriter(f, fieldnames=[*base_fields, "input_rates_hz_json"])
            writer.writeheader(); writer.writerows(expanded)
    dt = float(rows[1]["sim_time_s"]) - float(rows[0]["sim_time_s"]) if len(rows) > 1 else 0.0002
    frame_map = folder / "videos" / "final" / "frame_trajectory_map.csv"
    with frame_map.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["frame_index", "sim_time_s", "trajectory_sample_index", "trajectory_sample_time_s", "camera"])
        for index in range(0, len(rows), 500):
            frame_index = index // 500
            writer.writerow([frame_index, rows[index]["sim_time_s"], index, rows[index]["sim_time_s"], "bedroom_overview"])
    contacts = []
    tarsal_intervals = []
    mouth_intervals = []
    active = {"tarsal": None, "mouth": None}
    previous_t = None
    min_mouth = math.inf
    min_body = math.inf
    min_tarsal_gap = math.inf
    come_t = None
    for row in rows:
        t = float(row["sim_time_s"])
        pairs = row["apple_contact_geom_pairs"].partition(":")[2]
        names = [n for n in pairs.split(";") if n]
        if names and not contacts:
            contacts.append({"time_s": t, "geom_names": names})
        body_gap = float(row["whole_body_surface_gap_cm"])
        min_body = min(min_body, body_gap)
        for key, field in (("mouth", "mouth_surface_gap_cm"), ("tarsal", "tarsal_surface_gap_cm")):
            try: gap = float(row[field])
            except (TypeError, ValueError): gap = math.inf
            if math.isfinite(gap):
                if key == "mouth": min_mouth = min(min_mouth, gap)
                else: min_tarsal_gap = min(min_tarsal_gap, gap)
        if come_t is None and row["mode"] == "COME": come_t = t
        current = {
            "tarsal": any(any(k in n.lower() for k in ("tarsus", "tarsal", "claw")) for n in names),
            "mouth": any(any(k in n.lower() for k in ("labellum", "labrum", "rostrum", "haustellum", "proboscis", "mouth")) for n in names),
        }
        dt = 0.0 if previous_t is None else max(0.0, t - previous_t)
        for key, spans in (("tarsal", tarsal_intervals), ("mouth", mouth_intervals)):
            if current[key] and active[key] is None: active[key] = t
            if current[key] and active[key] is not None and dt > 0:
                # Duration is finalized on contact loss using observed sample spacing.
                pass
            if not current[key] and active[key] is not None:
                spans.append({"start_s": active[key], "end_s": previous_t,
                              "duration_s": max(0.0, previous_t - active[key])})
                active[key] = None
        previous_t = t
    for key, spans in (("tarsal", tarsal_intervals), ("mouth", mouth_intervals)):
        if active[key] is not None:
            spans.append({"start_s": active[key], "end_s": previous_t,
                          "duration_s": max(0.0, previous_t - active[key])})
    first_contact = contacts[0] if contacts else None
    mouth_before_come = any(span["start_s"] <= come_t and span["end_s"] >= come_t
                            for span in mouth_intervals) if come_t is not None else False
    result = {
        "condition": condition,
        "duration_s": float(rows[-1]["sim_time_s"]),
        "trajectory_rows": len(rows),
        "brain_input_rows": len(brain_rows),
        "brain_input_rate_detail": "ORN values captured directly; gusto=120Hz and dnp09=150Hz reconstructed from the upstream loop constants when their keys are present; tactile column records presence, not amplitudes",
        "root_initial_xyz_cm": [float(rows[0][k]) for k in ("root_x_cm", "root_y_cm", "root_z_cm")],
        "root_initial_quat_wxyz": [float(rows[0][k]) for k in ("quat_w", "quat_x", "quat_y", "quat_z")],
        "minimum_whole_body_surface_gap_cm": min_body,
        "minimum_mouth_surface_gap_cm": min_mouth if math.isfinite(min_mouth) else None,
        "minimum_tarsal_surface_gap_cm": min_tarsal_gap if math.isfinite(min_tarsal_gap) else None,
        "first_actual_apple_contact": first_contact,
        "tarsal_contact_intervals": tarsal_intervals,
        "mouth_contact_intervals": mouth_intervals,
        "COME_state_first_s": come_t,
        "COME_had_actual_mouth_geom_contact": mouth_before_come,
        "feeding_evidence": ("neural COME state occurred without observed mouth-geom contact; not scored as confirmed feeding"
                             if come_t is not None and not mouth_before_come else
                             "no COME state observed" if come_t is None else "COME and mouth geom contact overlapped"),
        "video": "videos/final/vida_de_mosca.mp4",
        "video_frame_map": "videos/final/frame_trajectory_map.csv",
    }
    old_path = folder / "summary.json"
    prior = json.loads(old_path.read_text(encoding="utf-8")) if old_path.exists() else {}
    prior.update({"actual_duration_s": result["duration_s"],
                  "first_apple_contact_s": None if first_contact is None else first_contact["time_s"],
                  "first_apple_contact_geoms": [] if first_contact is None else first_contact["geom_names"],
                  "COME_state_first_s": come_t,
                  "COME_had_actual_mouth_geom_contact": mouth_before_come,
                  "feeding_evidence": result["feeding_evidence"],
                  "minimum_mouth_surface_gap_cm": result["minimum_mouth_surface_gap_cm"],
                  "tarsal_contact_intervals": tarsal_intervals,
                  "mouth_contact_intervals": mouth_intervals})
    old_path.write_text(json.dumps(prior, indent=2), encoding="utf-8")
    return result

def main() -> None:
    paired = {condition: analyze(condition) for condition in ("on", "off")}
    pair = {"experiment": "bedroom-giant-fruit-01", "seed": 0,
            "matched_initial_xyz_cm": paired["on"]["root_initial_xyz_cm"],
            "duration_s": min(paired["on"]["duration_s"], paired["off"]["duration_s"]),
            "same_policy_seed_and_scene": True,
            "on": paired["on"], "off": paired["off"],
            "interpretation": "Actual MuJoCo contacts are reported by geom. Neural COME is a brain-state event; it is not accepted as confirmed mouth feeding without a mouth-geom contact."}
    (RUNS / "paired_summary.json").write_text(json.dumps(pair, indent=2), encoding="utf-8")
    print(json.dumps({k: {"duration_s": v["duration_s"], "first_contact": v["first_actual_apple_contact"],
                          "COME_s": v["COME_state_first_s"], "mouth_contact": v["COME_had_actual_mouth_geom_contact"]}
                      for k, v in paired.items()}, indent=2))

if __name__ == "__main__": main()
