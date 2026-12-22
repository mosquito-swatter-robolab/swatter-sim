"""Independently audit experiment 25's four-cell seed-6/7 flight grid.

The 2x2 cells combine the 12/18 cm source of the odor mean with the 12/18 cm
source of the odor contrast while the background field stays at 18 cm:

    18/18  PG_<seed>_<layout>_<suffix>_L18
    12/18  PG_<seed>_<layout>_<suffix>_L18_M
    18/12  PG_<seed>_<layout>_<suffix>_L18_C
    12/12  PG_<seed>_<layout>_<suffix>_L18_MC

Inputs are recomputed with verify_fruit_steering_20.audit, including the
restored mean/contrast. Targets and the event-log path come from experiment 22.
Missing or empty trials are preserved as unavailable rows rather than dropped.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

from verify_fruit_steering_20 import DT, ROOT, audit, read
from verify_fruit_steering_22 import EVENT_LOG, TARGETS

OUT = ROOT / "reports/fruit-steering-25"
SEEDS = (6, 7)
CONDITIONS = {
    "18/18": ("", None, (18, 18)),
    "12/18": ("_M", "M", (12, 18)),
    "18/12": ("_C", "C", (18, 12)),
    "12/12": ("_MC", "MC", (12, 12)),
}
RESTORE_CONDITIONS = ("12/18", "18/12", "12/12")
LOG_STAGES = {
    "land": "de la comida #2",
    "feed": "llegó a la comida #2",
    "rest": "saciada de la comida #2",
}
FIELDS = (
    "seed", "layout", "condition", "mean_source_cm", "contrast_source_cm",
    "restore", "raw", "available", "reason", "active", "active_mean",
    "active_contrast", "ticks", "orn_samples", "duration_s",
    "flight_start_label", "flight_end_exclusive", "entry_8s_label",
    "entry_12s_label", "min_8s_cm", "min_12s_cm", "later_entry_label",
    "later_entry_mode", "bearing_deg", "onset_xy_cm", "onset_3d_cm",
    "max_rate_error_hz", "max_contrast_error", "target_landing_s",
    "ground_search_s", "target_feed_s", "feed_rate_hz", "feed_threshold_hz",
    "first_flight_entry_full_s", "target_rest_s", "ordered_by_end",
    "ordered_complete", "timeline_anomalies", "log_matches", "failures",
)


def folder(out, seed, layout, condition):
    suffix = "existing" if layout == "original" else "reflected"
    return out / f"PG_{seed}_{layout}_{suffix}_L18{CONDITIONS[condition][0]}"


def unavailable_reason(path):
    if not path.is_dir():
        return "missing directory"
    required = ("trajectory.csv", "orn.csv", "fruit_geometry.json",
                EVENT_LOG.as_posix())
    missing = [name for name in required if not (path / name).is_file()]
    if missing:
        return "missing " + ", ".join(missing)
    empty = [name for name in required if (path / name).stat().st_size == 0]
    if empty:
        return "empty " + ", ".join(empty)
    return None


def inputs(path, condition):
    """Recompute both restored components and report which one changed input."""
    mean_changed = contrast_changed = False
    for row in read(path / "orn.csv"):
        assert float(row["lambda_cm"]) == 18 and float(row["scale_hz"]) == 120
        dx = float(row["target_x"]) - float(row["x"])
        dy = float(row["target_y"]) - float(row["y"])
        yaw = float(row["yaw"])
        hz = float(row["scale_hz"])
        samples = {}
        for decay in (18, 12):
            samples[decay] = tuple(
                hz * math.exp(-math.hypot(dx + side * .03 * math.sin(yaw),
                                          dy - side * .03 * math.cos(yaw)) / decay)
                for side in (1, -1))
        mean18 = sum(samples[18]) / 2
        mean12 = sum(samples[12]) / 2
        l12, r12 = samples[12]
        c18 = max(-.6, min(.6, 240 * (samples[18][0] - samples[18][1]) /
                            sum(samples[18])))
        c12 = max(-.6, min(.6, 240 * (l12 - r12) / (l12 + r12)))
        mean_changed |= abs(mean12 - mean18) > 1e-12
        contrast_changed |= abs(c12 - c18) > 1e-12
    return mean_changed, contrast_changed


def timeline(path, rows, score):
    """Experiment 22's stage definitions, but failed stages become observations."""
    log = (path / EVENT_LOG).read_text(encoding="utf8")
    assert "Video:" in log
    stages = {}
    anomalies = []
    feed_rate = feed_threshold = None
    previous = None
    for i, row in enumerate(rows):
        mode = row["mode"]
        if previous is not None and mode == previous["mode"]:
            previous = row
            continue
        before = previous["mode"] if previous else ""
        t = float(row["t"])
        at_target = int(row["food_index"]) == 1
        if mode == "ATERRIZA" and before == "VUELA":
            if at_target and float(row["food_distance_xy_pre_cm"]) < 3:
                stages.setdefault("land", t)
            else:
                anomalies.append("off_target_landing")
        if mode == "BUSCA" and before == "ATERRIZA" and "land" in stages:
            stages.setdefault("ground", t)
        if mode == "COME" and before == "BUSCA" and at_target and "ground" in stages:
            if (float(row["food_distance_xy_pre_cm"]) < .6
                    and int(row["taste_zone_pre"]) == 1
                    and float(row["hunger"]) > .2):
                first_taste = i
                while (first_taste > 0
                       and int(rows[first_taste - 1]["taste_zone_pre"])
                       and rows[first_taste - 1]["mode"] == "BUSCA"):
                    first_taste -= 1
                feed_threshold = max(
                    6., 1.5 * float(rows[first_taste]["proboscis_hz"]) + 3.)
                feed_rate = float(row["proboscis_hz"])
                if feed_rate <= feed_threshold:
                    anomalies.append("feed_below_threshold")
                stages.setdefault("feed", t)
            else:
                anomalies.append("come_outside_taste_zone")
        if mode == "DESCANSA" and before == "COME" and at_target and "feed" in stages:
            if (int(row["meals"]) > int(previous["meals"])
                    and float(row["hunger"]) == 0):
                stages.setdefault("rest", t)
            else:
                anomalies.append("rest_without_meal")
        previous = row
    entry_full = next((float(row["t"]) for row in rows
                       if row["mode"] == "VUELA"
                       and float(row["t"]) < score["flight_end_exclusive"]
                       and float(row["distance_cm"]) <= 2), None)
    entry = score["entry_12s_label"]
    ordered = (entry is not None and "rest" in stages
               and entry < stages["land"] < stages["ground"]
               < stages["feed"] < stages["rest"])
    log_matches = {key: (LOG_STAGES[key] in log if key in stages else None)
                   for key in LOG_STAGES}
    return dict(target_landing_s=stages.get("land"),
                ground_search_s=stages.get("ground"),
                target_feed_s=stages.get("feed"),
                feed_rate_hz=feed_rate, feed_threshold_hz=feed_threshold,
                target_rest_s=stages.get("rest"),
                first_flight_entry_full_s=entry_full,
                ordered_by_end=(entry_full is not None and "rest" in stages
                                and entry_full < stages["land"]),
                ordered_complete=ordered,
                timeline_anomalies=";".join(anomalies),
                log_matches=";".join(f"{k}={v}" for k, v in log_matches.items()))


def score_cell(path, seed, layout, condition):
    restore = CONDITIONS[condition][1]
    score, initial, errors = audit(path, "PG", TARGETS[layout], restore)
    assert max(errors) < 1e-9
    assert all(0 <= float(row[k]) <= 192 + 1e-9
               for row in read(path / "orn.csv") for k in ("sent_L", "sent_R"))
    rows = read(path / "trajectory.csv")
    assert len(rows) == 80001 or rows[-1]["mode"] == "DESCANSA"
    mean_changed, contrast_changed = inputs(path, condition)
    active_mean = mean_changed and "M" in (restore or "")
    active_contrast = contrast_changed and "C" in (restore or "")
    active = bool(initial) and ((not restore) or
                                (("M" not in restore or active_mean)
                                 and ("C" not in restore or active_contrast)))
    cell = dict(seed=seed, layout=layout, condition=condition,
                mean_source_cm=CONDITIONS[condition][2][0],
                contrast_source_cm=CONDITIONS[condition][2][1],
                restore=restore or "", available=True, reason="",
                active=active, active_mean=active_mean,
                active_contrast=active_contrast,
                ticks=len(rows), orn_samples=len(read(path / "orn.csv")),
                duration_s=len(rows) * DT,
                bearing_deg=initial.get("bearing_deg"),
                onset_xy_cm=(math.dist(initial["pose"][:2], TARGETS[layout][:2])
                             if initial else None),
                onset_3d_cm=(math.dist(initial["pose"][:3], TARGETS[layout])
                             if initial else None),
                max_rate_error_hz=errors[0], max_contrast_error=errors[1])
    cell.update(score)
    cell["raw"] = path.relative_to(ROOT).as_posix()
    cell.update(timeline(path, rows, score))
    failures = []
    if score["flight_start_label"] is None:
        failures.append("no_flight")
    if score["entry_8s_label"] is None:
        failures.append("no_2cm_entry_8s")
    if score["entry_12s_label"] is None:
        failures.append("no_2cm_entry_12s")
    if cell["target_landing_s"] is None:
        failures.append("no_target_landing")
    if cell["target_feed_s"] is None:
        failures.append("no_target_feeding")
    if cell["target_rest_s"] is None:
        failures.append("no_target_rest")
    if not cell["ordered_complete"]:
        failures.append("incomplete_timeline")
    if restore and not active:
        failures.append("inactive_intervention")
    cell["failures"] = ";".join(failures)
    return cell, initial


def missing_cell(seed, layout, condition, path, reason):
    row = dict(seed=seed, layout=layout, condition=condition,
               mean_source_cm=CONDITIONS[condition][2][0],
               contrast_source_cm=CONDITIONS[condition][2][1],
               restore=CONDITIONS[condition][1] or "",
               raw=path.relative_to(ROOT).as_posix(), available=False,
               reason=reason, active=False, failures="unavailable")
    return row


def prefix_digest(path, ticks):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for _ in range(ticks + 1):
            line = handle.readline()
            assert line, "trajectory shorter than its recorded prefix"
            digest.update(line)
    return digest.hexdigest()


def compare_group(cells):
    present = {name: cell for name, cell in cells.items()
               if cell["available"]}
    ticks = {name: (cell["initial"].get("tick") if cell["initial"] else None)
             for name, cell in present.items()}
    known = {value for value in ticks.values() if value is not None}
    assert len(known) <= 1, "initial input ticks differ between cells"
    tick = next(iter(known), None)
    hashes = {}
    if tick is not None:
        reference = next(cell["initial"] for cell in present.values()
                         if cell["initial"]
                         and cell["initial"].get("tick") == tick)
        for name, cell in present.items():
            if cell["initial"]:
                assert cell["initial"] == reference, \
                    "pre-input pose or odor state differs"
                hashes[name] = prefix_digest(
                    cell["path"] / "trajectory.csv", tick)
    equal = (len(hashes) == len(CONDITIONS) and len(set(hashes.values())) == 1)
    if len(hashes) >= 2:
        assert len(set(hashes.values())) == 1, "four-cell input prefix diverged"
    geometry = [cell["path"] / "fruit_geometry.json" for cell in present.values()]
    if len(geometry) >= 2:
        blob = geometry[0].read_bytes()
        assert all(path.read_bytes() == blob for path in geometry[1:]), \
            "fruit geometry differs between cells"
    distances = {name: (present[name].get("min_12s_cm")
                        if name in present else None)
                 for name in CONDITIONS}
    effects = {}
    if all(value is not None for value in distances.values()):
        effects = dict(
            mean_at_contrast18_cm=distances["12/18"] - distances["18/18"],
            mean_at_contrast12_cm=distances["12/12"] - distances["18/12"],
            contrast_at_mean18_cm=distances["18/12"] - distances["18/18"],
            contrast_at_mean12_cm=distances["12/12"] - distances["12/18"],
        )
        effects["signed_interaction_cm"] = (
            distances["12/12"] - distances["12/18"]
            - distances["18/12"] + distances["18/18"])
        effects["mean_effect_sign_flips"] = sign_flip(
            effects["mean_at_contrast18_cm"], effects["mean_at_contrast12_cm"])
        effects["contrast_effect_sign_flips"] = sign_flip(
            effects["contrast_at_mean18_cm"], effects["contrast_at_mean12_cm"])
    return dict(
        four_cell_prefix_equal=equal,
        prefix_ticks=tick,
        prefix_sha256=hashes,
        geometry_identical=(len(geometry) == len(CONDITIONS)
                            and len({hashlib.sha256(
                                path.read_bytes()).hexdigest()
                                for path in geometry}) == 1),
        interactions_complete=bool(effects),
        interventions_active=all(
            name in present and present[name]["active"]
            for name in RESTORE_CONDITIONS),
        **effects)


def sign_flip(left, right):
    if left is None or right is None:
        return None
    if abs(left) < 1e-12 or abs(right) < 1e-12:
        return False
    return (left > 0) != (right > 0)


def run(out, seeds):
    records = []
    groups = {}
    for seed in seeds:
        groups[seed] = {}
        for layout in TARGETS:
            cells = {}
            for condition in CONDITIONS:
                path = folder(out, seed, layout, condition)
                reason = unavailable_reason(path)
                if reason:
                    records.append(missing_cell(seed, layout, condition, path,
                                                reason))
                    continue
                cell, initial = score_cell(path, seed, layout, condition)
                cell["path"] = path
                cell["initial"] = initial
                cells[condition] = cell
                records.append(cell)
            groups[seed][layout] = compare_group(cells)
    available = sum(row["available"] for row in records)
    all_prefix = all(value["four_cell_prefix_equal"]
                     for group in groups.values() for value in group.values())
    all_geometry = all(value["geometry_identical"]
                       for group in groups.values() for value in group.values())
    expected = len(seeds) * len(TARGETS) * len(CONDITIONS)
    status = ("complete" if available == expected and all_prefix
              and all_geometry else "incomplete_inputs")
    max_rate_error = max((row["max_rate_error_hz"] for row in records
                          if row["available"]), default=None)
    max_contrast_error = max((row["max_contrast_error"] for row in records
                              if row["available"]), default=None)
    failed = [row["raw"] for row in records if row["available"]
              and row["failures"]]
    inactive = [row["raw"] for row in records if row["available"]
                and row["active"] is False
                and row["condition"] in RESTORE_CONDITIONS]
    validation = dict(
        status=status,
        settings=dict(seeds=list(seeds), layouts=list(TARGETS), dt=DT,
                      conditions={name: dict(restore=value[1],
                                             mean_source_cm=value[2][0],
                                             contrast_source_cm=value[2][1])
                                  for name, value in CONDITIONS.items()},
                      background_lambda_cm=18, gain=240, clip=.6,
                      sources_cm=(12, 18)),
        available_cells=available, expected_cells=len(seeds) * len(TARGETS)
        * len(CONDITIONS),
        input_recompute=dict(max_rate_error_hz=max_rate_error,
                             max_contrast_error=max_contrast_error,
                             tolerance=1e-9),
        four_cell_prefix_equal=all_prefix,
        geometry_identical=all_geometry,
        groups={str(seed): {layout: value
                            for layout, value in group.items()}
                for seed, group in groups.items()},
        unavailable=[dict(raw=row["raw"], reason=row["reason"])
                     for row in records if not row["available"]],
        inactive_interventions=inactive,
        cells_with_failures=failed,
        notes=["Two source levels do not establish continuous monotonicity.",
               "Signed interaction = D(12,12) - D(12,18) - D(18,12) + D(18,18) "
               "for the 12 s first-flight minimum distance.",
               "Missing and inactive cells are retained, not dropped."],
    )
    out.mkdir(parents=True, exist_ok=True)
    with (out / "flight_results.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)
    (out / "flight_validation.json").write_text(json.dumps(validation, indent=2))
    print(json.dumps(dict(status=status, available=available,
                          inactive=inactive, failed=failed,
                          interactions={str(seed): {layout: value.get(
                              "signed_interaction_cm")
                              for layout, value in group.items()}
                              for seed, group in groups.items()}), indent=2))
    return validation


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reports", type=Path, default=OUT)
    args = parser.parse_args()
    run(args.reports, SEEDS)


if __name__ == "__main__":
    main()

