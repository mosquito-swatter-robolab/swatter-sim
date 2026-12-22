"""Summarize seed-227 extended visual flights without altering their records."""
from __future__ import annotations
import json
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
import banana_guard
from banana_choice_gap import signed_surface_gap

OUT = ROOT / "reports" / "fly-vision" / "longflight-15s"
base = np.asarray(banana_guard._banana_pts(), dtype=float)
surfaces = {s: base + np.array([0.0, (-0.10 if s == "left" else 0.10), 0.0]) for s in ("left", "right")}
fruit_center = np.asarray(banana_guard.FRUIT, dtype=float)
wall_center_bounds = {"x": [-1.5, 1.5], "y": [-1.56462, 1.43538], "z": [0.0, 2.4]}
# x/y side walls are centered 25 mm in from navigable faces (half-width 25 mm);
# floor and ceiling are 25 mm thick, with floor surface at z=0.
room = {"x": [-1.475, 1.475], "y": [-1.53962, 1.41038], "z": [0.0, 2.375]}

def summarize(side: str):
    doc = json.loads((OUT / f"s227-{side}-vision.json").read_text(encoding="utf-8"))
    frames = doc["frames"]
    t = np.array([f["t_s"] for f in frames])
    xyz = np.array([f["xyz_m"] for f in frames])
    gaps = {k: np.array([signed_surface_gap(p, pts) for p in xyz]) for k, pts in surfaces.items()}
    # Reconstruct the preregistered 2 ms swept surface-gap test, interpolating each 10 ms segment.
    intervals = {}
    post_exit_min = {}
    for k, g in gaps.items():
        step = 0.002
        sub_t, sub_g = [], []
        for i in range(1, len(t)):
            n = int(round((t[i] - t[i-1]) / step))
            for j in range(1, n + 1):
                f = j / n
                p = xyz[i-1] + (xyz[i] - xyz[i-1]) * f
                sub_t.append(t[i-1] + (t[i] - t[i-1]) * f)
                sub_g.append(signed_surface_gap(p, surfaces[k]))
        sub_t, sub_g = np.asarray([t[0], *sub_t]), np.asarray([g[0], *sub_g])
        inside = sub_g <= 0.020
        starts = np.flatnonzero(inside & ~np.r_[False, inside[:-1]])
        ends = np.flatnonzero(inside & ~np.r_[inside[1:], False])
        intervals[k] = [{"entry_t_s": float(sub_t[a]), "exit_t_s": float(sub_t[b]),
                         "entry_gap_m": float(sub_g[a]), "exit_gap_m": float(sub_g[b]),
                         "is_reentry": bool(i > 0)} for i, (a, b) in enumerate(zip(starts, ends))]
        post_exit_min[k] = (None if not len(ends) or ends[-1] >= len(sub_g)-1 else
                            float(sub_g[ends[0]+1:].min()))
    # The source is odor-only; compute point distance separately from scored fruit surface.
    source = np.asarray(doc["metadata"]["source_xyz_m"], dtype=float)
    source_dist = np.linalg.norm(xyz - source, axis=1)
    # Room bounds are the inner faces of the static backdrop walls/floor/ceiling.
    bounds = np.array([room["x"], room["y"], room["z"]])
    beyond = np.any((xyz < bounds[:, 0]) | (xyz > bounds[:, 1]), axis=1)
    outside_idx = np.flatnonzero(beyond)
    # Each row names XY turning points where horizontal heading reverses sign.
    xy = xyz[:, :2]
    turns = []
    for dim, name in ((0, "x"), (1, "y")):
        v = np.diff(xy[:, dim]) / np.diff(t)
        signs = np.sign(v)
        idx = np.flatnonzero((signs[1:] * signs[:-1] < 0)) + 1
        idx = [i for i in idx if t[i] >= 0.5]
        turns.extend({"axis": name, "t_s": float(t[i]), "xyz_m": xyz[i].tolist()} for i in idx)
    qpos = np.array([f["fly_qpos"] for f in frames])
    cmd = np.array([f["cmd_yaw_rate_rad_s"] for f in frames])
    first5 = min(len(frames), 501)
    return {"seed": doc["seed"], "odor_side": side, "status": doc["status"],
            "frame_count": len(frames), "duration_s": float(t[-1]),
            "first_5s_qpos_and_commands_match_archived_5s_run": bool(
                np.array_equal(qpos[:first5], np.asarray([
                    f["fly_qpos"] for f in json.loads((ROOT / "reports" / "fly-vision" / "flight" /
                    f"s227-{side}-vision.json").read_text(encoding="utf-8"))["frames"]])) and
                np.array_equal(cmd[:first5], np.asarray([
                    f["cmd_yaw_rate_rad_s"] for f in json.loads((ROOT / "reports" / "fly-vision" / "flight" /
                    f"s227-{side}-vision.json").read_text(encoding="utf-8"))["frames"]]))),
            "first_5s_qpos_initial_and_final": {"initial": qpos[0].tolist(), "at_5s": qpos[first5-1].tolist()},
            "first_5s_qpos_sha256": __import__("hashlib").sha256(qpos[:first5].tobytes()).hexdigest(),
            "first_5s_commands_sha256": __import__("hashlib").sha256(cmd[:first5].tobytes()).hexdigest(),
            "xy_bounds_m": {"min": xyz[:, :2].min(0).tolist(), "max": xyz[:, :2].max(0).tolist()},
            "xyz_bounds_m": {"min": xyz.min(0).tolist(), "max": xyz.max(0).tolist()},
            "room_wall_center_bounds_m": wall_center_bounds,
            "room_bounds_inner_faces_m": room,
            "first_room_boundary_exceedance_t_s": None if not len(outside_idx) else float(t[outside_idx[0]]),
            "room_boundary_exceedance_frames": int(outside_idx.size),
            "banana_2cm_intervals_by_fruit": intervals,
            "first_fruit_within_2cm": next((k for k in ("left", "right") if intervals[k]), None),
            "minimum_gap_after_first_exit_m": post_exit_min,
            "minimum_distance_to_odor_source_m": float(source_dist.min()),
            "minimum_distance_to_original_fruit_center_m": float(np.linalg.norm(xyz-fruit_center,axis=1).min()),
            "closest_odor_source_time_s": float(t[source_dist.argmin()]),
            "turns": turns,
            "final_xyz_m": xyz[-1].tolist()}

summary = {side: summarize(side) for side in ("left", "right")}
(OUT / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
print(json.dumps(summary, indent=2, allow_nan=False))
