import inspect
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from banana_choice_gap import signed_surface_gap
import banana_guard as g

REPORTS = ROOT / "reports"
OUT = REPORTS / "banana-dn-summary.json"
SCENTS = ("left", "right")
MODES = ("normal", "swap", "equal")
T = np.arange(201) * 0.01
DT = 0.002
ENTRY_M = 0.02
KEYS = ("t", "xyz", "yaw", "cmd", "used", "pn", "rates", "fly_qpos", "counts")


def _seed(doc):
    if "seed" in doc:
        return doc["seed"]
    for value in doc.values():
        if isinstance(value, dict) and "seed" in value:
            return value["seed"]
    return None


def _expected_used(counts, mode):
    counts = np.asarray(counts)
    if mode == "normal":
        return counts[:, :2]
    if mode == "swap":
        return counts[:, [1, 0]]
    if mode == "equal":
        return np.repeat(counts[:, :2].mean(axis=1, keepdims=True), 2, axis=1)
    raise ValueError(f"unknown mode: {mode}")

def _load(scent, mode):
    path = REPORTS / f"banana-dn-{scent}-{mode}.json"
    doc = json.loads(path.read_text())
    frames = doc["frames"]
    if "mode" in doc:
        assert doc["mode"] == mode, path
    if "scent" in doc:
        assert doc["scent"] == scent, path
    assert _seed(doc) == 7, path
    assert doc["ended"] in (False, 0), path
    assert len(frames) == len(T), path
    arrays = {key: np.asarray([f[key] for f in frames], float) for key in KEYS}
    assert np.allclose(arrays["t"], T, atol=1e-9), path
    for key, value in arrays.items():
        assert np.isfinite(value).all(), (path, key)
    np.testing.assert_array_equal(arrays["used"], _expected_used(arrays["counts"], mode))
    return path, arrays


def _banana_pts():
    base = np.round(np.asarray(g._banana_pts(), float), 6)
    offset = np.array([0.0, 0.1, 0.0])
    return base - offset, base + offset

def _fine(t, xyz, yaw):
    n = int(round((t[-1] - t[0]) / DT)) + 1
    ft = np.linspace(t[0], t[-1], n)
    points = np.column_stack([np.interp(ft, t, xyz[:, i]) for i in range(3)])
    return ft, points, np.interp(ft, t, np.unwrap(yaw))


def _gap(points, yaw, banana):
    return np.asarray([signed_surface_gap(p, banana) for p in points])

def _entry(ft, gap):
    hits = np.nonzero(gap <= ENTRY_M)[0]
    return {
        "first_entry_s": None if hits.size == 0 else round(float(ft[hits[0]]), 3),
        "min_gap_cm": round(float(gap.min()) * 100.0, 4),
    }


def _net_yaw_deg(raw, fine):
    delta = float(fine[-1] - fine[0])
    return round(delta if np.abs(raw).max() > 2 * np.pi else float(np.degrees(delta)), 4)


def _sums(values):
    return [round(float(v), 6) for v in np.asarray(values).ravel()]


def main():
    left_pts, right_pts = _banana_pts()
    rows, trajs, starts, yaws = [], {}, [], []
    for scent in SCENTS:
        for mode in MODES:
            path, a = _load(scent, mode)
            ft, xyz, yaw = _fine(a["t"], a["xyz"], a["yaw"])
            trajs[(scent, mode)] = xyz
            starts.append(a["xyz"][0])
            yaws.append(a["yaw"][0])
            rows.append({
                "scent": scent,
                "mode": mode,
                "file": str(path.relative_to(ROOT)),
                "pn_sum": _sums(a["pn"].sum(axis=0)),
                "dn_sum": _sums(a["counts"].sum(axis=0)),
                "cmd_max_abs": round(float(np.abs(a["cmd"]).max()), 6),
                "net_yaw_deg": _net_yaw_deg(a["yaw"], yaw),
                "distance_cm": round(float(np.linalg.norm(np.diff(xyz, axis=0), axis=1).sum()) * 100.0, 4),
                "gap_left": _entry(ft, _gap(xyz, yaw, left_pts)),
                "gap_right": _entry(ft, _gap(xyz, yaw, right_pts)),
                "traj_diff_max_mm": None,
            })
    assert np.allclose(starts, starts[0], atol=1e-9), starts
    assert np.allclose(yaws, yaws[0], atol=1e-9), yaws
    for row in rows:
        base = trajs[(row["scent"], "normal")]
        diff = trajs[(row["scent"], row["mode"])] - base
        row["traj_diff_max_mm"] = round(float(np.linalg.norm(diff, axis=1).max()) * 1000.0, 4)
    text = json.dumps(rows, indent=2)
    OUT.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
