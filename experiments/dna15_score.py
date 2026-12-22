import itertools
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
import banana_guard
from banana_choice_gap import signed_surface_gap

REPORTS = ROOT / "reports"
STEMS = [f"dna15-{m}-{s}" for m in ("baseline", "block") for s in ("left", "right")]
OFF = {"left": np.array([0.0, -0.1, 0.0]), "right": np.array([0.0, 0.1, 0.0])}
BANANA = np.round(np.asarray(banana_guard._banana_pts(), float), 6)
NEU = ("dna15_left", "dna15_right")
BIN, DECAY = 100, np.exp(-0.1 / 5.0)


def run(stem):
    mode, side = stem.split("-")[1:]
    z = np.load(REPORTS / f"{stem}.npz")
    raw = json.loads((REPORTS / f"{stem}.json").read_text(encoding="utf-8"))
    f = raw["frames"]
    a = {k: np.asarray([x[k] for x in f], float) for k in ("xyz", "yaw", "cmd", "pn", "rates")}
    a["counts"] = np.asarray([x["counts"] for x in f])
    v, g, e, i = z["v_mv"], z["g_mv"], z["e_mv"], z["i_mv"]
    assert z["t_s"].size == 20000 and len(f) == 201 and raw["ended"] is False
    assert z["t_s"].shape == (20000,) and np.allclose(np.diff(z["t_s"]), 1e-4, atol=1e-9)
    assert all(z[k].shape == (20000, 2) and np.isfinite(z[k]).all() for k in ("v_mv", "g_mv", "e_mv", "i_mv"))
    assert (e >= 0).all() and (i <= 0).all()
    assert a["counts"].shape == (201, 4) and not any(bool(x["pulse"]) for x in f)
    assert np.isfinite(np.c_[a["xyz"], a["yaw"], a["cmd"], a["pn"], a["rates"]]).all()
    assert np.allclose(np.diff([x["t"] for x in f]), 0.01, atol=1e-9)
    assert mode != "block" or not (i < 0).any()
    pred = np.empty_like(g)
    pred[0], pred[1:] = g[0], g[:-1] * DECAY + e[1:] + i[1:]
    bad = a["counts"][1:, :2] > 0
    bad = bad | np.vstack([np.zeros((1, 2), bool), bad[:-1]])
    mask = np.repeat(~bad, BIN, axis=0)
    err = [float(np.abs(pred[:, k] - g[:, k])[mask[:, k]].max()) if mask[:, k].any() else None for k in range(2)]
    if not a["counts"][:, :2].any():
        assert max(x for x in err if x is not None) < 1e-6
    archive = None
    if mode == "baseline":
        o = json.loads((REPORTS / f"banana-dn-probe-odor-{side}.json").read_text(encoding="utf-8"))["frames"]
        keys = ("xyz", "yaw", "cmd")
        archive = {k: float(np.abs(np.asarray([x[k] for x in o], float) - a[k]).max()) for k in keys}
        assert len(o) == 201 and max(archive.values()) < 1e-8
        assert a["counts"].tolist() == [x["counts"] for x in o]
        assert a["pn"].astype(int).tolist() == [x["pn"] for x in o]
    P = a["xyz"]
    pts = [p + (q - p) * u for p, q in itertools.pairwise(P) for u in np.linspace(0, 1, 6)[:-1]] + [P[-1]]
    gaps = {}
    for k, off in OFF.items():
        gv = np.array([signed_surface_gap(p, BANANA + off) for p in pts])
        hit = np.flatnonzero(gv <= 0.02)
        gaps[k] = {"min_gap_m": float(gv.min()), "first_entry_s": float(hit[0]) * 0.002 if hit.size else None}
    st = np.arange(0, 20000, BIN)
    r = [np.minimum.reduceat(v, st, 0), np.maximum.reduceat(v, st, 0), np.add.reduceat(v, st, 0) / BIN,
         np.add.reduceat(e, st, 0), np.add.reduceat(i, st, 0)]
    rows = np.c_[np.arange(st.size) / 100, (np.arange(st.size) + 1) / 100,
                 np.stack([x[:, k] for k in range(2) for x in r], 1)]
    head = "t_start_s,t_end_s," + ",".join(f"{NEU[k]}_{c}" for k in range(2)
           for c in ("v_min_mv", "v_max_mv", "v_mean_mv", "e_arrivals_mv_sum", "i_arrivals_mv_sum"))
    csv = REPORTS / f"{stem}-voltage-10ms.csv"
    np.savetxt(csv, rows, delimiter=",", header=head, comments="", fmt="%.9g")
    out = {"mode": mode, "side": side, "seed": raw.get("seed"), "ended": raw["ended"],
           "frames": len(f), "samples": 20000, "archive": archive, "gaps": gaps, "csv": csv.name,
           "yaw_net_deg": float(np.rad2deg(np.unwrap(a["yaw"])[-1] - a["yaw"][0])),
           "dna15_spikes": a["counts"][:, :2].sum(0).tolist(), "dna15_total": int(a["counts"][:, :2].sum()),
           "dnb01_spikes": a["counts"][:, 2:].sum(0).tolist(), "drive_recurrence_max_abs_err_mv": err,
           "drive_samples_checked": mask.sum(0).tolist()}
    cols = zip(NEU, v.max(0), v.mean(0), v.min(0), -45 - v.max(0), e.sum(0), i.sum(0), strict=True)
    out["neurons"] = {n: {"peak_mv": float(p), "mean_mv": float(m), "trough_mv": float(t),
                          "threshold_margin_mv": float(mg), "excitatory_arrivals_total_mv": float(ex),
                          "inhibitory_arrivals_total_mv": float(ih)} for n, p, m, t, mg, ex, ih in cols}
    return out


out = {}
for s in STEMS:
    if (REPORTS / f"{s}.npz").is_file() and (REPORTS / f"{s}.json").is_file():
        out[s.split("-", 1)[1]] = run(s)
(REPORTS / "dna15-voltage-summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
for key, r in out.items():
    print(key, r["frames"], r["dna15_spikes"], round(r["yaw_net_deg"], 3), r["drive_recurrence_max_abs_err_mv"])
print(f"records {len(out)}/4")
