import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from banana_choice_gap import signed_surface_gap
import banana_guard

CONDS = ("force-left", "sham", "force-right", "odor-left", "odor-right")
PULSED = list(range(21, 70, 2))
OFF = {"left": np.array([0.0, -0.10, 0.0]), "right": np.array([0.0, 0.10, 0.0])}
out, ref = {}, None
for c in CONDS:
    raw = json.loads((ROOT / "reports" / f"banana-dn-probe-{c}.json").read_text())
    frames = raw["frames"]
    assert raw["condition"] == c and raw["ended"] is False
    assert len(frames) == (201 if c.startswith("odor") else 101)
    t = np.array([f["t"] for f in frames], float)
    assert np.isfinite(t).all() and np.allclose(np.diff(t), 0.01, atol=1e-6)
    P = np.array([np.asarray(f["xyz"], float) for f in frames])
    yaw=np.array([f['yaw'] for f in frames],float)
    cmd = np.array([f["cmd"] for f in frames], float)
    Q = np.array([np.asarray(f["qpos"], float) for f in frames])
    assert all(np.isfinite(a).all() for a in (P, yaw, cmd, Q))
    if ref is None:
        ref = (P[0].copy(), float(yaw[0]))
    assert np.allclose(P[0], ref[0]) and abs(yaw[0] - ref[1]) < 1e-9
    hits = [i for i, f in enumerate(frames) if bool(f["pulse"])]
    assert hits == (PULSED if c.startswith("force") else [])
    hz = np.array([f["rates"] for f in frames], float)
    assert np.isfinite(hz).all()
    if not c.startswith("odor"):
        assert not hz.any()
    cnt = [f["counts"] for f in frames]
    dna=np.array([f['counts'][:2] for f in frames])
    dnb=np.array([f['counts'][2:] for f in frames])
    orn=np.array([f['orn'] for f in frames])
    pn=np.array([f['pn'] for f in frames])
    assert all(np.isfinite(a).all() for a in (dna, dnb, orn, pn))
    rec = {"condition": c, "seed": raw["seed"], "frames": len(frames), "ended": raw["ended"],
           "dna15": dna.sum(axis=0).tolist(), "dnb01": dnb.sum(axis=0).tolist(),
           "orn": orn.sum(axis=0).tolist(), "pn": pn.sum(axis=0).tolist(),
           "yaw_net_deg": float(np.rad2deg(np.unwrap(yaw)[-1] - yaw[0])),
           "cmd_net_deg": float(np.rad2deg(cmd.sum() * 0.01)),
           "lateral_left_cm": float(-(P[-1, 1] - P[0, 1]) * 100.0)}
    if c.startswith("odor"):
        base = np.round(np.asarray(banana_guard._banana_pts(), float), 6)
        pts = []
        for i in range(len(P) - 1):
            for u in np.linspace(0.0, 1.0, 6)[:-1]:
                pts.append(P[i] + (P[i + 1] - P[i]) * u)
        pts.append(P[-1])
        ts = np.arange(len(pts)) * 0.002
        rec["gaps"] = {}
        for k in OFF:
            g = np.array([float(signed_surface_gap(p, base + OFF[k])) for p in pts])
            idx = np.flatnonzero(g <= 0.02)
            rec["gaps"][k] = {"min_gap_m": float(g.min()),
                              "first_entry_s": float(ts[idx[0]]) if idx.size else None}
    out[c] = rec
(ROOT / "reports" / "banana-dn-probe-score.json").write_text(json.dumps(out, indent=2))
for c, r in out.items():
    print(c, r["frames"], "yaw", round(r["yaw_net_deg"], 3), "cmd", round(r["cmd_net_deg"], 3),
          "lat_cm", round(r["lateral_left_cm"], 3), "dna", r["dna15"], "dnb", r["dnb01"], r.get("gaps", ""))
