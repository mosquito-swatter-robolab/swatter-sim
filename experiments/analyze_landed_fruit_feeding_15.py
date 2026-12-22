"""Score approach angles and enumerate closed between-contact gaps."""
import csv
import itertools
import json
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/landed-fruit-feeding-15"
DT_MS = 0.2


def score(path):
    with (path / "mouth_diagnostics.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 11432
    ext = [float(row["extension_command"]) > 0 for row in rows]
    hits = [on and any(r[f"distal_{s}_compressive_contact"] == "True" for s in ("left", "right"))
            for on, r in zip(ext, rows)]
    assert hits == [r["distal_union_compressive_during_extension"] == "True" for r in rows]
    first = next((i for i, hit in enumerate(hits) if hit), None)
    onset = ext.index(True)
    min_gap = min(float(r[f"{s}_distal_gap_cm"]) * 10 for r, on in zip(rows, ext) if on for s in ("left", "right"))
    runs = [sum(1 for _ in group) for hit, group in itertools.groupby(hits) if hit]
    gaps = []
    if first is not None:
        last = len(hits) - 1 - hits[::-1].index(True)
        for hit, group in itertools.groupby(enumerate(hits[first:last+1], first), key=lambda item: item[1]):
            if not hit:
                indices = [i for i, _ in group]
                gaps.append(dict(loss_tick=indices[0]+1, recovered_tick=indices[-1]+2, ticks=len(indices),
                                 recovery_ms=round(len(indices)*DT_MS, 4)))
    return dict(raw=path.relative_to(ROOT).as_posix(), first_extension_logged_ms=round((onset+1)*DT_MS, 4),
                first_contact_ms=None if first is None else round((first+1)*DT_MS, 4),
                latency_ms=None if first is None else round((first-onset)*DT_MS, 4),
                min_gap_mm=min_gap, cumulative_s=round(sum(runs)*0.0002,4),
                longest_s=round(max(runs,default=0)*0.0002,4)), gaps


if __name__ == "__main__":
    approach = []
    gap_tables = []
    for case in csv.DictReader((ROOT/"reports/landed-fruit-feeding-14/comparison.csv").open()):
        brain = int(case["brain"])
        raw = ROOT/case["raw_path"]
        if case["pose"] == "104":
            _, gaps = score(raw)
            gap_tables.append(dict(brain=brain, arm=case["arm"], raw=case["raw_path"],
                                   histogram_ticks=dict(sorted(Counter(g["ticks"] for g in gaps).items())), gaps=gaps))
        elif case["arm"] == "labrum_zero":
            treated = OUT/f"brain{brain}/pose101/brain{brain}_env000/head_pitch_plus015"
            settings = [json.loads((p/"settings.json").read_text()) for p in (raw,treated)]
            for key in ("brain_seed","environment_rng_seed","pose_seed","source_state_sha256","integrator_hash","duration_s","fixed_leg_deltas_rad"):
                assert settings[0][key] == settings[1][key], key
            for name,p in (("control",raw),("head_plus015",treated)):
                metrics,_ = score(p)
                approach.append(dict(brain=brain,arm=name,**metrics))
    (OUT/"approach.json").write_text(json.dumps(approach,indent=2))
    (OUT/"recovery.json").write_text(json.dumps(gap_tables,indent=2))
    print(approach)
    for arm in gap_tables:
        print(arm["brain"], arm["arm"],arm["histogram_ticks"])
