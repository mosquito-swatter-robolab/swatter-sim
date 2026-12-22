"""Check synchronized solve traces against the uninstrumented dynamics."""
import csv
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
out=ROOT/"reports/landed-fruit-feeding-17"
result=[]
for seed in (101,104,103):
    for arm in ("labrum_zero","head_pitch_minus005"):
        source=(ROOT/f"reports/landed-fruit-feeding-14/p101_b{seed}_labrum_zero" if arm=="labrum_zero"
                else out/f"repeat/{seed}")
        audit=out/f"solve/{seed}/{arm}"
        trial=Path(f"pose101/brain{seed}_env000/{arm}")
        def digest(path):
            with path.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
        for name in (("trajectory","mouth_diagnostics","joint_commands","qpos_100hz") if seed!=103 else ()):
            assert digest(source/trial/(name+".csv"))==digest(audit/trial/(name+".csv")), (seed,arm,name)
        summary=json.loads((audit/"solve_summary.json").read_text())
        with (audit/"distal_forces.csv").open() as f:
            records=[r for r in csv.DictReader(f) if float(r["extension"])>0 and float(r["dist_cm"])<=0 and int(r["efc_address"])>=0]
        positive=[r for r in records if float(r["force_native"])>1e-9]
        ticks=set(int(r["subtick"]) for r in positive)
        assert len(ticks)==summary["active_subticks"]
        with (audit/trial/"mouth_diagnostics.csv").open() as stream:
            onset=next((i*0.2 for i,row in enumerate(csv.DictReader(stream)) if float(row["extension_command"])>0),None)
        settings=json.loads((audit/trial/"settings.json").read_text())
        assert settings["brain_seed"]==seed and settings["environment_rng_seed"]==0 and settings["pose_seed"]==101
        assert settings["source_state_sha256"]==digest(ROOT/"reports/landed-fruit-feeding-08/seed101/settled_state.npz")
        ordered=sorted(ticks)
        from itertools import groupby
        longest=max((sum(1 for _ in group) for _,group in groupby(enumerate(ordered),lambda item:item[1]-item[0])),default=0)
        assert abs(longest*.05-summary["longest_ms"])<1e-8
        assert (None if not ticks else round(min(ticks)*.05,4))==summary["first_solve_start_ms"]
        summary.update(onset_ms=round(onset,4),latency_ms=None if not ticks else round(min(ticks)*.05-onset,4),positive_native_range=[min(float(r["force_native"]) for r in positive),max(float(r["force_native"]) for r in positive)] if positive else [],
                       negative_rows=sum(float(r["force_native"])<0 for r in records),same_control_tick_traces=True if seed!=103 else None)
        result.append(summary)
(out/"synchronized_audit.json").write_text(json.dumps(result,indent=2))
print(json.dumps(result))
