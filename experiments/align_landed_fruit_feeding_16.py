"""Align experiment 15 paired signals to the first positive command's application."""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/landed-fruit-feeding-16"
OUT.mkdir(exist_ok=True)
arms = json.loads((ROOT/"reports/landed-fruit-feeding-15/approach.json").read_text())
result = {}
for seed in (101,104):
    pair = [ROOT / a["raw"] for a in arms if a["brain"] == seed]
    onset = next(a["first_extension_logged_ms"]-0.2 for a in arms if a["brain"] == seed)
    events = {}
    def event(name,t,values):
        if name not in events and values[0] != values[1]:
            events[name] = dict(elapsed_ms=round(t,4),aligned_ms=round(t-onset,4),values=values)
    for file in ("joint_commands","mouth_diagnostics","brain_input"):
        with (pair[0]/(file+".csv")).open() as a,(pair[1]/(file+".csv")).open() as b:
            for x,y in zip(csv.DictReader(a),csv.DictReader(b),strict=True):
                assert x["elapsed_s"]==y["elapsed_s"]
                t=float(x["elapsed_s"])*1000
                both=(x,y)
                if file=="joint_commands":
                    commands=[json.loads(z["actuator_commands_json"]) for z in both]
                    for joint in commands[0]:
                        event("command_"+joint,t-0.2,[c[joint]["command"] for c in commands])
                    event("measured_head_rad",t,[json.loads(z["actual_joint_state_json"])["head_pitch"]["qpos_rad"] for z in both])
                elif file=="mouth_diagnostics":
                    for side in ("left","right"):
                        event(side+"_gap_mm",t,[10*float(z[side+"_distal_gap_cm"]) for z in both])
                    event("extension_command",t-0.2,[float(z["extension_command"]) for z in both])
                else:
                    for col in ("gusto_hz","tactile_values_json","proboscis_motor_rate_hz","hunger"):
                        event(col,t,[json.loads(z[col]) if z[col] else None for z in both])
    result[seed]=dict(application_onset_ms=onset,first_differences=events)
(OUT/"aligned_events.json").write_text(json.dumps(result,indent=2))
for seed,v in result.items():
    print(seed,{k:(e["aligned_ms"],e["values"] if k in ("command_head_pitch","measured_head_rad","left_gap_mm","extension_command") else "") for k,e in v["first_differences"].items()})
