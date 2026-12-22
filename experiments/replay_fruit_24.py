"""Replay the public neural update on the recorded physical trial's sensory history."""
import argparse
import csv
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
parser=argparse.ArgumentParser()
parser.add_argument("seed",type=int,choices=(4,5))
parser.add_argument("arm",choices=("natural","flight_orn_off","first_taste_off"))
args=parser.parse_args()
folder=ROOT/f"reports/fruit-steering-24/PG_{args.seed}_original_existing_L12"
out=folder/args.arm
out.mkdir(exist_ok=False)
os.chdir(folder)
sys.path[:0]=[str(ROOT/"reports/upstream-odor-navigation/src"),str(ROOT/"tools")]
sys.path.append(str(ROOT/".venv/Lib/site-packages"))
import tensorflow.python.framework.type_spec as legacy
sys.modules.setdefault("tensorflow.python.framework.type_spec_registry",legacy)
from vida_de_mosca import Cerebro


def samples():
    # Also accepts a live recorder. Consume only complete newline-delimited records.
    with (folder/"neural.jsonl").open(encoding="utf8") as stream:
        last=time.monotonic()
        while True:
            offset=stream.tell()
            line=stream.readline()
            if line.endswith("\n"):
                last=time.monotonic()
                yield json.loads(line)
                continue
            if (folder/"distal_coverage.json").exists():
                stream.seek(offset)
                if stream.readline(): continue
                return
            stream.seek(offset)
            if time.monotonic()-last>300:raise TimeoutError("Physical recorder stalled")
            time.sleep(.25)


brain=Cerebro()
brain.sim.rng=np.random.default_rng(args.seed)
brain.calibrar_sesgo()
# Preserve the model's 'hz > 0' draw branch but force its Bernoulli probability to exactly zero.
silent=float(np.nextafter(0.,1.))
assert silent>0 and silent/1000.==0.
changed=0
with (out/"rates.csv").open("w",newline="") as f:
    writer=csv.writer(f)
    writer.writerow(("t","proboscis_hz","population_spikes","odor_suppressed","taste_suppressed"))
    for r in samples():
        stim=dict(r["inputs"])
        active=r["mode"]=="VUELA" and r["food"]==1 and "orn_L" in stim
        masked=active and args.arm=="flight_orn_off"
        if masked:
            assert stim["orn_L"]>0 and stim["orn_R"]>0
            stim["orn_L"]=stim["orn_R"]=silent
            changed+=1
        taste_masked=args.arm=="first_taste_off" and r["food"]==0 and stim.get("gusto",0)>0
        if taste_masked:
            stim["gusto"]=silent
            changed+=1
        brain.paso_ms(stim,r["touch"])
        rate=brain.tasa("probóscide")
        if args.arm=="natural" or changed==0:assert rate==r["rate"]
        writer.writerow((r["t"],rate,int(brain.spikes[brain.salidas["probóscide"]].sum()),int(masked),int(taste_masked)))
(out/"end.json").write_text(json.dumps(dict(ms=brain.t_ms,changed=changed,
                      population_size=len(brain.salidas["probóscide"]),rng=brain.sim.rng.bit_generator.state)))

