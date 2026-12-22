"""Read distal forces after mj_step2 and before mj_step1 rebuilds contacts."""
import argparse
import csv
import itertools
import json
import shutil
import sys

import numpy as np
import mujoco
import landed_fruit_feeding_13 as engine
import tensorflow.python.framework.type_spec as legacy
sys.modules.setdefault("tensorflow.python.framework.type_spec_registry",legacy)
sys.path.insert(0,str(engine.SRC))
import mundo_abierto_env as env

parser=argparse.ArgumentParser()
parser.add_argument("seed",type=int)
parser.add_argument("arm",choices=("labrum_zero","head_pitch_minus005"))
parser.add_argument("--replicate", action="store_true")
args=parser.parse_args()
branch="solve-repeat" if args.replicate else "solve"
engine.OUT=engine.ROOT/f"reports/landed-fruit-feeding-17/{branch}/{args.seed}/{args.arm}"
engine.OUT.mkdir(parents=True,exist_ok=False)
pose=engine.OUT/"pose101"
pose.mkdir()
for name in ("settled_state.npz","settled_state.json"):
    shutil.copyfile(engine.ROOT/"reports/landed-fruit-feeding-08/seed101"/name,pose/name)

subticks=[]
tick=0
with (engine.OUT/"distal_forces.csv").open("w",newline="") as stream:
    log=csv.writer(stream)
    log.writerow(("subtick","start_ms","extension","geom","dist_cm","efc_address","force_native"))
    def step(self,ctrl):
        global tick
        tick+=1
        ext=sys._getframe(1).f_locals["ext"]
        model=self.physics.model.ptr
        data=self.physics.data.ptr
        assert self.physics.legacy_step and model.opt.integrator==mujoco.mjtIntegrator.mjINT_EULER
        self.physics.set_control(np.clip(ctrl,self.ctrlrange[:,0],self.ctrlrange[:,1]))
        fruit=model.geom("giant_apple").id
        tips={model.geom(name).id:name for name in engine.DISTAL}
        for i in range(4):
            idx=(tick-1)*4+i
            mujoco.mj_step2(model,data)
            hit=False
            for ci in range(data.ncon):
                c=data.contact[ci]
                if fruit not in (c.geom1,c.geom2): continue
                other=c.geom2 if c.geom1==fruit else c.geom1
                if other not in tips: continue
                force=np.zeros(6)
                if c.efc_address>=0: mujoco.mj_contactForce(model,data,ci,force)
                log.writerow((idx,idx*.05,ext,tips[other],c.dist,c.efc_address,force[0]))
                hit|=ext>0 and c.dist<=0 and c.efc_address>=0 and force[0]>1e-9
            if hit: subticks.append(idx)
            mujoco.mj_step1(model,data)
        self.sens_hist.append(self.physics.data.sensordata.copy())
        if len(self.sens_hist)>env.WALK_EVERY:self.sens_hist.pop(0)
    env.Cuerpo.paso=step
    sys.argv[1:]=["--pose-seed","101","--brain-seed",str(args.seed),"--environment-seed","0","--condition",args.arm]
    engine.main(extra_conditions=("head_pitch_minus005",),head_delta=-.05)
runs=[sum(1 for _ in group) for _,group in itertools.groupby(enumerate(subticks),lambda v:v[1]-v[0])]
result=dict(seed=args.seed,arm=args.arm,control_ticks=tick,active_subticks=len(subticks),
            first_solve_start_ms=None if not subticks else round(subticks[0]*.05,4),
            cumulative_ms=round(len(subticks)*.05,4),longest_ms=round(max(runs,default=0)*.05,4))
assert tick==11432
(engine.OUT/"solve_summary.json").write_text(json.dumps(result,indent=2))
print(result)
