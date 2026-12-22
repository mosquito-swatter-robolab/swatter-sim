"""Record distal tip/fruit contacts at the solve which produced the normal force."""
import csv
import json
import mujoco
import numpy as np


class DistalRecorder:
    def __init__(self, out):
        self.out=out
        self.stream=(out/"distal_contacts.csv").open("w",newline="")
        self.writer=csv.writer(self.stream)
        self.writer.writerow(("subtick","t_start_s","mode","food_index","tip_geom","fruit_geom","dist_cm","efc_address","normal_force_native"))
        self.total=0
        self.by_mode={}
        self.tips=None

    def step(self, body, ctrl, ctx, env):
        phy=body.physics
        m,d=phy.model.ptr,phy.data.ptr
        if self.tips is None:
            assert phy.legacy_step and m.opt.integrator==mujoco.mjtIntegrator.mjINT_EULER
            self.tips={m.geom(f"walker/labrum_{s}_lower_collision").id for s in ("left","right")}
            self.fruit={i for i in range(m.ngeom) if m.geom(i).name.startswith("bedroom_banana_")}
            assert len(self.fruit)==9 and abs(m.opt.timestep-env.PHYS_DT)<1e-12
        phy.set_control(np.clip(ctrl,body.ctrlrange[:,0],body.ctrlrange[:,1]))
        mode=ctx["modo"]
        observer=getattr(self,"observe_geometry",None)
        for _ in range(round(env.CTRL_DT/env.PHYS_DT)):
            if observer is not None: observer(body,ctx)
            mujoco.mj_step2(m,d)
            for ci,c in enumerate(d.contact):
                a,b=c.geom1,c.geom2
                if a in self.fruit: a,b=b,a
                if a not in self.tips or b not in self.fruit: continue
                f=np.zeros(6)
                if c.efc_address>=0: mujoco.mj_contactForce(m,d,ci,f)
                self.writer.writerow((self.total,self.total*env.PHYS_DT,mode,ctx["j"],m.geom(a).name,m.geom(b).name,c.dist,c.efc_address,f[0]))
            self.total+=1
            self.by_mode[mode]=self.by_mode.get(mode,0)+1
            mujoco.mj_step1(m,d)
        body.sens_hist.append(phy.data.sensordata.copy())
        if len(body.sens_hist)>env.WALK_EVERY:body.sens_hist.pop(0)

    def close(self):
        self.stream.close()
        (self.out/"distal_coverage.json").write_text(json.dumps(dict(subticks=self.total,by_mode=self.by_mode),indent=2))

