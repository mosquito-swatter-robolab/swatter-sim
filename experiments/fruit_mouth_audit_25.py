"""Pre-solve coordinates and surface distances, aligned to the force audit's subtick."""
import itertools
import json
import mujoco
import numpy as np
from fruit_distal_record_24 import DistalRecorder


class MouthAudit(DistalRecorder):
    def __init__(self,out):
        super().__init__(out)
        self.blocks=[]
        self.used=0
        self.best=None
        self.model=None

    def configure(self,b):
        m=b.physics.model.ptr
        d=b.physics.data.ptr
        self.model=m
        self.tids=sorted(self.tips)
        self.fids=sorted(self.fruit)
        self.jids=m.actuator_trnid[b.mouth_a,0].copy()
        self.adr=m.jnt_qposadr[self.jids]
        self.pairs=[(t,f) for t in self.tids for f in self.fids]
        self.segment=np.zeros(6)
        catalog={}
        for i in range(m.ngeom):
            name=m.geom(i).name
            if i not in self.tids+self.fids and "food" not in name:continue
            catalog[name]=dict(id=i,type=int(m.geom_type[i]),size_cm=m.geom_size[i].tolist(),
                pos_cm=d.geom_xpos[i].tolist(),world_matrix=d.geom_xmat[i].reshape(3,3).tolist(),
                contype=int(m.geom_contype[i]),conaffinity=int(m.geom_conaffinity[i]),body=m.body(m.geom_bodyid[i]).name)
        joints=[dict(name=m.joint(j).name,limited=bool(m.jnt_limited[j]),range_rad=m.jnt_range[j].tolist(),
                     actuator=m.actuator(a).name,ctrlrange=m.actuator_ctrlrange[a].tolist())
                for j,a in zip(self.jids,b.mouth_a)]
        self.meta=dict(geoms=catalog,joints=joints,tip_ids=self.tids,capsule_ids=self.fids,dt_s=m.opt.timestep,
                       columns=["left_x","left_y","left_z","right_x","right_y","right_z","gap_cm","tip_id","fruit_id",
                                "engine_endpoint0_x","engine_endpoint0_y","engine_endpoint0_z","engine_endpoint1_x","engine_endpoint1_y","engine_endpoint1_z"]+
                               [j["name"] for j in joints])
        (self.out/"geometry.json").write_text(json.dumps(self.meta,indent=2))

    def nearest(self,d):
        best=float("inf")
        for t,f in self.pairs:
            distance=mujoco.mj_geomDistance(self.model,d,t,f,100.,self.segment)
            if distance<best:
                best=distance
                chosen=(t,f,self.segment.copy())
        return best,chosen

    def observe_geometry(self,b,ctx):
        if self.model is None:self.configure(b)
        d=b.physics.data.ptr
        if self.total%8192==0:self.blocks.append(np.empty((8192,20),dtype=np.float64))
        row=self.blocks[-1][self.total%8192]
        row[:6]=d.geom_xpos[self.tids].ravel()
        gap,(t,f,p)=self.nearest(d)
        row[6:9]=(gap,t,f)
        row[9:15]=p
        row[15:]=d.qpos[self.adr]
        if ctx["j"]==1 and ctx["modo"] in ("BUSCA","COME","ATERRIZA") and (self.best is None or gap<self.best[0]):
            self.best=(gap,self.total,d.qpos.copy())
        self.used+=1

    def close(self):
        super().close()
        if not self.used:return
        values=np.concatenate(self.blocks)[:self.used]
        np.savez_compressed(self.out/"subtick_geometry.npz",values=values)
        if self.best is None:return
        gap,tick,q=self.best
        m=self.model
        d=mujoco.MjData(m)
        ranges=m.jnt_range[self.jids]
        tested=[]
        for angles in itertools.product(*(np.linspace(lo,hi,3) for lo,hi in ranges)):
            d.qpos[:]=q
            d.qpos[self.adr]=angles
            mujoco.mj_kinematics(m,d)
            g,_=self.nearest(d)
            tested.append((g,angles))
        d.qpos[:]=q
        mujoco.mj_kinematics(m,d)
        restored,_=self.nearest(d)
        assert abs(restored-gap)<1e-8
        best,angles=min(tested)
        (self.out/"pose_range.json").write_text(json.dumps(dict(subtick=tick,observed_gap_cm=gap,
            fixed_body_tested_poses=len(tested),min_grid_gap_cm=best,best_angles_rad=list(angles),
            max_grid_gap_cm=max(g for g,_ in tested),observed_angles_rad=q[self.adr].tolist()),indent=2))

