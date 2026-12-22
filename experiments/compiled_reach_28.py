"""Read the compiled Flybody linkage and free-root attachment used by the recorded runs."""
import json
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"reports/upstream-odor-navigation/src"),str(ROOT/"tools")]
sys.path.append(str(ROOT/".venv/Lib/site-packages"))
import tensorflow.python.framework.type_spec as legacy
sys.modules.setdefault("tensorflow.python.framework.type_spec_registry",legacy)
import mundo_abierto_env as env
from bedroom_public_scene import install_scene
install_scene(env)
body=env.Cuerpo(food_positions=[(5,1.5),(24,-5)])
m=body.physics.model.ptr
d=body.physics.data.ptr
chains={}
for side in ("left","right"):
    gid=m.geom(f"walker/labrum_{side}_lower_collision").id
    bid=int(m.geom_bodyid[gid])
    chain=[]
    while bid:
        joints=[]
        for j in range(m.body_jntadr[bid],m.body_jntadr[bid]+m.body_jntnum[bid]):
            joints.append(dict(name=m.joint(j).name,kind=int(m.jnt_type[j]),pos=m.jnt_pos[j].tolist(),axis=m.jnt_axis[j].tolist(),ref=float(m.qpos0[m.jnt_qposadr[j]]),limits=m.jnt_range[j].tolist(),limited=bool(m.jnt_limited[j])))
        chain.append(dict(name=m.body(bid).name,offset=m.body_pos[bid].tolist(),quat=m.body_quat[bid].tolist(),joints=joints))
        bid=int(m.body_parentid[bid])
    root=m.joint(chain[-1]["joints"][0]["name"]).id
    root_xyz=d.qpos[m.jnt_qposadr[root]:m.jnt_qposadr[root]+3]
    np.testing.assert_allclose(body.pose()[0], root_xyz, atol=1e-12)
    chains[side]=dict(center=m.geom_pos[gid].tolist(),radii=m.geom_size[gid].tolist(),chain=chain)
out=ROOT/"reports/fruit-steering-28"/"compiled_chain.json"
out.write_text(json.dumps(chains,indent=2))
print([(q["name"],q["offset"]) for q in chains["left"]["chain"]])

# Check local FK against MuJoCo at independent configurations and head orientations.
import mujoco
import pandas as pd
from refine_reach_28 import forward
rng=np.random.default_rng(28)
checks=[]
test=mujoco.MjData(m)
head=m.body("walker/head").id
for _ in range(128):
    test.qpos[:]=d.qpos
    angles={}
    for entry in chains.values():
        for link in entry["chain"][:4]:
            for joint in link["joints"]:
                name=joint["name"]
                if name in angles:continue
                angles[name]=rng.uniform(*joint["limits"])
                test.qpos[m.jnt_qposadr[m.joint(name).id]]=angles[name]
    mujoco.mj_kinematics(m,test)
    errors=[]
    for side,entry in chains.items():
        gid=m.geom(f"walker/labrum_{side}_lower_collision").id
        relative=test.xmat[head].reshape(3,3).T@(test.geom_xpos[gid]-test.xpos[head])
        errors.append(np.linalg.norm(forward(entry,pd.DataFrame([angles]))[0]-relative))
    checks.append(max(errors))
assert max(checks)<1e-10
(out.parent/"fk_validation.json").write_text(json.dumps(dict(seed=28,poses=128,tip_centers=256,max_center_error_mm=max(checks)*10),indent=2))
