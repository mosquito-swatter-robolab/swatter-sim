from __future__ import annotations
import json,os,sys,hashlib
from pathlib import Path
PROJECT=Path(__file__).resolve().parents[1]
SRC=PROJECT/'reports'/'upstream-odor-navigation'/'src'
OUT=PROJECT/'reports'/'bedroom-fruit-joints-04'
R=(30.*62.*25.)**(1./3.); XY=(90.,85.); CENTER=(90.,85.,R)

def main():
 sys.path.insert(0,str(SRC));sys.path.insert(0,str(PROJECT/'tools'))
 os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL','3')
 import numpy as np, mujoco
 import mundo_abierto_env as env, bedroom_public_scene as bedroom
 # Exactly the same bedroom filtering and giant fruit task composition as the 03/04 runs.
 original_bed=bedroom._add_bedroom
 def fruit_bed(arena):
  original_bed(arena); world=arena.mjcf_model.worldbody
  for n in ('bedroom_human_surrogate','bedroom_protected_zone'):
   g=world.find('geom',n)
   if g is not None:g.remove()
  for g in list(world.find_all('geom')):
   if g.name and g.name.startswith('bedroom_banana_'):g.remove()
 bedroom._add_bedroom=fruit_bed;bedroom.install_scene(env)
 original_task=env.MundoAbierto.__init__
 def apple_task(self,*a,**kw):
  original_task(self,food_positions=(),time_limit=100.)
  self._arena.mjcf_model.worldbody.add('geom',name='giant_apple',type='sphere',size=(R,),pos=CENTER,rgba=(0.79,0.12,0.16,1),friction=(0.8,0.005,0.0001),contype=1,conaffinity=1)
 env.MundoAbierto.__init__=apple_task
 body=env.Cuerpo(food_positions=())
 OUT.mkdir(parents=True,exist_ok=True)
 model=body.physics.model; data=body.physics.data
 binary=OUT/'bedroom_giant_apple_livecompile.mjb'
 mujoco.mj_saveModel(model.ptr,str(binary))
 sig={'source':'fresh compiled dm_control Cuerpo/MundoAbierto with bedroom_public_scene and giant_apple before integration; no XML recompile in saver',
      'nq':int(model.nq),'nv':int(model.nv),'nu':int(model.nu),'ngeom':int(model.ngeom),'nbody':int(model.nbody),'njnt':int(model.njnt),
      'timestep_s':float(model.opt.timestep),'integrator':int(model.opt.integrator),'legacy_step':bool(body.physics.legacy_step),
      'fruit_geom_id':int(model.name2id('giant_apple','geom')),'fruit_center_model_units':CENTER,'fruit_radius_model_units':R,
      'mjb_file':binary.name,'mjb_sha256':hashlib.sha256(binary.read_bytes()).hexdigest()}
 (OUT/'live_model_compile.json').write_text(json.dumps(sig,indent=2),encoding='utf-8')
 print(json.dumps(sig,indent=2))
if __name__=='__main__':main()
