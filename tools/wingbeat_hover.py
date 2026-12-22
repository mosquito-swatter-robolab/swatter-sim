"""Run the S2 Fourier wingbeat gate on the standalone SI mosquito model.

The aerodynamic law is a deliberately simple wing-only quasi-steady pressure
surrogate. It is not a validated biological flight model.
"""
from __future__ import annotations
import csv, json, math
import argparse
from pathlib import Path
import mujoco
import numpy as np
from scipy.io import loadmat

ROOT=Path(__file__).resolve().parents[1]
REPORT=ROOT/'reports/mosquito-wingbeat-01'
MODEL_PATH=ROOT/'src/swatter/assets/anopheles_coluzzii/model.xml'
DT=1e-5
DURATION=2.0
RHO=1.225
MU=1.81e-5
FREQ=576.60155275

def fourier(c, phase):
    n=(len(c)-1)//2
    out=np.full_like(phase,c[0],dtype=float)
    for k in range(1,n+1): out += c[k]*np.cos(k*phase)+c[n+k]*np.sin(k*phase)
    return out

def main():
    global DT
    parser=argparse.ArgumentParser()
    parser.add_argument('--dt',type=float,default=DT)
    parser.add_argument('--out',type=Path,default=REPORT)
    args=parser.parse_args(); DT=args.dt
    out_root=args.out
    mat_path=REPORT/'source/coefficients/databaseS2_FourierSeries.mat'
    mat=loadmat(mat_path)
    co={key:np.asarray(mat[f'{key}_steadyUnfed_fourier_coeffs'],float).reshape(-1) for key in ('stroke','deviation','rotation')}
    spec=mujoco.MjSpec.from_file(str(MODEL_PATH))
    wb=spec.worldbody
    original_ground=spec.geom('ground')
    original_ground.contype=0; original_ground.conaffinity=0
    # Exact static arm-off bedroom set from replay_standalone_mosquito.py.
    wb.add_geom(name='room_floor',type=mujoco.mjtGeom.mjGEOM_PLANE,size=(2,2,.1),pos=(0,0,0),rgba=(.83,.85,.87,1),contype=1,conaffinity=2)
    wb.add_geom(name='bed',type=mujoco.mjtGeom.mjGEOM_BOX,size=(.675,.95,.15),pos=(-1.10,-.25,.30),rgba=(.50,.55,.62,1),contype=1,conaffinity=2)
    wb.add_geom(name='pillow',type=mujoco.mjtGeom.mjGEOM_BOX,size=(.42,.24,.12),pos=(-1.10,-.86,.62),rgba=(.82,.83,.84,1),contype=1,conaffinity=2)
    wb.add_geom(name='human_surrogate',type=mujoco.mjtGeom.mjGEOM_ELLIPSOID,size=(.30,.62,.25),pos=(-1.10,-.15,.80),rgba=(.68,.59,.52,1),contype=1,conaffinity=2)
    wb.add_geom(name='uv_trap',type=mujoco.mjtGeom.mjGEOM_CYLINDER,size=(.12,.28,0),pos=(-1.10,1.30,1),rgba=(.55,.20,.75,1),contype=0,conaffinity=0)
    wb.add_geom(name='room_backdrop',type=mujoco.mjtGeom.mjGEOM_BOX,size=(2,.01,1),pos=(-1.10,2,1),rgba=(.92,.93,.94,1),contype=0,conaffinity=0)
    model=spec.compile()
    mujoco.mj_setTotalmass(model,1.23e-6)
    model.body_mass[:] *= 1e6
    model.body_inertia[:] *= 1e6
    model.opt.timestep=DT; model.opt.gravity[:]=[0,0,-9.81]; model.opt.density=0; model.opt.viscosity=0
    model.opt.integrator=mujoco.mjtIntegrator.mjINT_EULER
    for j in range(model.njnt):
        if model.jnt_type[j]==mujoco.mjtJoint.mjJNT_HINGE:
            model.jnt_limited[j]=0; model.jnt_range[j]=[-1e6,1e6]
            d=model.jnt_dofadr[j]; model.dof_armature[d]=0.0; model.dof_damping[d]=0.0
    data=mujoco.MjData(model)
    mujoco.mj_setConst(model,data)
    root_joint=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_JOINT,'root_free')
    root_q=model.jnt_qposadr[root_joint]; root_d=model.jnt_dofadr[root_joint]
    joints={f'{s}_{k}':mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_JOINT,f'wing_{s}_{k}_j') for s in 'LR' for k in ('stroke','deviation','feather')}
    qadr={k:model.jnt_qposadr[j] for k,j in joints.items()}; dadr={k:model.jnt_dofadr[j] for k,j in joints.items()}
    # Axes are explicitly the requested local stroke Z, deviation X, span Y.
    # Reflection changes signs in the prescribed right stroke/deviation only.
    for side,axes in (('L',([0,0,1],[1,0,0],[0,1,0])),('R',([0,0,1],[1,0,0],[0,1,0]))):
        for kind,axis in zip(('stroke','deviation','feather'),axes): model.jnt_axis[joints[f'{side}_{kind}']]=axis
    root_pitch=[math.cos(math.radians(47.5)/2),0,-math.sin(math.radians(47.5)/2),0]
    # Rotate the wing frames +47.5deg about local Y to cancel the body pitch
    # and keep the stroke plane horizontal in world coordinates.
    for side in 'LR':
        bid=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,f'wing_{side}')
        model.body_quat[bid]=[math.cos(math.radians(47.5)/2),0,math.sin(math.radians(47.5)/2),0]
    nstep=round(DURATION/DT); time=np.arange(nstep+1)*DT; phase=2*np.pi*FREQ*time
    angle={k:fourier(v,phase) for k,v in co.items()}
    # Analytic derivatives of Eq. 7, in radians per second / second squared.
    vel={}; acc={}
    for key,c in co.items():
        n=(len(c)-1)//2; v=np.zeros_like(phase); a=np.zeros_like(phase)
        for h in range(1,n+1):
            w=2*np.pi*FREQ*h
            v += w*(-c[h]*np.sin(h*phase)+c[n+h]*np.cos(h*phase))
            a += -w*w*(c[h]*np.cos(h*phase)+c[n+h]*np.sin(h*phase))
        vel[key]=np.deg2rad(v); acc[key]=np.deg2rad(a)
    desired={}
    for side,sgn in (('L',1),('R',-1)):
        desired[f'{side}_stroke']=sgn*np.deg2rad(angle['stroke'])
        desired[f'{side}_deviation']=sgn*np.deg2rad(angle['deviation'])
        # Rotation is measured from vertical; subtract 90 deg to neutral.
        desired[f'{side}_feather']=np.deg2rad(90-angle['rotation'])
    prescribed_v={}
    for side,sgn in (('L',1),('R',-1)):
        prescribed_v[f'{side}_stroke']=sgn*vel['stroke']; prescribed_v[f'{side}_deviation']=sgn*vel['deviation']; prescribed_v[f'{side}_feather']=-vel['rotation']
    # Mesh triangles and local quadrature data. Both wing geom transforms are
    # honored (including the mirrored right mesh) using geom_xmat/xpos.
    gids=[mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_GEOM,f'wing_{s}_outline') for s in 'LR']
    mesh=model.geom_dataid[gids[0]]
    verts=model.mesh_vert[model.mesh_vertadr[mesh]:model.mesh_vertadr[mesh]+model.mesh_vertnum[mesh]]
    faces=model.mesh_face[model.mesh_faceadr[mesh]:model.mesh_faceadr[mesh]+model.mesh_facenum[mesh]].astype(int)
    tri=verts[faces]; ctr=tri.mean(axis=1); areas=np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1)/2
    normals=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]); normals/=np.maximum(np.linalg.norm(normals,axis=1)[:,None],1e-30)
    all_dofs=np.array([dadr[k] for k in desired]); base=np.arange(root_d,root_d+6)
    for active in (True,False):
        data=mujoco.MjData(model); data.qpos[root_q:root_q+3]=[0,0,.01]; data.qpos[root_q+3:root_q+7]=root_pitch
        for key in desired: data.qpos[qadr[key]]=desired[key][0]
        if active:
            for key in desired: data.qvel[dadr[key]]=prescribed_v[key][0]
        mujoco.mj_forward(model,data)
        name='active' if active else 'off'; out=out_root/name; out.mkdir(parents=True,exist_ok=True)
        fields=['time_s','x_m','y_m','z_m','q_w','q_x','q_y','q_z','contact','dt_s']
        for s in 'LR': fields += [f'wing_{s}_{k}_rad' for k in ('stroke','deviation','feather')]+[f'wing_{s}_{k}_error_rad' for k in ('stroke','deviation','feather')]+[f'wing_{s}_aero_vertical_N']
        first_contact=None; zmin=float('inf'); zmax=-float('inf'); maxerr=0.; rows=0
        with (out/'trajectory.csv').open('w',newline='',encoding='utf-8') as fh:
            wr=csv.DictWriter(fh,fieldnames=fields); wr.writeheader()
            # Write the initialized state at t=0, then integrate and record each
            # actual post-step state at its actual timestamp.
            def write_state(stamp, desired_index, aero_values, contact_count=0):
                nonlocal first_contact,zmin,zmax,maxerr,rows
                if contact_count and first_contact is None: first_contact=float(stamp)
                z=float(data.qpos[root_q+2]); zmin=min(zmin,z); zmax=max(zmax,z)
                row={'time_s':float(stamp),'x_m':float(data.qpos[root_q]),'y_m':float(data.qpos[root_q+1]),'z_m':z,'q_w':float(data.qpos[root_q+3]),'q_x':float(data.qpos[root_q+4]),'q_y':float(data.qpos[root_q+5]),'q_z':float(data.qpos[root_q+6]),'contact':contact_count,'dt_s':DT}
                for side in 'LR':
                    for kind in ('stroke','deviation','feather'):
                        key=f'{side}_{kind}'; val=float(data.qpos[qadr[key]]); err=val-float(desired[key][desired_index]); maxerr=max(maxerr,abs(err)); row[f'wing_{side}_{kind}_rad']=val; row[f'wing_{side}_{kind}_error_rad']=err
                    row[f'wing_{side}_aero_vertical_N']=aero_values[side]
                wr.writerow(row); rows+=1
            write_state(0.0,0,{'L':0.0,'R':0.0},0)
            for i,t in enumerate(time):
                data.qfrc_applied[:]=0
                aero={s:0. for s in 'LR'}
                if active:
                    for s,gid in zip('LR',gids):
                        R=data.geom_xmat[gid].reshape(3,3); points=data.geom_xpos[gid]+ctr@R.T; ns=normals@R.T
                        # Mj point velocity batched through Jacobians, all local
                        # points remain on wing mesh and force acts only there.
                        body=int(model.geom_bodyid[gid]); Jp=np.zeros((3,model.nv)); Jr=np.zeros((3,model.nv))
                        vels=np.empty((len(points),3))
                        for pidx,p in enumerate(points):
                            mujoco.mj_jac(model,data,Jp,Jr,p,body); vels[pidx]=Jp@data.qvel
                        vn=np.einsum('ij,ij->i',vels,ns)
                        # Two-sided dissipative normal pressure and small tangential drag.
                        forces=(-.5*RHO*areas*vn*np.abs(vn))[:,None]*ns - (.5*RHO*.08*areas*np.linalg.norm(vels,axis=1))[:,None]*vels
                        total=forces.sum(axis=0); torque=np.cross(points-data.xipos[body],forces).sum(axis=0)
                        mujoco.mj_applyFT(model,data,total*1e6,torque*1e6,data.xipos[body],body,data.qfrc_applied)
                        aero[s]=float(total[2])
                if active and i<nstep:
                    # Exact desired wing accelerations, base accelerations are
                    # free-body dynamics. Inverse dynamics yields only six joint inputs.
                    mujoco.mj_forward(model,data); M=np.empty((model.nv,model.nv)); mujoco.mj_fullM(model,data,M)
                    qdd=np.zeros(model.nv)
                    # Discrete acceleration reaches the next desired hinge
                    # velocity exactly under Euler: qdot_next=qdot+dt*qdd.
                    for side,sgn in (('L',1),('R',-1)):
                        for kind in ('stroke','deviation','feather'):
                            key=f'{side}_{kind}'
                            qdd[dadr[key]]=((desired[key][i+1]-data.qpos[qadr[key]])/DT-data.qvel[dadr[key]])/DT
                    rhs=data.qfrc_passive[base]+data.qfrc_applied[base]-data.qfrc_bias[base]-M[np.ix_(base,all_dofs)]@qdd[all_dofs]
                    qdd[base]=np.linalg.solve(M[np.ix_(base,base)],rhs)
                    # Required generalized actuator forces = M*qdd+bias-passive-external.
                    required=M@qdd+data.qfrc_bias-data.qfrc_passive-data.qfrc_applied
                    data.qfrc_applied[all_dofs]+=required[all_dofs]
                # Wing-off is free fall with fixed initial wing pose, no aero.
                if i<nstep:
                    mujoco.mj_step(model,data); mujoco.mj_forward(model,data)
                contact=0
                for cidx in range(data.ncon):
                    c=data.contact[cidx]; n1=mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_GEOM,int(c.geom1)); n2=mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_GEOM,int(c.geom2))
                    if n1=='room_floor' or n2=='room_floor': contact+=1
                if i<nstep: write_state(t+DT,i+1,aero,contact)
                elif i==nstep: write_state(t,i,aero,contact)
                if first_contact is not None: break
        passed=active and first_contact is None and zmin>=.008 and zmax<=.012
        summary={'trial':name,'passed_height_gate':bool(passed),'gate_applies':active,'simulated_duration_s':(first_contact if first_contact else DURATION),'first_ground_contact_s':first_contact,'initial_height_m':.01,'min_root_z_m':zmin,'max_root_z_m':zmax,'physics_timestep_s':DT,'samples':rows,'maximum_absolute_wing_tracking_error_rad':maxerr,'mass_kg':1.23e-6,'numerical_mass_unit':'mg internally (compiled body masses and inertias uniformly scaled by 1e6; lengths/time/gravity unchanged; reported forces converted back to N)','model':'src/swatter/assets/anopheles_coluzzii/model.xml, compiled RAM edits only','wing_motion':'S2 steadyUnfed Fourier Eq. 7 at 576.60155275 Hz; right stroke/deviation reflected once; feather=90deg-rotation shared; wing local frame +47.5deg about Y makes stroke plane horizontal','actuation':'six wing hinges only; discrete qdd tracks next desired qdot under Euler; base acceleration solved as free body','aerodynamics':'wing triangles only; two-sided dissipative normal pressure F=-0.5*rho*A*vn*abs(vn)*n, plus tangential quadratic drag coefficient 0.08; no body aero or weight compensation','mean_wing_vertical_force_N':{s:float(np.mean([float(r[f'wing_{s}_aero_vertical_N']) for r in csv.DictReader((out/'trajectory.csv').open())])) if active else 0.0 for s in 'LR'},'weight_N':1.23e-6*9.81,'mean_total_wing_force_over_weight':float(sum(np.mean([float(r[f'wing_{s}_aero_vertical_N']) for r in csv.DictReader((out/'trajectory.csv').open())]) for s in 'LR')/(1.23e-6*9.81)) if active else 0.0,'air':{'density_kg_m3':RHO,'dynamic_viscosity_Pa_s':MU},'source_mat':str(mat_path.relative_to(ROOT)),'Fourier_coefficients_deg':{k:v.tolist() for k,v in co.items()},'orientation':'world +Z up; root xyz m; quaternion wxyz; start pitch nose-up 47.5deg about -Y','limitations':'Unsteady added-mass, rotational circulation, and validated aerodynamic coefficients are absent; this surrogate cannot establish biological flight capability.'}
        (out/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
        print(name, 'rows',rows,'contact',first_contact,'z',zmin,zmax,'max wing error',maxerr,'gate',passed)

if __name__=='__main__': main()
