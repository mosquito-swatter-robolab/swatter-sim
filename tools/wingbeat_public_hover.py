"""Run a published-coefficient quasi-steady wingbeat diagnostic.

The aerodynamic law is a deliberately simple wing-only quasi-steady pressure
surrogate. It is not a validated biological flight model.
"""
from __future__ import annotations
import csv, json, math, hashlib
import argparse
from pathlib import Path
import mujoco
import numpy as np
from scipy.io import loadmat

ROOT=Path(__file__).resolve().parents[1]
REPORT=ROOT/'reports/mosquito-wingbeat-02'
MODEL_PATH=ROOT/'src/swatter/assets/anopheles_coluzzii/model.xml'
DT=1e-5
DURATION=2.0
RHO=1.225
MU=1.81e-5
FREQ=576.60155275
C_L_ROT=1.55

def fourier(c, phase):
    n=(len(c)-1)//2
    out=np.full_like(phase,c[0],dtype=float)
    for k in range(1,n+1): out += c[k]*np.cos(k*phase)+c[n+k]*np.sin(k*phase)
    return out

def main():
    global DT
    parser=argparse.ArgumentParser()
    parser.add_argument('--dt',type=float,default=DT)
    parser.add_argument('--duration-s',type=float,default=DURATION,help='Simulation duration; default preserves the original 2 s run.')
    parser.add_argument('--out',type=Path,default=REPORT)
    parser.add_argument('--correct-proboscis',action='store_true',help='Set the proboscis geom mass to the README-intended 0.005 mg before compile; model file remains unchanged.')
    parser.add_argument('--wing-length-mm',type=float,default=2.5,help='Wing span along the source OBJ local Y axis in mm; chord and wing mass are unchanged.')
    parser.add_argument('--initial-forward-speed-m-s',type=float,default=0.0,help='Initialize free-root world +X linear velocity in m/s; no root actuation is added.')
    parser.add_argument('--initial-body-pitch-deg',type=float,default=47.5,help='Initial body pitch about world -Y in degrees; wing stroke-plane compensation remains fixed at 47.5 degrees.')
    parser.add_argument('--log-force-vector',action='store_true',help='Add signed total wing aerodynamic world XYZ force columns to trajectory.csv.')
    parser.add_argument('--reference-outline-04',action='store_true',help='Use the measured 20-strip, 3.02 mm wing outline from wingbeat-04 geometry calibration for both rendered mesh/inertia and aerodynamic sections.')
    parser.add_argument('--pitch-trial',choices=('fixed','feedback'),help='Run only the active wing trial and record pre-step force moments; feedback enables bounded pitch and altitude control.')
    parser.add_argument('--yaw-tape',type=Path,help='Archived JSON frames; yaw commands drive a bounded differential wing stroke amplitude.')
    parser.add_argument('--yaw-differential-max',type=float,default=.15,help='Maximum absolute differential wing stroke amplitude fraction (default preserves original 0.15).')
    parser.add_argument('--yaw-invariant-elevation',action='store_true',help='Use yaw-invariant elevation atan2(R20, hypot(R00,R10)) and derive its rate from world angular velocity.')
    parser.add_argument('--attitude-steering',action='store_true',help='Enable bounded roll damping and yaw-rate feedback through differential wing stroke amplitude, capped at 3%%.')
    parser.add_argument('--roll-cancellation-test',choices=('baseline','half'),help='Log heading/roll steering cancellation; half scales the roll term by 0.5 only on strong opposite-term steps. Requires --attitude-steering.')
    parser.add_argument('--steering-slew',action='store_true',help='Slew-limit tape differential commands; opt-in to preserve prior default behavior.')
    parser.add_argument('--matched-steering',action='store_true',help='Use the low-authority, sign-calibrated yaw feedforward mapping with the same slew as attitude feedback.')
    parser.add_argument('--heading-error-gain',type=float,default=0.5,help='Heading-error contribution gain in s^-1 for --attitude-steering (default 0.5).')
    parser.add_argument('--probe-start-s',type=float,help='Optional matched differential probe checkpoint; replay the normal controller exactly through this time.')
    parser.add_argument('--probe-delta',type=float,default=0.0,help='Differential amplitude fraction added after --probe-start-s; checkpoint baseline is held, with the normal 20/s slew limit.')
    args=parser.parse_args(); DT=args.dt
    if args.roll_cancellation_test and not args.attitude_steering:
        parser.error('--roll-cancellation-test requires --attitude-steering')
    if not math.isfinite(args.duration_s) or args.duration_s<=0: parser.error('--duration-s must be positive and finite')
    yaw_commands=None
    steps_per_hold=round(.01/DT)
    if args.yaw_tape:
        tape=json.loads(args.yaw_tape.read_text(encoding='utf-8'))
        tape_frames=tape['frames']
        yaw_commands=np.asarray([float(row['cmd_yaw_rate_rad_s']) for row in tape_frames[1:]],dtype=float)
        if len(tape_frames)!=201 or len(yaw_commands)!=200 or not np.all(np.isfinite(yaw_commands)):
            parser.error('--yaw-tape requires 201 frames and 200 finite interval commands')
        steps_per_hold=round(.01/DT)
        if abs(steps_per_hold*DT-.01)>1e-12:
            parser.error('--yaw-tape requires timestep that divides the 10 ms command hold exactly')
    if not math.isfinite(args.wing_length_mm) or args.wing_length_mm <= 0:
        parser.error('--wing-length-mm must be a positive finite number')
    if not math.isfinite(args.initial_forward_speed_m_s):
        parser.error('--initial-forward-speed-m-s must be finite')
    if not math.isfinite(args.initial_body_pitch_deg):
        parser.error('--initial-body-pitch-deg must be finite')
    if not math.isfinite(args.yaw_differential_max) or args.yaw_differential_max < 0:
        parser.error('--yaw-differential-max must be a nonnegative finite number')
    if not math.isfinite(args.heading_error_gain) or args.heading_error_gain < 0:
        parser.error('--heading-error-gain must be nonnegative and finite')
    if args.probe_start_s is not None and (not math.isfinite(args.probe_start_s) or args.probe_start_s < 0):
        parser.error('--probe-start-s must be nonnegative and finite')
    if not math.isfinite(args.probe_delta):
        parser.error('--probe-delta must be finite')
    probe_start_i=None if args.probe_start_s is None else round(args.probe_start_s/DT)
    out_root=args.out
    mat_path=REPORT/'source/coefficients/databaseS2_FourierSeries.mat'
    mat=loadmat(mat_path)
    co={key:np.asarray(mat[f'{key}_steadyUnfed_fourier_coeffs'],float).reshape(-1) for key in ('stroke','deviation','rotation')}
    spec=mujoco.MjSpec.from_file(str(MODEL_PATH))
    proboscis=spec.geom('proboscis')
    proboscis_mass_raw_kg=float(proboscis.mass)
    if args.correct_proboscis: proboscis.mass=5e-9
    proboscis_mass_used_kg=float(proboscis.mass)
    wing_mesh=spec.mesh('wing_outline')
    original_mesh_scale=np.asarray(wing_mesh.scale,dtype=float).copy()
    original_obj=ROOT/'src/swatter/assets/anopheles_coluzzii/acoluzzii_wing.obj'
    original_verts=[]
    for line in original_obj.read_text().splitlines():
        p=line.split()
        if p and p[0]=='v': original_verts.append([float(x) for x in p[1:4]])
    original_verts=np.asarray(original_verts)
    original_span_mm=float((original_verts[:,1].max()-original_verts[:,1].min())*original_mesh_scale[1]*1000)
    reference_calibration_path=ROOT/'reports/mosquito-wingbeat-04/cycle-geometry-check/geometry-calibration.json'
    reference_obj_path=ROOT/'reports/mosquito-wingbeat-04/source/reference-wing.obj'
    reference_sections=None
    if args.reference_outline_04:
        calibration=json.loads(reference_calibration_path.read_text(encoding='utf8'))
        reference_sections=calibration['paper_panel_geometry']['sections']
        if len(reference_sections)!=20:
            parser.error(f'--reference-outline-04 requires exactly 20 calibrated sections; found {len(reference_sections)}')
        # A strip-tiled OBJ preserves each measured midpoint chord, centroid,
        # and rescaled span interval exactly. Coordinates are already in SI
        # (metres) here; the mesh scale stays unity, so 3.02 mm is not applied
        # a second time. Each tile is two triangles and the same sections below
        # drive the aerodynamic forces.
        obj_lines=['# 20 measured wingbeat-04 strip tiles; calibration coordinates converted mm -> m']
        vertex_index=1
        for section in reference_sections:
            y0,y1=(float(v)/1000.0 for v in section['span_interval_rescaled_mm'])
            xa,xb=(float(v)/1000.0 for v in section['x_model_interval_mm'])
            x0,x1=min(xa,xb),max(xa,xb)
            corners=((x0,y0,0.0),(x1,y0,0.0),(x1,y1,0.0),(x0,y1,0.0))
            obj_lines.extend('v %.12g %.12g %.12g'%p for p in corners)
            obj_lines.append(f'f {vertex_index} {vertex_index+1} {vertex_index+2}')
            obj_lines.append(f'f {vertex_index} {vertex_index+2} {vertex_index+3}')
            vertex_index+=4
        reference_obj_path.parent.mkdir(parents=True,exist_ok=True)
        reference_obj_path.write_text('\n'.join(obj_lines)+'\n',encoding='utf8')
        wing_mesh.file=str(reference_obj_path)
        wing_mesh.scale=np.ones(3)
        span_scale=1.0
    else:
        span_scale=args.wing_length_mm/original_span_mm
        wing_mesh.scale=np.array([original_mesh_scale[0],original_mesh_scale[1]*span_scale,original_mesh_scale[2]])
    # Apply the total mass once on the compiled model below; the model XML's
    # deprecated compiler settotalmass attribute would otherwise emit a warning.
    spec.compiler.settotalmass=0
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
    compiled_wing_body_mass_kg={s:float(model.body_mass[mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,f'wing_{s}')]) for s in 'LR'}
    compiled_whole_mass_kg=float(model.body_mass.sum())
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
    root_pitch=[math.cos(math.radians(args.initial_body_pitch_deg)/2),0,-math.sin(math.radians(args.initial_body_pitch_deg)/2),0]
    # Rotate the wing frames +47.5deg about local Y to cancel the body pitch
    # and keep the stroke plane horizontal in world coordinates.
    for side in 'LR':
        bid=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,f'wing_{side}')
        model.body_quat[bid]=[math.cos(math.radians(47.5)/2),0,math.sin(math.radians(47.5)/2),0]
    nstep=round(args.duration_s/DT); time=np.arange(nstep+1)*DT; phase=2*np.pi*FREQ*time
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
    desired_base={k:v.copy() for k,v in desired.items()}
    prescribed_v={}
    for side,sgn in (('L',1),('R',-1)):
        prescribed_v[f'{side}_stroke']=sgn*vel['stroke']; prescribed_v[f'{side}_deviation']=sgn*vel['deviation']; prescribed_v[f'{side}_feather']=-vel['rotation']
    # 20 equal spanwise strips from the source OBJ, whose local x/y axes are
    # chord/span. Evaluate raw coordinates through each wing body frame.
    gids=[mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_GEOM,f'wing_{s}_outline') for s in 'LR']
    obj=original_obj
    verts=[]; faces=[]
    for line in obj.read_text().splitlines():
        p=line.split()
        if p and p[0]=='v': verts.append([float(x) for x in p[1:4]])
        elif p and p[0]=='f': faces.append([int(x.split('/')[0])-1 for x in p[1:4]])
    verts=np.asarray(verts)
    verts[:,1] *= span_scale
    strips=[]
    if reference_sections is not None:
        for section in reference_sections:
            y0,y1=(float(v)/1000.0 for v in section['span_interval_rescaled_mm'])
            xa,xb=(float(v)/1000.0 for v in section['x_model_interval_mm'])
            x0,x1=min(xa,xb),max(xa,xb)
            chord=x1-x0; dr=y1-y0; y=.5*(y0+y1)
            strips.append((np.array([.5*(x0+x1),y,0.]),chord*dr,chord,dr))
    else:
        span_edges=np.linspace(verts[:,1].min(),verts[:,1].max(),21)
        for j in range(20):
            y=.5*(span_edges[j]+span_edges[j+1]); xs=[]
            for a,b in zip(verts,np.roll(verts,-1,axis=0)):
                if (a[1]<=y<b[1]) or (b[1]<=y<a[1]): xs.append(a[0]+(y-a[1])*(b[0]-a[0])/(b[1]-a[1]))
            if len(xs)<2: continue
            chord=max(xs)-min(xs); dr=span_edges[j+1]-span_edges[j]
            strips.append((np.array([.5*(min(xs)+max(xs)),y,0.]),chord*dr,chord,dr))
    all_dofs=np.array([dadr[k] for k in desired]); base=np.arange(root_d,root_d+6)
    trial_modes=(True,) if args.pitch_trial else (True,False)
    for active in trial_modes:
        data=mujoco.MjData(model); data.qpos[root_q:root_q+3]=[0,0,.01]; data.qpos[root_q+3:root_q+7]=root_pitch
        data.qvel[root_d:root_d+3]=[args.initial_forward_speed_m_s,0,0]
        for key in desired: data.qpos[qadr[key]]=desired[key][0]
        if active:
            for key in desired: data.qvel[dadr[key]]=prescribed_v[key][0]
        mujoco.mj_forward(model,data)
        root_body=int(model.jnt_bodyid[root_joint])
        subtree=[]
        for bid in range(1,model.nbody):
            ancestor=bid
            while ancestor and ancestor!=root_body: ancestor=int(model.body_parentid[ancestor])
            if ancestor==root_body: subtree.append(bid)
        subtree_mass=float(model.body_mass[subtree].sum())
        root_rotation=data.xmat[root_body].reshape(3,3)
        subtree_com_world=np.average(data.xipos[subtree],axis=0,weights=model.body_mass[subtree])
        subtree_com_root_x= (subtree_com_world-data.xpos[root_body]) @ root_rotation[:,0]
        name='active' if active else 'off'; out=out_root/name; out.mkdir(parents=True,exist_ok=True)
        pitch_trial_enabled=args.pitch_trial is not None
        pitch_target_rad=math.radians(args.initial_body_pitch_deg)
        pitch_offset_rad=0.0
        stroke_scale=1.0
        steering_differential=0.0
        cancellation_fh=None; cancellation_wr=None
        cancellation_fields=['time_s','H_heading_term','H_feedforward_term','H_heading_error_term','H_rate_term','R_roll_term','R_angle_term','R_rate_term','H_plus_R_raw','abs_H_plus_abs_R','cancellation_C','strong_cancellation','roll_scale','scaled_R','differential_sum_raw','clamped_target','applied_diff_before','applied_diff_after','applied_diff_delta']
        fields=['time_s','x_m','y_m','z_m','q_w','q_x','q_y','q_z','contact','dt_s']
        if yaw_commands is not None or args.attitude_steering: fields += ['steering_command_index','steering_cmd_yaw_rate_rad_s','steering_differential_amplitude','realized_wing_stroke_asymmetry_rad','roll_feedback_rad','roll_rate_feedback_rad_s','yaw_feedback_rad','yaw_rate_feedback_rad_s']
        if args.log_force_vector: fields += ['total_aero_world_Fx_N','total_aero_world_Fy_N','total_aero_world_Fz_N']
        for s in 'LR': fields += [f'wing_{s}_{k}_rad' for k in ('stroke','deviation','feather')]+[f'wing_{s}_{k}_error_rad' for k in ('stroke','deviation','feather')]+[f'wing_{s}_translational_Fz_N',f'wing_{s}_rotational_Fz_N']
        first_contact=None; zmin=float('inf'); zmax=-float('inf'); maxerr=0.; rows=0
        torque_fields=['time_s','dt_s','pitch_nose_up_rad','pitch_rate_nose_up_rad_s','angular_momentum_y_Nms','com_x_m','com_y_m','com_z_m','pitch_offset_rad','stroke_amplitude_scale','total_Fx_N','total_Fy_N','total_Fz_N']
        for side in 'LR': torque_fields += [f'wing_{side}_F{axis}_N' for axis in 'xyz']+[f'wing_{side}_pitch_moment_y_from_zFx_Nm',f'wing_{side}_pitch_moment_y_from_minus_xFz_Nm',f'wing_{side}_pitch_moment_y_total_Nm']
        torque_fh=(out/'torque.csv').open('w',newline='',encoding='utf-8') if pitch_trial_enabled else None
        if args.roll_cancellation_test:
            cancellation_fh=(out/'steering_cancellation.csv').open('w',newline='',encoding='utf-8')
            cancellation_wr=csv.DictWriter(cancellation_fh,fieldnames=cancellation_fields); cancellation_wr.writeheader()
        torque_wr=csv.DictWriter(torque_fh,fieldnames=torque_fields) if torque_fh else None
        if torque_wr: torque_wr.writeheader()
        with (out/'trajectory.csv').open('w',newline='',encoding='utf-8') as fh:
            wr=csv.DictWriter(fh,fieldnames=fields); wr.writeheader()
            # Write the initialized state at t=0, then integrate and record each
            # actual post-step state at its actual timestamp.
            def write_state(stamp, desired_index, aero_values, contact_count=0, aero_world_force=None):
                nonlocal first_contact,zmin,zmax,maxerr,rows
                if contact_count and first_contact is None: first_contact=float(stamp)
                z=float(data.qpos[root_q+2]); zmin=min(zmin,z); zmax=max(zmax,z)
                row={'time_s':float(stamp),'x_m':float(data.qpos[root_q]),'y_m':float(data.qpos[root_q+1]),'z_m':z,'q_w':float(data.qpos[root_q+3]),'q_x':float(data.qpos[root_q+4]),'q_y':float(data.qpos[root_q+5]),'q_z':float(data.qpos[root_q+6]),'contact':contact_count,'dt_s':DT}
                if yaw_commands is not None or args.attitude_steering:
                    step_index=round(float(stamp)/DT)
                    command_index=min(max(0,(step_index-1)//steps_per_hold),199)
                    command=float(yaw_commands[command_index]) if yaw_commands is not None else 0.0
                    rot=data.xmat[root_body].reshape(3,3)
                    spatial_velocity=np.zeros(6); mujoco.mj_objectVelocity(model,data,mujoco.mjtObj.mjOBJ_BODY,root_body,spatial_velocity,0)
                    roll_now=math.atan2(float(rot[2,1]),float(rot[2,2])); yaw_now=math.atan2(float(rot[1,0]),float(rot[0,0]))
                    forward=rot[:,0]; forward_dot=np.cross(spatial_velocity[:3],forward)
                    yaw_denominator=float(rot[0,0]**2+rot[1,0]**2)
                    yaw_rate_now=0.0 if yaw_denominator<=1e-12 else float((rot[0,0]*forward_dot[1]-rot[1,0]*forward_dot[0])/yaw_denominator)
                    row.update({'steering_command_index':command_index,'steering_cmd_yaw_rate_rad_s':command,'steering_differential_amplitude':steering_differential,'realized_wing_stroke_asymmetry_rad':float(data.qpos[qadr['L_stroke']]+data.qpos[qadr['R_stroke']]),'roll_feedback_rad':roll_now,'roll_rate_feedback_rad_s':float(spatial_velocity[0]),'yaw_feedback_rad':yaw_now,'yaw_rate_feedback_rad_s':yaw_rate_now})
                if args.log_force_vector: row.update(dict(zip(('total_aero_world_Fx_N','total_aero_world_Fy_N','total_aero_world_Fz_N'),map(float,aero_world_force if aero_world_force is not None else (0,0,0)))))
                for side in 'LR':
                    for kind in ('stroke','deviation','feather'):
                        key=f'{side}_{kind}'; val=float(data.qpos[qadr[key]]); err=val-float(desired[key][desired_index]); maxerr=max(maxerr,abs(err)); row[f'wing_{side}_{kind}_rad']=val; row[f'wing_{side}_{kind}_error_rad']=err
                    row[f'wing_{side}_translational_Fz_N']=aero_values[side][0]; row[f'wing_{side}_rotational_Fz_N']=aero_values[side][1]
                wr.writerow(row); rows+=1
            write_state(0.0,0,{'L':(0.0,0.0),'R':(0.0,0.0)},0)
            for i,t in enumerate(time):
                if pitch_trial_enabled and i>=nstep: break
                data.qfrc_applied[:]=0
                aero={s:(0.,0.) for s in 'LR'}
                aero_world_force=np.zeros(3)
                patch_pitch_moments={s:[0.0,0.0] for s in 'LR'}
                wing_forces={s:np.zeros(3) for s in 'LR'}
                desired_now={k:float(v[i]) for k,v in desired_base.items()}
                desired_next={k:float(v[i+1]) for k,v in desired_base.items()} if i+1<=nstep else desired_now.copy()
                if pitch_trial_enabled:
                    for k,val in desired_now.items(): desired[k][i]=val
                probe_active=probe_start_i is not None and i>=probe_start_i
                if args.pitch_trial=='feedback':
                    rot=data.xmat[root_body].reshape(3,3)
                    spatial_velocity=np.zeros(6); mujoco.mj_objectVelocity(model,data,mujoco.mjtObj.mjOBJ_BODY,root_body,spatial_velocity,0)
                    if args.yaw_invariant_elevation:
                        forward=rot[:,0]
                        horizontal=math.hypot(float(rot[0,0]),float(rot[1,0]))
                        pitch_now=math.atan2(float(rot[2,0]),horizontal)
                        # MuJoCo objectVelocity returns world-frame angular velocity.
                        forward_dot=np.cross(spatial_velocity[:3],forward)
                        denominator=horizontal*horizontal+float(rot[2,0])**2
                        if horizontal <= 1e-12 or denominator <= 1e-24:
                            pitch_rate_now=0.0
                        else:
                            horizontal_dot=(rot[0,0]*forward_dot[0]+rot[1,0]*forward_dot[1])/horizontal
                            pitch_rate_now=(horizontal*forward_dot[2]-rot[2,0]*horizontal_dot)/denominator
                    else:
                        pitch_now=math.atan2(float(rot[2,0]),float(rot[0,0]))
                        pitch_rate_now=-float(spatial_velocity[1])
                    pitch_error=pitch_target_rad-pitch_now
                    # Nose-up correction is forward (negative symmetric stroke offset).
                    offset_target=float(np.clip(-1.5*pitch_error+0.008*pitch_rate_now,-math.radians(35),math.radians(35)))
                    offset_rate=math.radians(7200.0)
                    pitch_offset_rad+=float(np.clip(offset_target-pitch_offset_rad,-offset_rate*DT,offset_rate*DT))
                    altitude_error=.01-float(data.qpos[root_q+2])
                    vertical_speed=float(data.qvel[root_d+2])
                    scale_target=float(np.clip(1.0+100.0*altitude_error-.4*vertical_speed,.70,1.30))
                    stroke_scale+=float(np.clip(scale_target-stroke_scale,-20.0*DT,20.0*DT))
                    if probe_active:
                        if i==probe_start_i: probe_base_differential=steering_differential
                        probe_target=float(np.clip(probe_base_differential+args.probe_delta,-.03,.03))
                        steering_differential+=float(np.clip(probe_target-steering_differential,-20.0*DT,20.0*DT))
                    elif yaw_commands is not None or args.attitude_steering:
                        command=float(yaw_commands[min(i//steps_per_hold,199)]) if yaw_commands is not None else 0.0
                        rot=data.xmat[root_body].reshape(3,3)
                        spatial_velocity=np.zeros(6); mujoco.mj_objectVelocity(model,data,mujoco.mjtObj.mjOBJ_BODY,root_body,spatial_velocity,0)
                        if args.attitude_steering:
                            roll_now=math.atan2(float(rot[2,1]),float(rot[2,2]))
                            yaw_now=math.atan2(float(rot[1,0]),float(rot[0,0]))
                            forward=rot[:,0]; forward_dot=np.cross(spatial_velocity[:3],forward)
                            yaw_denominator=float(rot[0,0]**2+rot[1,0]**2)
                            yaw_rate_now=0.0 if yaw_denominator<=1e-12 else float((rot[0,0]*forward_dot[1]-rot[1,0]*forward_dot[0])/yaw_denominator)
                            command_index=min(i//steps_per_hold,199)
                            within_interval=i%steps_per_hold
                            target_yaw=sum(float(v)*.01 for v in yaw_commands[:command_index])+float(yaw_commands[command_index])*within_interval*DT
                            yaw_error=math.atan2(math.sin(target_yaw-yaw_now),math.cos(target_yaw-yaw_now))
                            H=-.0083*(command+args.heading_error_gain*yaw_error-yaw_rate_now)
                            R=-.03*roll_now-.001*float(spatial_velocity[0])
                            cancellation_C=0.0; strong_cancellation=False; roll_scale=1.0
                            abs_terms=abs(H)+abs(R)
                            if abs_terms>0.0:
                                cancellation_C=(abs_terms-abs(H+R))/abs_terms
                                strong_cancellation=(H*R<0.0 and cancellation_C>=0.5 and min(abs(H),abs(R))>=.001)
                            if args.roll_cancellation_test=='half' and strong_cancellation: roll_scale=.5
                            scaled_R=roll_scale*R
                            differential_sum_raw=H+scaled_R
                            if args.roll_cancellation_test=='baseline':
                                differential_target=float(np.clip(-.0083*(command+args.heading_error_gain*yaw_error-yaw_rate_now)-.03*roll_now-.001*float(spatial_velocity[0]),-.03,.03))
                            else:
                                differential_target=float(np.clip(differential_sum_raw,-.03,.03))
                            applied_before=steering_differential
                            steering_differential+=float(np.clip(differential_target-steering_differential,-20.0*DT,20.0*DT))
                            if cancellation_wr:
                                cancellation_wr.writerow({'time_s':float(t),'H_heading_term':H,'H_feedforward_term':-.0083*command,'H_heading_error_term':-.0083*args.heading_error_gain*yaw_error,'H_rate_term':.0083*yaw_rate_now,'R_roll_term':R,'R_angle_term':-.03*roll_now,'R_rate_term':-.001*float(spatial_velocity[0]),'H_plus_R_raw':H+R,'abs_H_plus_abs_R':abs_terms,'cancellation_C':cancellation_C,'strong_cancellation':int(strong_cancellation),'roll_scale':roll_scale,'scaled_R':scaled_R,'differential_sum_raw':differential_sum_raw,'clamped_target':differential_target,'applied_diff_before':applied_before,'applied_diff_after':steering_differential,'applied_diff_delta':steering_differential-applied_before})
                        elif args.matched_steering:
                            differential_target=float(np.clip(-.0083*command,-.03,.03))
                            steering_differential+=float(np.clip(differential_target-steering_differential,-20.0*DT,20.0*DT))
                        elif args.steering_slew:
                            differential_target=args.yaw_differential_max*float(np.clip(command/.8,-1.,1.))
                            steering_differential+=float(np.clip(differential_target-steering_differential,-20.0*DT,20.0*DT))
                        else:
                            steering_differential=args.yaw_differential_max*float(np.clip(command/.8,-1.,1.))
                    for side,sgn in (('L',1),('R',-1)):
                        for kind in ('stroke','deviation','feather'):
                            key=f'{side}_{kind}'
                            if kind=='stroke':
                                amplitude=1.0
                                if yaw_commands is not None or args.attitude_steering:
                                    differential=steering_differential
                                    amplitude=1.0+sgn*differential
                                desired_now[key]=amplitude*stroke_scale*float(desired_base[key][i])+sgn*pitch_offset_rad
                                if i+1<=nstep: desired_next[key]=amplitude*stroke_scale*float(desired_base[key][i+1])+sgn*pitch_offset_rad
                    for key,val in desired_now.items(): desired[key][i]=val
                    if i+1<=nstep:
                        for key,val in desired_next.items(): desired[key][i+1]=val
                if active:
                    for s,gid in zip('LR',gids):
                        # Mj point velocity batched through Jacobians, all local
                        # points remain on wing mesh and force acts only there.
                        body=int(model.geom_bodyid[gid]); Jp=np.zeros((3,model.nv)); Jr=np.zeros((3,model.nv))
                        bid=int(model.geom_bodyid[gid]); R=data.xmat[bid].reshape(3,3); origin=data.xpos[bid]
                        mirror=np.diag([1.,1.,1.]) if s=='L' else np.diag([1.,-1.,-1.])
                        chord_axis=R@mirror@np.array([1.,0.,0.]); span_axis=R@mirror@np.array([0.,1.,0.]); normal_axis=R@mirror@np.array([0.,0.,1.])
                        points=np.asarray([origin+R@mirror@st[0] for st in strips]); vels=np.empty((len(points),3))
                        for pidx,p in enumerate(points):
                            mujoco.mj_jac(model,data,Jp,Jr,p,body); vels[pidx]=Jp@data.qvel
                        vc=vels@chord_axis; vn=vels@normal_axis; speed=np.hypot(vc,vn)+1e-12
                        alpha=np.arctan2(np.abs(vn),np.abs(vc)); adeg=np.rad2deg(alpha)
                        cl=.225+1.58*np.sin(np.deg2rad(2.13*adeg-7.2))
                        cd=1.92-1.55*np.cos(np.deg2rad(2.04*adeg-9.82))
                        flow=(vc[:,None]*chord_axis+vn[:,None]*normal_axis)/speed[:,None]
                        lift=-np.sign(vn)[:,None]*(normal_axis[None,:]-(flow@normal_axis)[:,None]*flow)
                        lift/=np.maximum(np.linalg.norm(lift,axis=1)[:,None],1e-12)
                        strip_area=np.array([st[1] for st in strips]); chord_len=np.array([st[2] for st in strips]); widths=np.array([st[3] for st in strips])
                        ftrans=(.5*RHO*strip_area*speed**2)[:,None]*(cl[:,None]*lift-cd[:,None]*flow)
                        omega=data.qvel[dadr[f'{s}_feather']]
                        feather_axis=data.xaxis[joints[f'{s}_feather']]
                        omega_span=omega*np.dot(feather_axis,span_axis)
                        frot=(-C_L_ROT*RHO*chord_len**2*widths*omega_span*np.sign(vc)*speed)[:,None]*normal_axis
                        forces=ftrans+frot; total=forces.sum(axis=0); torque=np.cross(points-data.xipos[body],forces).sum(axis=0)
                        com=data.subtree_com[root_body]
                        patch_pitch_moments[s][0]=float(np.sum((points[:,2]-com[2])*forces[:,0]))
                        patch_pitch_moments[s][1]=float(np.sum(-(points[:,0]-com[0])*forces[:,2]))
                        wing_forces[s]=total.copy()
                        aero_world_force += total
                        mujoco.mj_applyFT(model,data,total*1e6,torque*1e6,data.xipos[body],body,data.qfrc_applied)
                        aero[s]=(float(ftrans[:,2].sum()),float(frot[:,2].sum()))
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
                            qdd[dadr[key]]=((desired_next[key]-data.qpos[qadr[key]])/DT-data.qvel[dadr[key]])/DT
                    rhs=data.qfrc_passive[base]+data.qfrc_applied[base]-data.qfrc_bias[base]-M[np.ix_(base,all_dofs)]@qdd[all_dofs]
                    qdd[base]=np.linalg.solve(M[np.ix_(base,base)],rhs)
                    # Required generalized actuator forces = M*qdd+bias-passive-external.
                    required=M@qdd+data.qfrc_bias-data.qfrc_passive-data.qfrc_applied
                    data.qfrc_applied[all_dofs]+=required[all_dofs]
                # Record the pre-step whole-body force balance before advancing.
                if torque_wr:
                    mujoco.mj_subtreeVel(model,data)
                    rot=data.xmat[root_body].reshape(3,3)
                    pitch_now=math.atan2(float(rot[2,0]),float(rot[0,0]))
                    spatial_velocity=np.zeros(6); mujoco.mj_objectVelocity(model,data,mujoco.mjtObj.mjOBJ_BODY,root_body,spatial_velocity,0)
                    row={'time_s':float(t),'dt_s':DT,'pitch_nose_up_rad':pitch_now,'pitch_rate_nose_up_rad_s':-float(spatial_velocity[1]),'angular_momentum_y_Nms':float(data.subtree_angmom[root_body][1])/1e6,'com_x_m':float(data.subtree_com[root_body][0]),'com_y_m':float(data.subtree_com[root_body][1]),'com_z_m':float(data.subtree_com[root_body][2]),'pitch_offset_rad':pitch_offset_rad,'stroke_amplitude_scale':stroke_scale,'total_Fx_N':float(aero_world_force[0]),'total_Fy_N':float(aero_world_force[1]),'total_Fz_N':float(aero_world_force[2])}
                    for side in 'LR':
                        zfx,xzf=patch_pitch_moments[side]
                        for axis,value in zip('xyz',wing_forces[side]): row[f'wing_{side}_F{axis}_N']=float(value)
                        row[f'wing_{side}_pitch_moment_y_from_zFx_Nm']=zfx
                        row[f'wing_{side}_pitch_moment_y_from_minus_xFz_Nm']=xzf
                        row[f'wing_{side}_pitch_moment_y_total_Nm']=zfx+xzf
                    torque_wr.writerow(row)
                # Wing-off is free fall with fixed initial wing pose, no aero.
                if i<nstep:
                    mujoco.mj_step(model,data); mujoco.mj_forward(model,data)
                contact=0
                for cidx in range(data.ncon):
                    c=data.contact[cidx]; n1=mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_GEOM,int(c.geom1)); n2=mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_GEOM,int(c.geom2))
                    if n1=='room_floor' or n2=='room_floor': contact+=1
                if i<nstep: write_state(t+DT,i+1,aero,contact,aero_world_force)
                # t[nstep] was already written as the post-step state of nstep-1.
                if first_contact is not None and yaw_commands is None: break
        if torque_fh: torque_fh.close()
        if cancellation_fh: cancellation_fh.close()
        passed=active and first_contact is None and zmin>=.008 and zmax<=.012
        read_rows=list(csv.DictReader((out/'trajectory.csv').open()))
        means={term:{s:float(np.mean([float(r[f'wing_{s}_{term}_Fz_N']) for r in read_rows])) if active else 0.0 for s in 'LR'} for term in ('translational','rotational')}
        summary={'trial':name,'pitch_trial_mode':args.pitch_trial,'pitch_feedback':({'signals':['yaw-invariant forward-vector elevation atan2(R20, hypot(R00,R10))' if args.yaw_invariant_elevation else 'legacy planar forward-vector angle atan2(R20,R00)','elevation rate from world angular velocity via fdot=omega cross forward with singularity guard' if args.yaw_invariant_elevation else 'legacy pitch rate = -world omega_y','root altitude and world vertical velocity'],'elevation_sensor_mode':'yaw-invariant' if args.yaw_invariant_elevation else 'legacy','elevation_rate_singularity_guard':'rate set to zero when horizontal forward projection <= 1e-12 or derivative denominator <= 1e-24' if args.yaw_invariant_elevation else None,'target_pitch_deg':args.initial_body_pitch_deg,'pitch_offset_control':'clip(-1.5*(target_pitch-pitch) + 0.008*pitch_rate, -35deg, +35deg), then slew-limit at 7200deg/s','pitch_pd_gains':{'kp_rad_per_rad':1.5,'kd_rad_per_rad_s':0.008},'pitch_offset_limits_deg':[-35.0,35.0],'pitch_offset_slew_limit_deg_s':7200.0,'altitude_target_m':.01,'stroke_scale_control':'clip(1 + 100*(z_target-z) - 0.4*vz, 0.70, 1.30)','stroke_scale_limits':[.70,1.30],'stroke_scale_slew_limit_per_s':20.0,'symmetric_offset_convention':'left stroke receives +offset and right receives -offset; negative offset moves both wings forward','direct_root_actuation':False} if args.pitch_trial=='feedback' else None),'torque_log':({'file':'torque.csv','rows_per_applied_interval':True,'moment_convention':'world +Y, M_y=sum((z-z_com)*Fx)+sum(-(x-x_com)*Fz); positive Y is nose-down for the recorded nose-up pitch convention','angular_momentum_source':'mj_subtreeVel whole-body subtree_angmom[root_body], converted from internal mg to kg','force_points':'all 20 strip force patches on both wings, summed about the instantaneous whole-body subtree COM'} if pitch_trial_enabled else None),'passed_height_gate':bool(passed),'gate_applies':active,'simulated_duration_s':float(read_rows[-1]['time_s']),'first_ground_contact_s':first_contact,'airborne_duration_until_first_contact_s':first_contact,'initial_height_m':.01,'initial_forward_speed_m_s':args.initial_forward_speed_m_s,'initial_velocity_world_m_s':[args.initial_forward_speed_m_s,0,0],'initial_body_pitch_deg':args.initial_body_pitch_deg,'initial_wing_plane_pitch_relative_to_body_deg':47.5,'initial_absolute_stroke_plane_pitch_deg':args.initial_body_pitch_deg-47.5,'min_root_z_m':zmin,'max_root_z_m':zmax,'physics_timestep_s':DT,'samples':rows,'maximum_absolute_wing_tracking_error_rad':maxerr if active else None,'off_wave_deviation_diagnostic_max_abs_rad':maxerr if not active else None,'tracking_error_note':'For active runs this is prescribed-wave tracking error. In the off CSV, *_error_rad is only deviation from the moving reference wave; it is not tracking error because off wings are unactuated.','mass_kg':1.23e-6,'numerical_mass_unit':'mg internally (compiled body masses and inertias uniformly scaled by 1e6; lengths/time/gravity unchanged; reported forces converted back to N)','wing_geometry':{'flag_enabled':args.wing_length_mm!=2.5,'flag_name':'--wing-length-mm','requested_span_mm':args.wing_length_mm,'source_obj_span_mm':original_span_mm,'span_scale_factor':span_scale,'chord_scale_factor':1.0,'mesh_scale_before':original_mesh_scale.tolist(),'mesh_scale_after':np.asarray(wing_mesh.scale,dtype=float).tolist(),'chord_unchanged':True,'wing_mass_unchanged':True,'strip_count':len(strips),'strip_summed_area_m2':float(sum(st[1] for st in strips)),'compiled_individual_wing_body_mass_kg':compiled_wing_body_mass_kg,'compiled_whole_model_mass_kg':compiled_whole_mass_kg},'model':'src/swatter/assets/anopheles_coluzzii/model.xml, compiled RAM edits only','proboscis_mass_change':{'flag_enabled':bool(args.correct_proboscis),'raw_geom_mass_kg_before':proboscis_mass_raw_kg,'raw_geom_mass_kg_used':proboscis_mass_used_kg,'compiled_subtree_total_mass_kg_before_uniform_numeric_scaling':subtree_mass/1e6,'compiled_root_x_subtree_com_m':float(subtree_com_root_x),'com_frame':'root body local +X projection; COM evaluated at initial pose over root body descendants only'},'wing_motion':'S2 steadyUnfed Fourier Eq. 7 at 576.60155275 Hz; right stroke/deviation reflected once; feather=90deg-rotation shared; wing local frame +47.5deg about Y makes stroke plane horizontal','actuation':'Six wing hinges are prescribed only in active runs. Off is free fall with fixed initial wing pose, no aerodynamic force, and no actuation. Active base motion remains free-body dynamics. The initial world +X root velocity is applied once at initialization; no root actuator is used.','aerodynamics':'Muijres et al. 2017 DOI 10.1242/jeb.163402; Sane-Dickinson translational polar on 20 equal span strips from horizontal intersections of the source OBJ contour. Crot=1.55 rotational circulation term, signed Frot=-Crot*rho*c^2*dr*omega_span*sign(vc)*speed*normal. Right strip vectors reflected by diag(1,-1,-1); incidence is folded with atan2(abs(vn),abs(vc)). No body aero or weight compensation.','mean_wing_Fz_N':means,'weight_N':1.23e-6*9.81,'mean_total_wing_Fz_over_weight':sum(sum(means[t].values()) for t in means)/(1.23e-6*9.81) if active else 0.0,'air':{'density_kg_m3':RHO,'dynamic_viscosity_Pa_s':MU},'source_mat':str(mat_path.relative_to(ROOT)),'Fourier_coefficients_deg':{k:v.tolist() for k,v in co.items()},'orientation':'world +Z up; root xyz m; quaternion wxyz; start pitch nose-up as recorded in initial_body_pitch_deg about -Y','limitations':'Quasi-steady approximation; no unsteady added mass, body aerodynamics, or weight compensation.'}
        if yaw_commands is not None:
            quat=np.asarray([[float(r[f'q_{k}']) for k in 'wxyz'] for r in read_rows])
            yaw=np.unwrap(np.arctan2(2*(quat[:,0]*quat[:,3]+quat[:,1]*quat[:,2]),1-2*(quat[:,2]**2+quat[:,3]**2)))
            xy=np.asarray([[float(r['x_m']),float(r['y_m'])] for r in read_rows])
            mapping=(f'differential = clip(-0.0083*(yaw_rate_command + {args.heading_error_gain:g}*wrapped_heading_error - measured_heading_rate) - 0.03*roll - 0.001*world_omega_x, -0.03, +0.03); heading target is command integral to current simulation time; one update per physics step; slew limit 20 fraction/s; measured sign from paired corrected-mass +/-3% pulse calibration.' if args.attitude_steering else 'differential target = -0.0083 * yaw_rate_command, clipped to +/-3%, one update per physics step; slew limit 20 fraction/s.' if args.matched_steering else f'differential target = {args.yaw_differential_max:g} * clip(cmd_yaw_rate_rad_s / 0.8, -1, +1); one update per physics step; slew limit 20 fraction/s.' if args.steering_slew else f'differential = {args.yaw_differential_max:g} * clip(cmd_yaw_rate_rad_s / 0.8, -1, +1) (legacy, unslewed).')
            summary['steering']={'input_file':str(args.yaw_tape),'command_count':len(yaw_commands),'command_sha256':hashlib.sha256(json.dumps(yaw_commands.tolist(),separators=(',',':')).encode()).hexdigest(),'hold_s':.01,'mapping':mapping,'heading_error_gain_per_s':args.heading_error_gain if args.attitude_steering else None,'feedback_inputs':(['wrapped target-heading error','geometric heading rate derived from forward-vector derivative and world angular velocity','Euler roll from body rotation matrix','world angular velocity omega_x for roll damping'] if args.attitude_steering else []),'differential_amplitude_fraction_limits':[-(.03 if (args.attitude_steering or args.matched_steering) else args.yaw_differential_max),(.03 if (args.attitude_steering or args.matched_steering) else args.yaw_differential_max)],'slew_limit_fraction_per_s':20.0 if (args.attitude_steering or args.steering_slew or args.matched_steering) else None,'direct_body_wrenches':False,'root_pose_driven':False,'final_yaw_unwrapped_rad':float(yaw[-1]),'path_xy_start_m':xy[0].tolist(),'path_xy_end_m':xy[-1].tolist(),'path_length_xy_m':float(np.linalg.norm(np.diff(xy,axis=0),axis=1).sum()),'x_range_m':[float(xy[:,0].min()),float(xy[:,0].max())],'y_range_m':[float(xy[:,1].min()),float(xy[:,1].max())],'altitude_start_m':float(read_rows[0]['z_m']),'altitude_end_m':float(read_rows[-1]['z_m']),'altitude_range_m':[float(min(float(r['z_m']) for r in read_rows)),float(max(float(r['z_m']) for r in read_rows))]}
            if args.roll_cancellation_test:
                summary['steering']['roll_cancellation_test']={'mode':args.roll_cancellation_test,'file':'steering_cancellation.csv','definition':'H=-0.0083*(command+heading_error_gain*wrapped_heading_error-geometric_heading_rate); R=-0.03*roll-0.001*world_omega_x; C=(abs(H)+abs(R)-abs(H+R))/(abs(H)+abs(R)), zero if denominator is zero. Strong iff H and R have opposite signs, C>=0.5, and min(abs(H),abs(R))>=0.001. half mode scales R by 0.5 only on strong steps; baseline mode preserves the original left-associated expression exactly; half mode uses H+scaled_R and otherwise preserves R. Same +/-0.03 clamp and 20/s slew apply.','csv_columns':cancellation_fields,'rows_per_pre_step_interval':True}
        if args.reference_outline_04:
            ref_area_mm2=float(sum(float(section['area_mm2']) for section in reference_sections))
            ref_span_mm=float(max(float(s['span_interval_rescaled_mm'][1]) for s in reference_sections)-min(float(s['span_interval_rescaled_mm'][0]) for s in reference_sections))
            ref_max_chord_mm=float(max(float(s['chord_mm']) for s in reference_sections))
            ref_x_min_mm=float(min(min(map(float,s['x_model_interval_mm'])) for s in reference_sections))
            ref_x_max_mm=float(max(max(map(float,s['x_model_interval_mm'])) for s in reference_sections))
            ref_area_centroid_x_mm=float(sum(float(section['area_mm2'])*float(section['x_model_center_mm']) for section in reference_sections)/ref_area_mm2)
            ref_area_centroid_y_mm=float(sum(float(section['area_mm2'])*.5*sum(map(float,section['span_interval_rescaled_mm'])) for section in reference_sections)/ref_area_mm2)
            summary['wing_geometry'].update({'geometry_mode':'reference-outline-04','reference_outline_04_enabled':True,'reference_geometry_calibration':str(reference_calibration_path.relative_to(ROOT)),'reference_geometry_calibration_sha256':hashlib.sha256(reference_calibration_path.read_bytes()).hexdigest(),'rendered_mesh_obj':str(reference_obj_path.relative_to(ROOT)),'rendered_mesh_obj_sha256':hashlib.sha256(reference_obj_path.read_bytes()).hexdigest(),'requested_span_mm':ref_span_mm,'source_obj_span_mm':ref_span_mm,'span_scale_factor':1.0,'chord_scale_factor':None,'chord_unchanged':False,'reference_span_mm':ref_span_mm,'reference_max_chord_mm':ref_max_chord_mm,'reference_chord_envelope_x_mm':[ref_x_min_mm,ref_x_max_mm],'reference_area_m2':ref_area_mm2*1e-6,'reference_area_centroid_local_xy_mm':[ref_area_centroid_x_mm,ref_area_centroid_y_mm],'reference_Syy_mm4':float(sum(float(s['area_mm2'])*(.5*sum(map(float,s['span_interval_rescaled_mm'])))**2 for s in reference_sections)),'compiled_wing_masses_fixed_kg':compiled_wing_body_mass_kg})
            summary['aerodynamics']='Muijres et al. 2017 DOI 10.1242/jeb.163402; Sane-Dickinson translational polar on the exact 20 measured reference-outline-04 strips. OBJ and aero use the same 20 rectangular strip sections, including calibrated chord intervals, rescaled span edges, and area centroids. The 3.02 mm span is already in OBJ coordinates (mm converted to m) with unity mesh scale; no double scaling. Crot=1.55 rotational circulation term; right strip vectors reflected by diag(1,-1,-1); no body aero or weight compensation.'
        if args.log_force_vector:
            vectors=np.asarray([[float(r[f'total_aero_world_F{axis}_N']) for axis in 'xyz'] for r in read_rows])
            stamps=np.asarray([float(r['time_s']) for r in read_rows])
            first_cycle=(stamps>0)&(stamps<=1/FREQ)
            summary['total_aero_world_force_vector_log']={'csv_columns':['total_aero_world_Fx_N','total_aero_world_Fy_N','total_aero_world_Fz_N'],'mean_signed_world_force_N':vectors.mean(axis=0).tolist(),'integrated_world_impulse_Ns':(vectors.sum(axis=0)*DT).tolist(),'first_wingbeat_resultant_impulse_Ns':(vectors[first_cycle].sum(axis=0)*DT).tolist(),'first_wingbeat_duration_s':1/FREQ,'first_wingbeat_logged_intervals':int(first_cycle.sum()),'force_source':'sum of active wing strip translational and rotational forces in world coordinates; zero for wing-off'}
        if probe_start_i is not None:
            summary['matched_differential_probe']={'enabled':True,'checkpoint_requested_s':args.probe_start_s,'checkpoint_step':probe_start_i,'checkpoint_actual_s':probe_start_i*DT,'probe_delta_fraction':args.probe_delta,'baseline_source':'normal v08 controller steering_differential immediately before this step; deterministic full-prefix replay','baseline_behavior':'held constant after checkpoint as target; applied differential slews toward baseline + probe delta at 20 fraction/s and remains clipped to [-0.03,+0.03]','controller_priority':'probe override takes precedence over v08 steering feedback/feedforward mapping after checkpoint; pitch and altitude feedback continue unchanged','window_duration_s':args.duration_s-probe_start_i*DT,'branch_input_applied_after_checkpoint':True,'full_prefix_retained':True}
        (out/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
        print(name, 'rows',rows,'contact',first_contact,'z',zmin,zmax,'max wing error',maxerr,'gate',passed)

if __name__=='__main__': main()
