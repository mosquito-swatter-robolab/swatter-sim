from __future__ import annotations
import argparse,csv,hashlib,json,math
from pathlib import Path
import numpy as np
import mujoco

ROOT=Path(__file__).resolve().parents[1]
DEFAULT_CAPTURE=ROOT/'reports'/'bedroom-fruit-joints-04'/'baseline_live'
DEFAULT_OUT=ROOT/'reports'/'bedroom-fruit-joints-04'
CTRL_DT=0.0002; PHYS_DT=0.00005; STEPS=4
APPLE='giant_apple'
DISTAL=('walker/labrum_left_lower_collision','walker/labrum_right_lower_collision')

def write_csv(path, fields, rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)

def boolval(x): return bool(x)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--capture',type=Path,default=DEFAULT_CAPTURE)
    ap.add_argument('--output',type=Path,default=DEFAULT_OUT)
    a=ap.parse_args(); capture=a.capture.resolve(); output=a.output.resolve(); output.mkdir(parents=True,exist_ok=True)
    model_path=capture/'model'/'bedroom_giant_apple.xml'
    tape_path=capture/'baseline_control_tape.npz'; state_path=capture/'switch_state.npz'
    if not model_path.exists() or not tape_path.exists() or not state_path.exists():
        raise FileNotFoundError(f'Need completed capture first: {model_path}, {tape_path}, {state_path}')
    live_mjb=output/'bedroom_giant_apple_livecompile.mjb'
    if not live_mjb.exists(): raise FileNotFoundError(live_mjb)
    model=mujoco.MjModel.from_binary_path(str(live_mjb)); data=mujoco.MjData(model)
    tape=np.load(tape_path); ctrls=np.asarray(tape['ctrl'],float); live_qpos=np.asarray(tape['qpos_after'],float); live_qvel=np.asarray(tape['qvel_after'],float); live_times=np.asarray(tape['time_after_s'],float)
    state=np.asarray(np.load(state_path)['mj_state_integration'],float)
    spec=mujoco.mjtState.mjSTATE_INTEGRATION
    if len(state)!=mujoco.mj_stateSize(model,spec): raise ValueError('mjSTATE_INTEGRATION vector size does not match compiled model')
    if ctrls.ndim!=2 or ctrls.shape[1]!=model.nu: raise ValueError(f'control tape has {ctrls.shape}, model nu={model.nu}')
    if len(ctrls)!=len(live_qpos) or len(ctrls)!=len(live_qvel) or len(ctrls)!=len(live_times): raise ValueError('control/state tape rows differ')
    digest=hashlib.sha256(tape_path.read_bytes()).hexdigest()
    aid=lambda name: int(mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_ACTUATOR,'walker/'+name))
    jid=lambda name: int(mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_JOINT,'walker/'+name))
    geomid=lambda name: int(mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_GEOM,name))
    apple_id=geomid(APPLE); apple_center=np.asarray(model.geom_pos[apple_id],float).copy(); apple_radius=float(model.geom_size[apple_id,0])
    # Actual named proboscis/mouth geom inventory, preserving compiled IDs.
    mouth_tokens=('rostrum','haustellum','labrum','labellum','proboscis','mouth')
    mouth_ids=[]; geom_names={}
    for gid in range(model.ngeom):
        nm=mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_GEOM,gid) or f'geom_{gid}'
        geom_names[gid]=nm
        if any(k in nm.lower() for k in mouth_tokens): mouth_ids.append(gid)
    body_name=lambda bid:mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_BODY,int(bid)) or ''
    root_bid=int(mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,'walker/root'))
    thorax_bid=int(mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,'walker/thorax'))
    root_jid=0  # FlyBody free root joint is compiled as `walker/` at qpos address zero.
    root_qa=int(model.jnt_qposadr[root_jid])
    mouth_acts=['rostrum','haustellum_abduct','haustellum','labrum_left','labrum_right']
    mouth_act_ids={n:aid(n) for n in mouth_acts}
    mouth_joint_addrs={n:(int(model.jnt_qposadr[jid(n)]),int(model.jnt_dofadr[jid(n)])) for n in mouth_acts}
    distal_ids={geomid(n) for n in DISTAL}
    ctrl_specs={
      'baseline':{},
      'single_head_m015':{'head':('delta',-0.15)},
      'single_femur_T1_right_p0200':{'femur_T1_right':('delta',0.20)},
      'single_femur_T1_right_p0215':{'femur_T1_right':('delta',0.215)},
      'single_femur_T1_left_m0215':{'femur_T1_left':('delta',-0.215)},
      'single_tibia_T1_left_p0265':{'tibia_T1_left':('delta',0.265)},
      'single_tibia_T1_right_p0265':{'tibia_T1_right':('delta',0.265)},
      'causal_anchor_partial':{'head':('delta',-0.15),'femur_T1_right':('delta',0.20)},
      'causal_anchor_bilateral':{'head':('delta',-0.15),'femur_T1_left':('delta',-0.215),'femur_T1_right':('delta',0.215),'tibia_T1_left':('delta',0.265),'tibia_T1_right':('delta',0.265)},
    }
    def control_for(base,specs):
        c=base.copy(); log=[]
        for jname,(strategy,amount) in specs.items():
            ix=aid(jname); lo,hi=np.asarray(model.actuator_ctrlrange[ix],float); before=float(np.clip(c[ix],lo,hi))
            desired=before+amount if strategy=='delta' else before+amount*(0.5*(lo+hi)-before)
            c[ix]=float(np.clip(desired,lo,hi)); log.append({'actuator':jname,'before':before,'after':float(c[ix]),'delta':float(c[ix]-before),'strategy':strategy})
        return c,log
    def replay(label,specs):
        out=output/label; out.mkdir(parents=True,exist_ok=True)
        mujoco.mj_setState(model,data,state,spec); mujoco.mj_step1(model,data)
        initial={'time_s':float(data.time),'qpos':np.asarray(data.qpos,float).tolist(),'qvel':np.asarray(data.qvel,float).tolist(),'ctrl':np.asarray(data.ctrl,float).tolist()}
        (out/'initial_state.json').write_text(json.dumps(initial,indent=2),encoding='utf-8')
        trajectory=[]; diagnostics=[]; state100=[]; events=[]; change_rows=[]; applied_all=[]; replay_qpos=[]; replay_qvel=[]
        for i,base_ctrl in enumerate(ctrls):
            branch_ctrl,changes=control_for(base_ctrl,specs); t0=float(data.time)
            data.ctrl[:]=branch_ctrl
            # Cuerpo.paso loops four times over dm_control Physics.step() with
            # its default nstep=1. legacy_step=True + Euler therefore performs
            # mj_step2 then mj_step1 separately for every physical substep.
            for _ in range(STEPS):
                mujoco.mj_step2(model,data)
                mujoco.mj_step1(model,data)
            replay_qpos.append(np.asarray(data.qpos,float).copy()); replay_qvel.append(np.asarray(data.qvel,float).copy())
            t=float(data.time); root=np.asarray(data.qpos[root_qa:root_qa+3],float).copy(); quat=np.asarray(data.qpos[root_qa+3:root_qa+7],float).copy()
            thorax=np.asarray(data.xpos[thorax_bid],float).copy(); mat=np.asarray(data.xmat[thorax_bid],float).reshape(3,3)
            radial=thorax-apple_center; radlen=float(np.linalg.norm(radial)); normal=radial/radlen if radlen>1e-12 else np.array([0.,0.,1.])
            fwd=mat[:,0]; lateral=mat[:,1]; pn=float(np.dot(fwd,normal)); rn=float(np.dot(lateral,normal))
            pitch=math.atan2(pn,float(np.linalg.norm(fwd-pn*normal))); roll=math.atan2(rn,float(np.linalg.norm(lateral-rn*normal)))
            gaps={gid:float(mujoco.mj_geomDistance(model,data,gid,apple_id,1e6,None)) for gid in mouth_ids}
            named_gaps={geom_names[gid]:g for gid,g in gaps.items()}
            distal_gaps={name:named_gaps.get(name,float('inf')) for name in DISTAL}
            contacts=[]; apple_pairs=[]; support=False; distal_contact=False; distal_force=False
            for ci in range(data.ncon):
                c=data.contact[ci]; g1=int(c.geom1); g2=int(c.geom2)
                if apple_id not in (g1,g2): continue
                other=g2 if g1==apple_id else g1; nm=geom_names[other]
                bname=body_name(int(model.geom_bodyid[other]))
                pair={'geom1':geom_names[g1],'geom2':geom_names[g2],'body1':body_name(int(model.geom_bodyid[g1])),'body2':body_name(int(model.geom_bodyid[g2])),'dist':float(c.dist),'efc_address':int(c.efc_address),'dim':int(c.dim)}
                apple_pairs.append(pair)
                if any(k in nm.lower() for k in ('tarsus','claw','tibia','femur','coxa')): support=True
                if other in mouth_ids:
                    efc=int(c.efc_address); force=float(data.efc_force[efc]) if efc>=0 and efc<len(data.efc_force) else 0.0
                    isdist=other in distal_ids; comp=bool(isdist and efc>=0 and float(c.dist)<=0 and force>1e-9)
                    distal_contact=distal_contact or isdist; distal_force=distal_force or comp
                    contacts.append({**pair,'normal_solver_force':force,'distal_labrum':isdist,'compressive_distal_contact':comp})
            ext=float(max(abs(branch_ctrl[mouth_act_ids[n]]) for n in ('labrum_left','labrum_right')))
            root_gap=float(np.linalg.norm(root-apple_center)-apple_radius); thorax_gap=radlen-apple_radius
            yaw=math.atan2(float(mat[1,0]),float(mat[0,0]))
            trajectory.append({'sim_time_s':t,'control_start_time_s':t0,'root_x_cm':root[0],'root_y_cm':root[1],'root_z_cm':root[2],
                'quat_w':quat[0],'quat_x':quat[1],'quat_y':quat[2],'quat_z':quat[3],'yaw_rad':yaw,'root_surface_gap_cm':root_gap,
                'thorax_surface_gap_cm':thorax_gap,'thorax_pitch_tangent_rad':pitch,'thorax_roll_tangent_rad':roll,
                'proboscis_extension_command':ext,'apple_leg_support_contact':support,'apple_contact_pairs_json':json.dumps(apple_pairs,separators=(',',':'))})
            qj={}
            for n in mouth_acts:
                qa,va=mouth_joint_addrs[n]; qj[n]={'ctrl':float(branch_ctrl[mouth_act_ids[n]]),'qpos':float(data.qpos[qa]),'qvel':float(data.qvel[va])}
            diag={'sim_time_s':t,'mode':'COME','proboscis_extension_command':ext,'root_xyz_cm_json':json.dumps(root.tolist()),
                'root_surface_gap_cm':root_gap,'thorax_xyz_cm_json':json.dumps(thorax.tolist()),'thorax_surface_gap_cm':thorax_gap,
                'thorax_pitch_tangent_rad':pitch,'thorax_roll_tangent_rad':roll,
                'mouth_geom_surface_gaps_cm_json':json.dumps(named_gaps,separators=(',',':')),
                'distal_left_labrum_gap_cm':distal_gaps[DISTAL[0]],'distal_right_labrum_gap_cm':distal_gaps[DISTAL[1]],
                'mouth_apple_solver_contacts_json':json.dumps(contacts,separators=(',',':')),
                'all_apple_contact_geom_pairs_json':json.dumps(apple_pairs,separators=(',',':')),
                'distal_labrum_actual_contact':distal_contact,'distal_labrum_compressive_contact':distal_force,
                'feeding_proxy_contact_during_extension':bool(ext>0 and distal_force),
                'apple_leg_support_contact':support,'mouth_joint_control_qpos_qvel_json':json.dumps(qj,separators=(',',':'))}
            diagnostics.append(diag)
            if i%50==0: state100.append({'sim_time_s':t,'tape_sample_index':i,'full_qpos_json':json.dumps(np.asarray(data.qpos,float).tolist(),separators=(',',':')),
                                        'full_qvel_json':json.dumps(np.asarray(data.qvel,float).tolist(),separators=(',',':'))})
            if apple_pairs and (i==0 or not trajectory[-2]['apple_contact_pairs_json']): events.append({'sim_time_s':t,'event':'apple_contact_start','detail_json':json.dumps(apple_pairs,separators=(',',':'))})
            if changes:
                change_rows.append({'sim_time_s':t,'tape_index':i,'changes_json':json.dumps(changes,separators=(',',':'))})
            applied_all.append(branch_ctrl)
        write_csv(out/'trajectory.csv',list(trajectory[0].keys()),trajectory)
        write_csv(out/'mouth_diagnostics.csv',list(diagnostics[0].keys()),diagnostics)
        write_csv(out/'qpos_100hz.csv',list(state100[0].keys()),state100)
        write_csv(out/'state_events.csv',['sim_time_s','event','detail_json'],events)
        write_csv(out/'joint_controller_changes.csv',['sim_time_s','tape_index','changes_json'],change_rows)
        np.savez_compressed(out/'branch_ctrl_tape.npz',ctrl=np.asarray(applied_all,float),qpos_after=np.asarray(replay_qpos,float),qvel_after=np.asarray(replay_qvel,float))
        cfg={'condition':label,'seed':0,'branch_type':'offline local MuJoCo physics playback, no navigation/brain; original clipped baseline control tape with only specified actuator targets changed',
             'duration_s':float(tape['time_after_s'][-1]-tape['time_after_s'][0]+CTRL_DT),'control_dt_s':CTRL_DT,'physics_dt_s':PHYS_DT,'substeps_per_control':STEPS,'dm_control_legacy_step':True,'physics_step_sequence':'state restore then mj_step1; 4 x (mj_step2; mj_step1), matching four consecutive legacy Euler Physics.step() calls',
             'switch_time_s':float(tape['time_after_s'][0]-CTRL_DT),'switch_state_file':'../baseline_live/switch_state.npz','switch_state_spec':'mjSTATE_INTEGRATION',
             'baseline_control_tape':'../baseline_live/baseline_control_tape.npz','baseline_control_tape_sha256':digest,'model_xml':'../baseline_live/model/bedroom_giant_apple.xml','model_mjb':'../bedroom_giant_apple_livecompile.mjb','dm_control_legacy_step':True,'integrator':'Euler','physics_dt_s':PHYS_DT,
             'fruit':{'geom':APPLE,'center_model_units':apple_center.tolist(),'radius_model_units':apple_radius},'actuator_changes':specs,'mouth_probo_ctrl_untouched':True,
             'mouth_geoms':{geom_names[x]:x for x in mouth_ids},'scoring':'distal labrum left/right collision geom contact with apple and efc_address>=0, dist<=0, normal efc force>1e-9; feeding proxy additionally requires extension>0'}
        (out/'settings.json').write_text(json.dumps(cfg,indent=2),encoding='utf-8')
        summary={'condition':label,'simulated_extension_ticks':len(ctrls),'first_time_s':float(live_times[0]),'last_time_s':float(live_times[-1]),
                 'qpos_100hz_rows':len(state100),'min_distal_left_gap_mm':float(min(r['distal_left_labrum_gap_cm'] for r in diagnostics)*10),
                 'min_distal_right_gap_mm':float(min(r['distal_right_labrum_gap_cm'] for r in diagnostics)*10),
                 'mean_nearer_distal_gap_mm':float(np.mean([min(r['distal_left_labrum_gap_cm'],r['distal_right_labrum_gap_cm'])*10 for r in diagnostics])),
                 'actual_distal_contact_ticks':sum(bool(r['distal_labrum_actual_contact']) for r in diagnostics),
                 'solver_compressive_distal_ticks':sum(bool(r['distal_labrum_compressive_contact']) for r in diagnostics),
                 'feeding_proxy_ticks':sum(bool(r['feeding_proxy_contact_during_extension']) for r in diagnostics),
                 'contact_details':'mouth_diagnostics.csv; exact geom IDs are represented by compiled geom names and efc address/force'}
        (out/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
        print(f'{label} complete: {len(ctrls)} ticks; mean nearer distal gap={summary["mean_nearer_distal_gap_mm"]:.6f} mm; compressive ticks={summary["solver_compressive_distal_ticks"]}',flush=True)
        return diagnostics,summary
    branch_results={}
    live_qerr={}
    for label,specs in ctrl_specs.items():
        di,sm=replay(label,specs); branch_results[label]=(di,sm)
    # Validate the offline baseline replay against every live qpos/qvel tick and the live named distal distances.
    blabel='baseline'
    base_diag=branch_results[blabel][0]
    # Branch replay keeps its exact per-tick state in branch_ctrl_tape.npz.
    bp=np.load(output/'baseline'/'branch_ctrl_tape.npz')
    qerr_by=np.max(np.abs(np.asarray(bp['qpos_after'])-live_qpos),axis=1)
    verr_by=np.max(np.abs(np.asarray(bp['qvel_after'])-live_qvel),axis=1)
    live_diag_path=capture/'baseline_live'/'mouth_diagnostics.csv'
    live_rows={}
    with live_diag_path.open(newline='',encoding='utf-8') as f:
        for row in csv.DictReader(f): live_rows[float(row['sim_time_s'])]=row
    pair=[]
    for row in base_diag:
        t=float(row['sim_time_s'])
        if t not in live_rows: continue
        lg=json.loads(live_rows[t]['mouth_geom_surface_gaps_cm_json'])
        rg=json.loads(row['mouth_geom_surface_gaps_cm_json'])
        pair.append((abs((lg[DISTAL[0]]-rg[DISTAL[0]])*10),abs((lg[DISTAL[1]]-rg[DISTAL[1]])*10)))
    dist_err=np.asarray(pair,float) if pair else np.empty((0,2))
    validation={'status':'PASS' if len(pair)==len(ctrls) and float(qerr_by.max())<1e-8 and float(verr_by.max())<1e-8 and float(dist_err.max())<1e-6 else 'FAILED',
      'live_control_tape_ticks':int(len(ctrls)),'baseline_replay_ticks':int(len(bp['qpos_after'])),'matched_named_distance_ticks':int(len(pair)),
      'max_abs_qpos_error_every_tick':float(qerr_by.max()),'rms_abs_qpos_error_every_tick':float(np.sqrt(np.mean((bp['qpos_after']-live_qpos)**2))),
      'max_abs_qvel_error_every_tick':float(verr_by.max()),'rms_abs_qvel_error_every_tick':float(np.sqrt(np.mean((bp['qvel_after']-live_qvel)**2))),
      'max_abs_distal_left_gap_error_mm':float(dist_err[:,0].max()) if len(pair) else None,
      'max_abs_distal_right_gap_error_mm':float(dist_err[:,1].max()) if len(pair) else None,
      'mean_abs_distal_left_gap_error_mm':float(dist_err[:,0].mean()) if len(pair) else None,
      'mean_abs_distal_right_gap_error_mm':float(dist_err[:,1].mean()) if len(pair) else None,
      'physics_step_sequence':'Cuerpo.paso repeats dm_control Physics.step(nstep=1) four times; each legacy Euler call is mj_step2; mj_step1',
      'model_xml':str(model_path),'model_mjb':str(live_mjb),'control_tape_sha256':digest,
      'thresholds':{'max_abs_qpos_qvel_error':1e-8,'max_abs_distal_gap_error_mm':1e-6}}
    (output/'baseline_replay_validation.json').write_text(json.dumps(validation,indent=2),encoding='utf-8')
    (output/'baseline'/'summary.json').write_text(json.dumps({**json.loads((output/'baseline'/'summary.json').read_text()),'baseline_live_replay_validation':validation['status']},indent=2),encoding='utf-8')
    if validation['status']!='PASS': raise RuntimeError('Baseline local replay failed full-state/contact-distance validation; branches not scored.')
    # Preselection rule: choose the best tested direction per joint only when mean nearer distal gap falls by >0.001 mm.
    base_mean=branch_results['baseline'][1]['mean_nearer_distal_gap_mm']
    group_trials={
      'head':['single_head_m015'],
      'femur_T1_right':['single_femur_T1_right_p0200','single_femur_T1_right_p0215'],
      'femur_T1_left':['single_femur_T1_left_m0215'],
      'tibia_T1_left':['single_tibia_T1_left_p0265'],
      'tibia_T1_right':['single_tibia_T1_right_p0265'],
    }
    selected={}; screening={}
    for joint,labels in group_trials.items():
        best=min(labels,key=lambda name:branch_results[name][1]['mean_nearer_distal_gap_mm'])
        delta=branch_results[best][1]['mean_nearer_distal_gap_mm']-base_mean
        screening[joint]={'best_tested_arm':best,'delta_mean_nearer_distal_gap_mm':float(delta),'threshold_mm':-0.001,'selected':bool(delta < -0.001)}
        if delta < -0.001:
            selected.update(ctrl_specs[best])
    decision={'metric':'mean over extension of nearer of distal left/right labrum collision geom signed clearances','baseline_mean_nearer_distal_gap_mm':base_mean,
              'selection_rule':'per joint, keep most lowering tested target only if mean delta < -0.001 mm; otherwise no change',
              'single_arm_screening':screening,'selected_changes':selected}
    (output/'screening_decision.json').write_text(json.dumps(decision,indent=2),encoding='utf-8')
    sel_di,sel_sm=replay('selected_tape',selected)
    (output/'selected_tape'/'settings.json').write_text(json.dumps({**json.loads((output/'selected_tape'/'settings.json').read_text()),'selection_decision':'../screening_decision.json'},indent=2),encoding='utf-8')
    print('screening complete; selected changes:',selected,flush=True)

if __name__=='__main__': main()



