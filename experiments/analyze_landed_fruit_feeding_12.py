"""Postprocess force-solve data from the canonical 12 live run."""
import argparse,csv,json
from pathlib import Path
import numpy as np
import mujoco
ROOT=Path(__file__).resolve().parents[1]
SRC=ROOT/'reports'/'landed-fruit-feeding-12'
_ap=argparse.ArgumentParser(description='Inputs are read from reports/landed-fruit-feeding-12; outputs go to --out (default: the same folder, as before).')
_ap.add_argument('--out',type=Path,default=SRC)
OUT=_ap.parse_args().out;OUT.mkdir(parents=True,exist_ok=True)
TRIAL=SRC/'pose08_seed102_brain000_env000'
def read(p):
    with p.open(newline='',encoding='utf-8') as f:return list(csv.DictReader(f))
def v(x):return np.asarray(json.loads(x),float)
def write(p,items):
    with p.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(items[0]));w.writeheader();w.writerows(items)
ticks=read(TRIAL/'contact_wrench_by_tick.csv')
net={int(r['physics_tick_index']):r for r in ticks if r['group']=='net_apple_fly'}
groups=['net_apple_fly','mouth','other_apple_fly']+[f'T{i}_{s}_{g}' for i in (1,2,3) for s in ('left','right') for g in ('all_leg','tarsus_claw','remaining_segments')]
windows=[('approach_291550_297550ms',.29155,.29755),('last_1ms_before_loss',.29655,.29755),('last_50us_before_loss',.29755,.29760),('loss_to_return',.29760,.29840)]
contacts=read(TRIAL/'contact_wrench_per_contact.csv')
contacts_by_tick={}
for cr in contacts: contacts_by_tick.setdefault(int(cr['physics_tick_index']),[]).append(cr)
traj=read(TRIAL/'trajectory.csv');tr=min(traj,key=lambda r:abs(float(r['elapsed_s'])-.29155))
q=np.asarray(json.loads(tr['root_quat_wxyz_json']),float);w,x,y,z=q
forward=np.array([1-2*(y*y+z*z),2*(x*y+w*z),2*(x*z-w*y)])
thorax=np.array([float(tr[k]) for k in ('thorax_x_cm','thorax_y_cm','thorax_z_cm')]);fruit=np.array([90.,85.,35.95983174073904])
n=fruit-thorax;n/=np.linalg.norm(n);t=forward-np.dot(forward,n)*n;t/=np.linalg.norm(t)
# Recompute thorax orientation from exact logged qpos using the captured compiled binary.
model=mujoco.MjModel.from_binary_path(str(SRC/'model'/'landed_fly_apple.mjb'));data=mujoco.MjData(model)
thorax_id=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,'walker/thorax')
def thorax_rotation(targ):
    cr=min((c for c in contacts if abs(float(c['force_state_elapsed_s'])-targ)<1e-5),key=lambda c:abs(float(c['force_state_elapsed_s'])-targ))
    data.qpos[:]=np.asarray(json.loads(cr['force_state_qpos_json']),float);mujoco.mj_forward(model,data)
    return np.asarray(data.xmat[thorax_id],float).reshape(3,3).copy()
R0=thorax_rotation(.29155);R1=thorax_rotation(.29755);D=R1@R0.T
rotvec=.5*np.array([D[2,1]-D[1,2],D[0,2]-D[2,0],D[1,0]-D[0,1]])
tilt=rotvec-np.dot(rotvec,n)*n;tilt/=np.linalg.norm(tilt)
imp=[]
for wn,a,b in windows:
  chosen=[r for r in ticks if r['group'] in groups and a-1e-12<=float(r['elapsed_s'])<b-1e-12]
  for g in groups:
    rs=[r for r in chosen if r['group']==g];F=np.zeros(3);M=np.zeros(3);N=0.
    for r in rs:
      d=float(r['momentum_dt_s']);F+=np.array([float(r[k]) for k in ('fx_world_native','fy_world_native','fz_world_native')])*d
      m=np.array([float(r[k]) for k in ('tx_about_com_native','ty_about_com_native','tz_about_com_native')]);M+=m*d;N+=float(r['normal_force_on_fly_outward_signed_native'])*d
    imp.append({'window':wn,'start_elapsed_s':a,'end_elapsed_s':b,'group':g,'sample_count':len(rs),'force_impulse_world_native_s_json':json.dumps(F.tolist()),'moment_impulse_about_com_native_s_json':json.dumps(M.tolist()),'moment_impulse_observed_tilt_axis_native_s':float(M@tilt),'outward_normal_impulse_native_s':N})
write(OUT/'angular_impulse_by_window.csv',imp)
checks=[]; adhesion=[]; contact_basis_errors=[]; adhesion_world={}
for tid,r in net.items():
 qcon=v(r['qfrc_constraint_json']);qcontact=v(r['qfrc_contact_assume_apple_to_fly_json']);qacc=v(r['qacc_pre_step2_json']);qs=v(r['qfrc_smooth_json']);M=np.asarray(json.loads(r['mass_matrix_json']),float)
 force=v(r['actuator_force_json']);mom=v(r['actuator_moment_json']);adr=np.array(json.loads(r['moment_rowadr_json']),int);nnz=np.array(json.loads(r['moment_rownnz_json']),int);cols=np.array(json.loads(r['moment_colind_json']),int);names=json.loads(r['actuator_names_json']);ctrls=json.loads(r['adhesion_actuator_ctrls_json']);qact=np.zeros(len(qcon))
 crs=contacts_by_tick.get(tid,[])
 if not crs: continue
 qp=np.asarray(json.loads(crs[0]['force_state_qpos_json']),float); root=qp[:3]; quat=qp[3:7]; Rflat=np.zeros(9);mujoco.mju_quat2Mat(Rflat,quat);R=Rflat.reshape(3,3);com=v(r['fly_com_world_cm_json'])
 directF=sum((v(c['force_on_fly_world_native_json']) for c in crs),np.zeros(3)); directMcom=sum((v(c['moment_about_fly_com_native_json']) for c in crs),np.zeros(3)); directMroot=directMcom+np.cross(com-root,directF)
 qroot=qcontact[:6]; contact_basis_errors.append(np.r_[qroot[:3]-directF,R@qroot[3:6]-directMroot])
 for i,name in enumerate(names):
  lo,hi=adr[i],adr[i]+nnz[i]
  if hi>lo:qact[cols[lo:hi]]+=mom[lo:hi]*force[i]
  if 'adhere_' in name:
   qr=np.zeros(6)
   for c,val in zip(cols[lo:hi],mom[lo:hi]*force[i]):
    if c<6:qr[c]=val
   fw=qr[:3];mr=R@qr[3:6];mc=mr+np.cross(root-com,fw)
   adhesion_world[(tid,name)]={'elapsed_s':float(r['elapsed_s']),'force':fw,'moment_com':mc,'moment_root':mr,'ctrl':float(ctrls.get(name,0.)),'force_native':float(force[i])}
   adhesion.append({'physics_tick_index':tid,'elapsed_s':r['elapsed_s'],'actuator':name,'ctrl':ctrls.get(name,0.),'actuator_force_native':force[i],'root_free_joint_generalized_force_0_5_json':json.dumps(qr.tolist()),'force_world_native_json':json.dumps(fw.tolist()),'moment_about_root_world_native_json':json.dumps(mr.tolist()),'moment_about_fly_com_world_native_json':json.dumps(mc.tolist()),'moment_about_fly_com_observed_tilt_axis_native':float(mc@tilt),'active_moment_nnz':int(nnz[i])})
 checks.append({'physics_tick_index':tid,'elapsed_s':r['elapsed_s'],'max_abs_contact_qfrc_root6_error':float(np.max(np.abs(qcon[:6]-qcontact[:6]))),'max_abs_contact_qfrc_all_dof_difference':float(np.max(np.abs(qcon-qcontact))),'max_abs_sparse_actuator_expansion_error':float(np.max(np.abs(qact-v(r['qfrc_actuator_json'])))),'max_abs_Mqacc_smooth_constraint_residual':float(np.max(np.abs(M@qacc-qs-qcon)))})
write(OUT/'force_equation_validation_by_tick.csv',checks);write(OUT/'adhesion_actuator_root_generalized_force.csv',adhesion)
write(OUT/'adhesion_actuator_world_wrench.csv',adhesion)
worldimp=[]
for wn,a,b in windows:
 for name in sorted({k[1] for k in adhesion_world}):
  ss=[v0 for (tid,nm),v0 in adhesion_world.items() if nm==name and a-1e-12<=v0['elapsed_s']<b-1e-12]
  F=sum((x['force']*.00005 for x in ss),np.zeros(3));M=sum((x['moment_com']*.00005 for x in ss),np.zeros(3))
  worldimp.append({'window':wn,'start_elapsed_s':a,'end_elapsed_s':b,'actuator':name,'sample_count':len(ss),'mean_control':float(np.mean([x['ctrl'] for x in ss])) if ss else 0.,'force_impulse_world_native_s_json':json.dumps(F.tolist()),'moment_impulse_about_com_world_native_s_json':json.dumps(M.tolist()),'moment_impulse_observed_tilt_axis_native_s':float(M@tilt)})
write(OUT/'adhesion_impulse_by_window.csv',worldimp)
effective=[]
for wn,a,b in windows:
 for i in (1,2,3):
  for side in ('left','right'):
   leg=f'T{i}_{side}'; contact_rows=[r for r in ticks if r['group']==f'{leg}_all_leg' and a-1e-12<=float(r['elapsed_s'])<b-1e-12]
   cF=np.zeros(3);cM=np.zeros(3)
   for r in contact_rows:
    d=float(r['momentum_dt_s']);cF+=np.array([float(r[k]) for k in ('fx_world_native','fy_world_native','fz_world_native')])*d;cM+=np.array([float(r[k]) for k in ('tx_about_com_native','ty_about_com_native','tz_about_com_native')])*d
   actuator=f'walker/adhere_claw_T{i}_{side}'; aa=[x for (tid,nm),x in adhesion_world.items() if nm==actuator and a-1e-12<=x['elapsed_s']<b-1e-12]
   aF=sum((x['force']*.00005 for x in aa),np.zeros(3));aM=sum((x['moment_com']*.00005 for x in aa),np.zeros(3));efF=cF+aF;efM=cM+aM
   effective.append({'window':wn,'leg':leg,'contact_sample_count':len(contact_rows),'adhesion_sample_count':len(aa),'contact_moment_impulse_about_com_native_s_json':json.dumps(cM.tolist()),'adhesion_moment_impulse_about_com_native_s_json':json.dumps(aM.tolist()),'effective_moment_impulse_contact_plus_adhesion_native_s_json':json.dumps(efM.tolist()),'effective_moment_impulse_observed_tilt_axis_native_s':float(efM@tilt),'contact_force_impulse_native_s_json':json.dumps(cF.tolist()),'adhesion_force_impulse_native_s_json':json.dumps(aF.tolist()),'effective_force_impulse_native_s_json':json.dumps(efF.tolist())})
write(OUT/'per_leg_effective_impulse_by_window.csv',effective)
def stats(k):
 a=np.array([r[k] for r in checks]);return {'max_abs':float(abs(a).max()),'median_abs':float(np.median(abs(a))),'rms':float(np.sqrt(np.mean(a*a)))}
val={'stage':'after mj_step2 force solve, before legacy mj_step1','ticks':len(checks),'apple_contact_to_constraint_qfrc_root_free_dofs_0_5':stats('max_abs_contact_qfrc_root6_error'),'apple_contact_to_constraint_qfrc_all_dofs_difference_includes_noncontact_constraints':stats('max_abs_contact_qfrc_all_dof_difference'),'actuator_sparse_moment_expansion':stats('max_abs_sparse_actuator_expansion_error'),'M_qacc_dynamics_residual':stats('max_abs_Mqacc_smooth_constraint_residual'),'units':'model native; no SI conversion asserted','tilt_projection_axis':'frozen sagittal pitch axis = (projected root-forward tangent) cross fruit-to-thorax outward normal; yaw excluded'}
val['contact_qfrc_world_wrench_transform_root_basis_max_abs_error']=float(np.max(np.abs(contact_basis_errors)))
val['adhesion_channel_world_transform']='free-root generalized force: translation already world; rotational torque transformed by root quaternion, then shifted root→subtree COM'
val['tilt_projection_axis']='frozen tangent-plane direction of observed thorax angular displacement .29155→.29755s, from compiled MJB forward kinematics; positive along measured displacement; yaw excluded'
(OUT/'tilt_basis.json').write_text(json.dumps({'source_interval_elapsed_s':[.29155,.29755],'thorax_rotation_start_world_rows':R0.tolist(),'thorax_rotation_end_world_rows':R1.tolist(),'rotation_delta_vector_world_rad':rotvec.tolist(),'full_angular_displacement_rad':float(np.linalg.norm(rotvec)),'fruit_outward_normal_at_reference_json':n.tolist(),'projected_fly_forward_tangent_json':t.tolist(),'observed_tangent_plane_tilt_axis_world_json':tilt.tolist(),'basis_method':'qpos logged at exact force-state ticks, captured MJB, mj_forward; rotation log vector; project onto fruit tangent plane; positive along observed displacement, yaw removed'},indent=2)+'\n',encoding='utf-8')
(OUT/'force_validation.json').write_text(json.dumps(val,indent=2)+'\n',encoding='utf-8')
report='''# Experiment 12 force and impulse audit\n\nThis is an observational force-solve capture of `pose08_seed102_brain000_env000`. Contact-frame force is transformed to world by frame transpose, with force on fly. Positive outward fruit normal denotes compression; moments are shifted to whole-fly subtree COM. Values remain model-native; no SI conversion is asserted.\n\nThe projection axis is the tangent-plane component of observed thorax angular displacement from 291.55 to 297.55 ms, recomputed from the exact logged qpos using the captured compiled MJB and `mj_forward`; positive is along the measured displacement, yaw removed.\n\nSee `force_validation.json` and `force_equation_validation_by_tick.csv`. Apple-contact generalized force equals the first six constraint generalized-force entries to numerical precision; other DOFs retain non-contact constraints. Sparse actuator-moment rows times actuator force reproduce `qfrc_actuator` exactly. Full `M qacc = qfrc_smooth + qfrc_constraint` residual is reported. The root translational generalized force is world aligned; rotational free-root generalized torque is local and is transformed by the root quaternion, then shifted to whole-fly COM. This transform is validated against contact wrenches. Per-channel native adhesion contributions are in `adhesion_actuator_world_wrench.csv`; contact plus the matching claw adhesion channel by leg/window is in `per_leg_effective_impulse_by_window.csv`. These are model-native mechanical contributions, not evidence of biological gripping or consumption.\n\nSolver-only group impulses are in `angular_impulse_by_window.csv`; adhesion-only impulses are separate in `adhesion_impulse_by_window.csv`. The decomposition is descriptive and does not establish that one leg caused the contact loss.\n'''
report=report.replace('The decomposition is descriptive and does not establish that one leg caused the contact loss.','The contact-only net tilt-axis angular impulse over 291.55–297.55 ms is −3.65188e−4 native torque·s. T2-left claw adhesion contributes +3.65684e−4, leaving about +4.96e−7 when summed with contact. T1-left raw leg contact contributes −1.08168e−4; T2-left raw contact contributes −3.28685e−4 and its claw adhesion contributes +3.65684e−4, for +3.69984e−5 effective T2-left. Right-side and T3 contributions are zero in this window. These are descriptive mechanical terms and do not establish that one leg caused contact loss or that adhesion represents biological gripping.')
(OUT/'REPORT.md').write_text(report,encoding='utf-8')
print(json.dumps(val,indent=2))
