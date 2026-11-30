"""Paired physical trials. Controller algorithms remain isolated from scoring."""
from pathlib import Path
import os, sys, json, time, math, hashlib, argparse, importlib.util, traceback, copy, gc
from types import SimpleNamespace
EXP=Path(__file__).resolve().parent;ROOT=Path(os.environ.get('IBFM_ROOT',str(EXP.parent)))
C=EXP/'controller';REPO=ROOT/'repo/ibfm';TASK=REPO/'tasks/carry_box'
sys.path[:0]=[str(C),str(REPO/'tasks/common/code_overlay'),str(REPO)]
import numpy as np
import torch
import mujoco
from environment import DualCarryEnv,FrozenDualPolicy
from base202_recovery import Coordinator
from humanoidverse.carry_phased_reward_inference import _masked_object_observation

class BenchmarkEnv(DualCarryEnv):
    def contacts(self):
        contact=super().contacts()
        if self.config.get('official_contact_flags'):
            # Original sensor reports any MuJoCo contact; Revo2 descendants
            # belong to the corresponding wrist's hand, unlike the old single capsule.
            flags=np.zeros((2,2),dtype=bool)
            for pair in contact['pairs']:
                i,h=pair['robot_index'],pair['hand_index']
                if i is not None and h is not None:flags[i,h]=True
            contact['hand_contact']=flags.tolist()
        return contact

def load_official():
    for k,v in json.loads((EXP/'official_environment.json').read_text()).items():os.environ[k]=v
    spec=importlib.util.spec_from_file_location('paired_official',TASK/'z_aware_height_banded_sim2sim.py')
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    stack=mod._load_controller_stack(mod._load_rolling_guard());mod._install_height_banded_controller(stack)
    def adapt_geometry_name(function):
        if hasattr(function,'__globals__'):
            function.__globals__['BOX_GEOM_NAME']='shared_box_geom'
            for cell in function.__closure__ or ():
                if hasattr(cell.cell_contents,'__globals__'):adapt_geometry_name(cell.cell_contents)
    adapt_geometry_name(stack._controller_metrics)
    return stack

class IndependentOfficial:
    def __init__(self,e,p,stack,case):
        self.e=e;self.p=p;self.stack=stack;self.goal=np.array(case['target_box_m'])
        os.environ['UFO_Z3D_INITIAL_BOX_Z']=str(case['initial_box_m'][2])
        os.environ['UFO_Z3D_TARGET_BOX_Z']=str(self.goal[2])
        os.environ['UFO_Z3D_TARGET_X']=str(self.goal[0]);os.environ['UFO_Z3D_TARGET_Y']=str(self.goal[1])
        self.args=SimpleNamespace(**json.loads((EXP/'official_arguments.json').read_text()))
        self.args.latent_dir=TASK/'latents';self.args.get_up_latent=TASK/'latents/z_get_up_reward.pkl'
        self.args.device='cuda';self.args.initial_box_center_height=case['initial_box_m'][2]
        self.args.box_size=e.config['box_size_m'];self.args.box_mass=e.config['box_mass_kg']
        self.controllers=[stack.PhaseController(copy.deepcopy(self.args),dt=.02) for _ in range(2)]
        self.z={n:stack._load_latent(TASK/'latents','z_'+n,p.device)
                for n in ('approach','lift','transport','align','lower','place')}
        self.z['get_up']=stack._load_get_up_latent(self.args.get_up_latent,p.device)
        self.z['turn']=stack._load_latent_bank(TASK/'latents','z_turn',p.device)
        self.z['transport_turn']=stack._load_latent_bank(TASK/'latents','z_transport_turn',p.device)
        self.modes=['approach','approach'];self.events=[];self.last_phases=['approach','approach']

    def metrics(self,i):
        e=self.e;r=e.robots[i]
        return self.stack._controller_metrics(e.model,e.data,base_body_id=r.base,
            box_body_id=e.box_body,box_qpos_address=e.box_qpos,
            contact=np.asarray(e.contacts()['hand_contact'][i],dtype=float),goal=self.goal,
            ground_height=self.goal[2],lift_height=.35,
            push_standoff_distance=self.args.push_standoff_distance)

    def decide_one(self,i,obs):
        e=self.e;r=e.robots[i];box=e.data.qpos[e.box_qpos:e.box_qpos+3]
        return self.controllers[i].latent(self.p.model,obs,self.metrics(i),
            base_rotation=e.data.xmat[r.base].reshape(3,3),
            box_direction=box[:2]-e.data.xpos[r.base,:2],goal_direction=self.goal[:2]-box[:2],z=self.z)

    @torch.inference_mode()
    def action(self):
        obs=self.e.observations();outputs=[];zs=[]
        for i in range(2):
            o,z,mode=self.decide_one(i,{k:v[i:i+1] for k,v in obs.items()})
            outputs.append(o);zs.append(z);self.modes[i]=mode
        batch={k:torch.cat([o[k] for o in outputs]) for k in outputs[0]}
        self.p.set_latents(torch.cat(zs))
        return self.p.act(batch)

    def after(self):
        for i,c in enumerate(self.controllers):
            c.update(self.metrics(i),goal_height=float(self.goal[2]))
            if c.phase!=self.last_phases[i]:
                self.events.append(dict(time_s=float(self.e.data.time),robot=i,
                    old=self.last_phases[i],new=c.phase))
                self.last_phases[i]=c.phase

class Success(Exception):pass
class Monitor:
    def __init__(self,e,goal):
        self.e=e;self.goal=np.array(goal);self.last_step=0;self.consecutive=0;self.max_consecutive=0
        self.min_error=float('inf');self.success_time=None
    def check(self,e=None):
        e=self.e if e is None else e
        step=round(float(e.data.time)/e.model.opt.timestep)
        if step<=self.last_step:return
        assert step==self.last_step+1,(step,self.last_step)
        self.last_step=step
        error=float(np.linalg.norm(e.data.qpos[e.box_qpos:e.box_qpos+3]-self.goal))
        self.min_error=min(self.min_error,error)
        self.consecutive=self.consecutive+1 if error<.20 else 0
        self.max_consecutive=max(self.max_consecutive,self.consecutive)
        if self.consecutive>=100 and self.success_time is None:
            self.success_time=float(e.data.time)

def physics_digest(e):
    m=e.model
    keys=('body_mass','body_inertia','geom_size','geom_pos','geom_quat','geom_friction',
          'geom_contype','geom_conaffinity','geom_solref','geom_solimp','jnt_range',
          'dof_armature','dof_frictionloss','actuator_gear','eq_data')
    h=hashlib.sha256()
    for k in keys:h.update(k.encode());h.update(np.asarray(getattr(m,k)).tobytes())
    h.update(e.data.qpos.tobytes());h.update(e.data.qvel.tobytes());h.update(m.opt.gravity.tobytes())
    return h.hexdigest()

def make_env(case,method,device='cuda'):
    cfg=json.loads((EXP/'base_config.json').read_text());b=case['initial_box_m'];g=case['target_box_m']
    cfg.update(robot_positions_m=case['robot_positions_m'],robot_yaws_rad=[0.,np.pi],
        box_position_m=b,object_target_m=g,goal_xy_m=g[:2],initial_box_center_z=b[2],
        target_box_center_z=g[2],target_support_top_z=g[2]-cfg['box_size_m'][2]/2,
        carry_height_m=max(.65,b[2]+.06,g[2]+.06))
    if method=='independent':
        cfg.update(grasp_reference_offset=0.,canonical_box_symmetry=False,
                   cooperative_support=False,palm_point_observation=False,palm_contact_observation=False,
                   official_contact_flags=True)
    e=BenchmarkEnv(cfg,device=device)
    for r,yaw in zip(e.robots,case['robot_initial_yaws_rad']):
        e.data.qpos[r.root_qpos+3:r.root_qpos+7]=[math.cos(yaw/2),0,0,math.sin(yaw/2)]
    if 'initial_qpos' in case:
        initial=np.asarray(case['initial_qpos'],dtype=float)
        assert initial.shape==e.data.qpos.shape and np.isfinite(initial).all()
        e.data.qpos[:]=initial;e.data.qvel[:]=0.
    e.forward()
    return e

def ours_action(e,p,c,stand):
    update=e.coordinate(c)
    if update:
        p.set_latents(update['latents'])
        if any(r.get('no_feasible_candidates') for r in c.last_reward.get('rewards',[])):
            c.failure_reason='no_feasible_axial_candidates';c._change('failed',e.data.time)
    obs=e.observations()
    if c.stage=='release' and c.placement.unloaded_withdrawal:
        obs=_masked_object_observation(obs)
    if c.stage in ('approach','reapproach'):
        masked=_masked_object_observation(obs)
        rows=torch.as_tensor([m=='approach' for m in c.pickup.modes],device=p.device)[:,None]
        obs={k:torch.where(rows,masked[k],v) for k,v in obs.items()}
    if c.stage in ('settle','recover','failed','complete') or c.hold_for_floor:
        p.set_latents(stand);obs=_masked_object_observation(obs)
    return p.act(obs)

def run_case(case,method,p,stack,outdir,horizon=60.):
    out=outdir/(case['id']+'_'+method);out.mkdir(exist_ok=True)
    if (out/'result.json').exists():return json.loads((out/'result.json').read_text())
    np.random.seed((case['seed']+case['index']) % (2**32));torch.manual_seed(case['seed']+case['index'])
    start=time.perf_counter();e=make_env(case,method);digest=physics_digest(e)
    (out/'config.json').write_text(json.dumps(e.config,indent=2))
    (out/'case.json').write_text(json.dumps(case,indent=2))
    # Meshes are 348 MB and identical for all trials. Store them once; the
    # only model parameters varying by case are support positions and initial poses.
    common=EXP/'shared_model.mjb'
    assert common.exists(),'Prepare the common model before starting workers'
    if not (out/'model.mjb').exists():os.link(common,out/'model.mjb')
    np.savez_compressed(out/'model_overrides.npz',geom_pos=e.model.geom_pos,
                        body_pos=e.model.body_pos,qpos0=e.model.qpos0)
    import joblib
    stand=torch.as_tensor(joblib.load(TASK/'latents/z_get_up_reward.pkl'),device=p.device,dtype=torch.float32).reshape(-1,256)[0].repeat(2,1)
    p.set_latents(stand)
    c=None;official=None;initialization_error=None
    if method=='ours':
        try:
            c=Coordinator(e,p,speed=.125,travel=max(.01,np.linalg.norm(case['target_box_m'][:2])),dynamic=True,anchor=0.,temperature=10.)
            c.standing_latent=stand.clone()
        except ValueError as ex:
            if 'Insufficient real FK grasp samples' not in str(ex):raise
            initialization_error=str(ex) # Method cannot produce a plan; stand through the same horizon.
    else:official=IndependentOfficial(e,p,stack,case)
    torch.cuda.empty_cache()
    monitor=Monitor(e,case['target_box_m']);qposes=[];times=[];rows=[];timings=[];stage_counts={}
    max_height=case['initial_box_m'][2];four_ticks=0;lift_ticks=0;max_tilt=0.;failed_at=None
    sim_start=time.perf_counter()
    def save_frame():
        qposes.append(e.data.qpos.copy());times.append(float(e.data.time))
    save_frame()
    try:
        for step in range(round(horizon*50)):
            tick=time.perf_counter()
            if method=='ours':
                if c is not None:action=ours_action(e,p,c,stand)
                else:action=p.act(_masked_object_observation(e.observations()))
                stage=c.stage if c is not None else 'initialization_failed'
                feedback=c.cooperative_feedback if c is not None else None
                if c is not None and c.stage=='failed' and failed_at is None:failed_at=float(e.data.time)
            else:
                action=official.action();stage='/'.join(x.phase for x in official.controllers);feedback=None
            stage_counts[stage]=stage_counts.get(stage,0)+1
            e.step(action,physics_callback=monitor.check,torque_callback=feedback)
            if e.numerical_failure:break
            monitor.check()
            if official:official.after()
            save_frame();timings.append(time.perf_counter()-tick)
            box=e.data.qpos[e.box_qpos:e.box_qpos+3];ct=e.contacts()
            max_height=max(max_height,float(box[2]));four_ticks+=int(np.asarray(ct['hand_contact']).all())
            support=sum(x['force_on_box_N'][2] for x in ct['pairs'] if x['other_geom'] in ('floor','initial_box_support','target_box_support'))
            lift_ticks+=int(support<1. and box[2]>case['initial_box_m'][2]+.03)
            tilt=math.degrees(math.acos(np.clip(e.data.geom_xmat[e.box_geom].reshape(3,3)[2,2],-1,1)));max_tilt=max(max_tilt,tilt)
            if step%5==0:
                rows.append(dict(t=float(e.data.time),stage=stage,box=box.tolist(),
                    error=float(np.linalg.norm(box-case['target_box_m'])),support_N=float(support),
                    hand_contacts=ct['hand_contact'],hand_force_on_box_N=ct['hand_force_on_box_N'],
                    box_tilt_deg=tilt,root_z=[float(e.data.xpos[r.base,2]) for r in e.robots]))
            if step%500==0:print(json.dumps(dict(case=case['id'],method=method,t=round(e.data.time,2),stage=stage,error=round(float(np.linalg.norm(box-case['target_box_m'])),3))),flush=True)
    except Success:save_frame()
    e.forward();final=e.data.qpos[e.box_qpos:e.box_qpos+3].copy()
    final_error=float(np.linalg.norm(final-case['target_box_m']))
    horizon_reached=e.data.time>=horizon-1e-7
    expected_steps=round(horizon/e.model.opt.timestep)
    measured_steps=getattr(e,'eval_contact_steps',0)
    four_steps=getattr(e,'eval_four_steps',0)
    xy_error=float(np.linalg.norm(final[:2]-case['target_box_m'][:2]))
    success=bool(not e.numerical_failure and measured_steps==expected_steps and xy_error<=e.config['goal_xy_tolerance_m'] and 2*four_steps>=expected_steps)
    contact=e.contacts();support=sum(x['force_on_box_N'][2] for x in contact['pairs'] if x['other_geom'] in ('floor','initial_box_support','target_box_support'))
    result=dict(case=case['id'],method=method,run=case['run'],index=case['index'],seed=case['seed'],
        success=success,success_time_s=monitor.success_time,sim_seconds=float(e.data.time),
        final_box_m=final.tolist(),target_m=case['target_box_m'],final_error_m=final_error,
        minimum_error_m=monitor.min_error,max_consecutive_success_steps=monitor.max_consecutive,
        maximum_box_height_m=max_height,maximum_box_tilt_deg=max_tilt,
        airborne_fraction=lift_ticks/max(1,len(timings)),four_hand_contact_fraction=four_steps/expected_steps, four_hand_seconds=four_steps*e.model.opt.timestep, measured_steps=measured_steps, expected_steps=expected_steps, final_xy_m=xy_error,
        final_support_N=float(support),final_hand_contacts=contact['hand_contact'],
        controller_failed_at_s=failed_at,controller_failure_reason=getattr(c,'failure_reason',None),
        initialization_error=initialization_error,numerical_failure=bool(e.numerical_failure),
        events=c.events if c else official.events if official else [],phase_ticks=stage_counts,
        paired_initial_physics_sha256=digest,initial_floor_overlap_m=case['initial_floor_overlap_m'],
        target_below_floor_m=case['target_below_floor_m'],
        wall_seconds=time.perf_counter()-start,simulation_wall_seconds=time.perf_counter()-sim_start,
        policy_tick_ms_median=1000*float(np.median(timings)) if timings else None,
        target_speed_mps=.125 if method=='ours' else None,
        actual_horizon_setting_seconds=horizon)
    (out/'result.tmp').write_text(json.dumps(result,indent=2));(out/'result.tmp').replace(out/'result.json')
    print('RESULT '+json.dumps(result),flush=True)
    return result

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--worker',type=int,default=0);parser.add_argument('--workers',type=int,default=1)
    parser.add_argument('--pilot',action='store_true');parser.add_argument('--limit',type=int);parser.add_argument('--horizon',type=float,default=60.)
    parser.add_argument('--method',choices=['both','independent','ours'],default='both')
    a=parser.parse_args();torch.set_num_threads(1);torch.set_num_interop_threads(1)
    cases=json.loads((EXP/('pilot_cases.json' if a.pilot else 'cases.json')).read_text())
    if a.limit is not None:cases=cases[:a.limit]
    cases=cases[a.worker::a.workers];out=EXP/('pilot_results' if a.pilot else 'results')
    if not a.pilot:assert a.horizon==60.,'Formal horizon must be exactly 60 seconds'
    p=FrozenDualPolicy();torch.cuda.empty_cache();stack=load_official()
    for case in cases:
        methods=['independent','ours'] if case['index']%2==0 else ['ours','independent']
        if a.method!='both':methods=[a.method]
        pair=[]
        for method in methods:
            try:pair.append(run_case(case,method,p,stack,out,a.horizon))
            except Exception:
                failure=dict(case=case['id'],method=method,error=traceback.format_exc())
                (out/(case['id']+'_'+method+'_error.json')).write_text(json.dumps(failure,indent=2))
                raise
            gc.collect();torch.cuda.empty_cache()
        if len(pair)==2:assert pair[0]['paired_initial_physics_sha256']==pair[1]['paired_initial_physics_sha256'],'Unmatched paired physics'
    print('WORKER_COMPLETE',a.worker,flush=True)

if __name__=='__main__':main()
