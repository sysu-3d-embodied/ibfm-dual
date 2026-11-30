"""Context-conditioned reward -> cached B -> separate z; optional hand impedance.

No reward-program search. Phase changes require measured physical conditions.
The force-labelled state library does not yet exist: force feedback modifies
hand targets online, and the optional impedance layer acts only through motors.
"""
import settled_frame
import numpy as np
import mujoco
import torch
from environment import HERE,HAND_OFFSETS
from humanoidverse.utils.torch_utils import quat_conjugate,quat_mul,quat_to_tan_norm


class Coordinator:
    def __init__(self, env, policy, *, speed=.12, travel=.60, dynamic=True, anchor=0., temperature=10.):
        import joblib
        from environment import REPO
        self.env,self.policy=env,policy
        self.speed,self.travel,self.dynamic,self.anchor=speed,travel,dynamic,anchor
        self.ground_height=float(env.config['box_size_m'][2])/2
        self.goal_mode=env.config.get('navigation_mode')=='goal'
        if self.goal_mode:
            from goal_navigation import GoalNavigator
            self.navigation=GoalNavigator(env.config['goal_xy_m'],self.ground_height,speed,
                                          spacing=env.config.get('goal_standoff_m',.60))
        else:
            from path_tracking import PathTracker
            self.navigation=PathTracker(env.config['reference_path'],speed,env.config.get('path_speed_profile',False),ground_height=self.ground_height)
        self.temperature=temperature
        self.stage='settle';self.stage_start=0.;self.start_box=np.array(env.config['box_position_m'])
        travel_mode=env.config.get('travel_direction','world-y')
        yaw=float(env.config['robot_yaws_rad'][0]) if travel_mode=='forward' else np.pi/2
        self.destination=(self.navigation.destination if self.goal_mode else self.navigation.raw_o[-1]).copy()
        self.height=self.ground_height;self.grasp_active=False;self.events=[];self.last_reward={}
        self.hand_targets=np.zeros((2,2,3));self.velocity_targets=np.zeros((2,3))
        self.force_target=8.;self.last_z=policy.latents.clone();self.last_z_change=[0.,0.]
        self.mass_adaptive=env.config.get('mass_adaptive_grasp',False)
        if self.mass_adaptive:self.force_target=env.mass_grasp['squeeze_N']
        self.box_face=not env.config.get('box_handles',False)
        if self.box_face:
            # Four side contacts support mg by friction, with a 1.5 reserve.
            self.force_target=max(6.,1.5*env.config['box_mass_kg']*9.81/(4*env.config['box_friction'][0]))
        self.grasp_ready_time=0.;self.last_hand_contact=np.full((2,2),-10.)
        self.grasp_offsets=np.zeros((2,2,3));self.mass_feedback_force=np.zeros((2,2,3))
        self.grasp_rotations=np.zeros((2,2,3,3));self.lost_grasp_time=0.
        self.grasp_since=np.full((2,2),-10.)
        self.vertical_force_targets=np.full((2,2),env.config['box_mass_kg']*9.81/4)
        self.stable_time=0.;self.peak_height=self.ground_height
        self.formation_offsets=None
        self.grip_latched=np.zeros((2,2),dtype=bool);self.grip_lost_time=np.zeros((2,2))
        self.allocated_forces=np.zeros((2,2,3));self.filtered_forces=np.zeros((2,2,3))
        self.force_integral=np.zeros((2,29));self.force_filter_step=-1
        self.context_box_velocity=np.zeros(3);self.context_root_velocity=np.zeros((2,3))
        self.smoothed_targets=np.zeros((2,3))
        self.shared_box_velocity=np.zeros(3)
        self.heading_errors=np.zeros(2)
        self.goal_steering=env.config.get('goal_steering',False)
        self.continuous_heading=env.config.get('continuous_heading',False)
        self.travel_yaw=yaw;self.desired_yaws=np.array(env.config['robot_yaws_rad'],dtype=float)
        self.steering_diagnostics=[{},{}]
        self.arrival_capture=False
        self.placement_contact_time=np.full((2,2),-10.)
        self.placement_force_filtered=np.zeros((2,2,3))
        self.placement_gate_diagnostics={}
        from speed_tracking import SpeedTracker
        self.speed_tracker=SpeedTracker(env.config.get('speed_lookahead_base',.6));self.speed_diagnostics={}
        self.preparing_placement=False;self.preparation_stable=0.;self.lower_descent_start=0.
        self.reward_valid=None;self.reward_diagnostics={}
        from contact_retreat import ContactRetreat
        self.retreat=ContactRetreat()
        if env.config.get('cooperative_support'):
            from cooperative_support import CooperativeSupport
            self.cooperative_support=CooperativeSupport(env)
        self.native={name:torch.as_tensor(joblib.load(REPO/f'tasks/carry_box/latents/z_{name}.pkl'),
                      device=policy.device,dtype=torch.float32).reshape(1,-1).repeat(2,1)
                     for name in ('lift_low','hold','lower_low','place','transport_slow')}
        if self.goal_steering:
            self.native_turn={int(k):torch.as_tensor(v,device=policy.device,dtype=torch.float32).reshape(1,-1)
                for k,v in joblib.load(REPO/'tasks/carry_box/latents/z_transport_turn.pkl').items()}
        if dynamic:
            self.bank=torch.load(HERE/env.config.get('state_bank','state_bank.pt'),map_location=policy.device,weights_only=False)
            self.S=self.bank['state'];self.F=self.bank['features'];self.B=self.bank['B']
            self.B_unit=torch.nn.functional.normalize(self.B,dim=-1)
            if env.config.get('real_palm'):
                from real_palm import load_bank_normals
                self.palm_bank_normals=load_bank_normals(env,self.S,HERE/env.config.get('state_bank','state_bank.pt'))
                geometry=np.load(HERE/'palm_reward_bank.npz')
                self.palm_bank_offsets=torch.as_tensor(geometry['offsets_root'],device=policy.device,dtype=self.S.dtype)
                self.palm_bank_rotations=torch.as_tensor(geometry['wrist_rotation_root'],device=policy.device,dtype=self.S.dtype)
                self.physical_palm_targets=np.zeros((2,2,3))
                if env.config.get('palm_visibility_weight',0):
                    gap=np.load(HERE/'palm_contact_geometry.npz')['gaps']
                    self.palm_mesh_gaps=torch.as_tensor(gap,device=policy.device,dtype=self.S.dtype)
            if env.config.get('clearance_bank'):
                cache=torch.load(HERE/env.config['clearance_bank'],map_location=policy.device,weights_only=False)
                meta=cache['metadata']
                if meta['box_size_m']!=env.config['box_size_m'] or meta['grasp_reference_offset']!=env.config.get('grasp_reference_offset',0):
                    raise ValueError('Clearance geometry cache configuration mismatch')
                self.bank_clearance=cache['distance_m']
                if len(self.bank_clearance)!=len(self.S):raise ValueError('Clearance bank row mismatch')
        if env.config.get('retreat_release'):
            from release_control import ReleaseController
            self.release_controller=ReleaseController(policy,torch.load(HERE/'release_bank_masked_20261019.pt',map_location=policy.device,weights_only=False))
            self.release_move=False
        if env.config.get('placement_guide'):
            self.placement_guide=torch.load(HERE/env.config['placement_guide'],map_location=policy.device,weights_only=False)
            self.hold_guide=self.placement_guide.get('hold_reference',self.placement_guide)
            for g in (self.placement_guide,self.hold_guide):
                g['height']=g['height'].to(dtype=g['B'].dtype)
                if not torch.isfinite(g['height']).all() or len(g['height'])!=g['B'].shape[1]:
                    raise ValueError('Invalid placement guide height array')
            if env.config.get('clearance_bank'):
                from clearance_geometry import annotate
                from environment import DualCarryEnv
                scratch=DualCarryEnv(env.config)
                g=self.placement_guide
                # Robot 2's canonical object representation reverses its local
                # X axis, so both policies use the same near-end reference sign.
                distances=[annotate(scratch,g['state'][k].cpu(),g['privileged_state'][k].cpu(),env.config.get('grasp_reference_offset',0)) for k in range(2)]
                self.guide_clearance=torch.as_tensor(np.asarray(distances),device=policy.device)
                if self.hold_guide is self.placement_guide:self.hold_clearance=self.guide_clearance
                else:
                    g=self.hold_guide
                    ds=[annotate(scratch,g['state'][k].cpu(),g['privileged_state'][k].cpu(),env.config.get('grasp_reference_offset',0)) for k in range(2)]
                    self.hold_clearance=torch.as_tensor(np.asarray(ds),device=policy.device)

    def _change(self, stage, t):
        self.events.append({'from':self.stage,'to':stage,'time_s':t})
        self.stage=stage;self.stage_start=t;self.stable_time=0.
        if stage=='transport':self.height=self.env.config.get('carry_height_m',.65)-.03
        if stage=='lower':
            self.preparing_placement=self.env.config.get('placement_clearance',0)>0
            self.preparation_stable=0.;self.lower_descent_start=t
            self.lower_box_start=float(self.env.data.xpos[self.env.box_body,2])
            self.lower_root_start=np.array([self.env.data.xpos[r.base,2] for r in self.env.robots])
            self.lower_start_joints=np.array([self.env.data.qpos[r.qpos]-self.env.defaults for r in self.env.robots])
            box=self.env.data.xpos[self.env.box_body];R=settled_frame.rotation(self.env)
            self.lower_box_yaw=float(np.arctan2(R[1,0],R[0,0]))
            if self.env.config.get('capture_placement_frame'):
                self.navigation.placement_yaws=np.array([np.arctan2(self.env.data.xmat[r.base].reshape(3,3)[1,0],self.env.data.xmat[r.base].reshape(3,3)[0,0]) for r in self.env.robots])
                self.navigation.placement_box_yaw=self.lower_box_yaw
            self.lower_grip_offsets=np.array([[(self.env.data.xpos[b]+self.env.data.xmat[b].reshape(3,3)@HAND_OFFSETS[h]-box)@R
                for h,b in enumerate(r.hands)] for r in self.env.robots])
            self.lower_grip_rotations=np.array([[R.T@self.env.data.xmat[b].reshape(3,3) for b in r.hands] for r in self.env.robots])
        if stage=='release':
            self.release_latents=self.last_z.clone()
            self.release_start_time=t
            self.release_root_positions=np.array([self.env.data.xpos[r.base].copy() for r in self.env.robots])
            self.release_arm_positions=np.array([self.env.data.qpos[r.qpos].copy() for r in self.env.robots])
            self.release_points=np.array([[self.env.data.xpos[b]+self.env.data.xmat[b].reshape(3,3)@HAND_OFFSETS[h] for h,b in enumerate(r.hands)] for r in self.env.robots])
            self.release_rotations=np.array([[self.env.data.xmat[b].reshape(3,3).copy() for b in r.hands] for r in self.env.robots])
            self.release_normals=self.release_points-self.env.data.xpos[self.env.box_body]
            self.release_normals[:,:,2]=0
            self.release_normals/=np.linalg.norm(self.release_normals,axis=-1,keepdims=True).clip(1e-6)
            if self.env.config.get('face_normal_release'):
                R=settled_frame.rotation(self.env)
                for i in range(2):
                    for h in range(2):
                        self.release_normals[i,h]=((1 if h==0 else -1)*(1 if i==0 else -1))*R[:,1]

    def __call__(self, ct):
        t=ct['time_s'];box=np.array(ct['object']['position_m']);bv=np.array(ct['object']['linear_velocity_mps'])
        dt=1/self.env.config['coordination_hz'];self.peak_height=max(self.peak_height,box[2])
        raw_root_vel=np.array([r['linear_velocity_mps'] for r in ct['robots']])
        alpha=1-np.exp(-dt/.25)
        self.context_box_velocity+=alpha*(bv-self.context_box_velocity)
        self.context_root_velocity+=alpha*(raw_root_vel-self.context_root_velocity)
        if self.env.config.get('filtered_context'):bv=self.context_box_velocity.copy()
        contact=np.array(ct['contacts']['hand_contact'])
        roots=np.array([r['position_m'] for r in ct['robots']]);upright=[self.env.data.xmat[r.base].reshape(3,3)[2,2] for r in self.env.robots]
        both=contact.any(axis=1).all()
        for i,r in enumerate(self.env.robots):
            for h,b in enumerate(r.hands):
                if contact[i,h]:
                    if t-self.last_hand_contact[i,h]>.25:
                        self.grasp_since[i,h]=t
                        point=self.env.data.xpos[b]+self.env.data.xmat[b].reshape(3,3)@HAND_OFFSETS[h]
                        self.grasp_offsets[i,h]=np.array(ct['object']['geometry_rotation_world']).T@(point-box)
                        self.grasp_rotations[i,h]=np.array(ct['object']['geometry_rotation_world']).T@self.env.data.xmat[b].reshape(3,3)
                    self.last_hand_contact[i,h]=t
        self.grasp_ready_time=self.grasp_ready_time+dt if contact.all() else 0.
        geom_up=ct['object']['geometry_rotation_world'][2][2]
        floor_support=sum(pair['force_on_box_N'][2] for pair in ct['contacts']['pairs'] if pair['other_geom']=='floor')
        started=self.retreat.update(ct,self.stage=='lower' and self.env.config.get('contact_retreat',False),dt)
        if started.any():
            self.height=min(self.height,float(box[2]))
            self.events.append({'from':self.stage,'to':self.stage,'time_s':t,
                                'reason':'body_contact_retreat' if (self.retreat.force[started]>.5).any() else 'body_clearance_retreat',
                                'robots':np.flatnonzero(started).tolist(),'contacts':self.retreat.names,
                                'clearance_m':[float(x) if np.isfinite(x) else None for x in self.retreat.clearance],
                                'trigger_sources':list(self.retreat.trigger_sources)})
        if min(roots[:,2])<.28 or min(upright)<.45:
            self.failure_reason='robot_posture_limit'
            if self.stage!='failed':self._change('failed',t)
        if self.mass_adaptive and self.stage in ('lift','transport'):
            self.lost_grasp_time=self.lost_grasp_time+dt if not contact.any() else 0.
            if self.lost_grasp_time>.7 and box[2]<self.ground_height+.04:
                self.failure_reason='lost_grasp_box_grounded';self._change('failed',t)
        if self.stage=='settle' and t>=1:self._change('acquire',t)
        grasp_ready=not self.mass_adaptive or self.grasp_ready_time>=.2
        if self.box_face:
            face_ready=ct['contacts']['box_face']['four_palm_contacts' if self.env.palm_controller else 'four_side_contacts']
            self.face_ready_time=getattr(self,'face_ready_time',0.)+dt if face_ready else 0.
            grasp_ready=self.face_ready_time>=.2
            if self.env.palm_controller:
                body_load=sum(p['normal_load_N'] for p in ct['contacts']['pairs'] if p['robot_index'] is not None and p['hand_index'] is None)
                grasp_ready=grasp_ready and body_load<5.
        if self.env.calibrated_grasp:
            pinch=bool(np.array(ct['contacts']['calibrated_grasp']['power_grasp']).all())
            self.calibrated_ready_time=getattr(self,'calibrated_ready_time',0.)+dt if pinch else 0.
            grasp_ready=self.calibrated_ready_time>=.2
        if self.stage=='acquire' and both and (box[2]>self.ground_height+.07 or self.env.calibrated_grasp or self.box_face) and grasp_ready:
            self.pickup_joints=np.array([self.env.data.qpos[r.qpos]-self.env.defaults for r in self.env.robots])
            self._change('lift',t);self.height=float(box[2]);self.grasp_active=True
            self.pickup_root_heights=roots[:,2].copy()
            if self.env.config.get('contact_load_lift'):self.height=max(self.ground_height+.07,self.height)
        if self.env.calibrated_grasp and self.stage=='acquire' and t-self.stage_start>30:
            self.failure_reason='four_calibrated_grasps_not_established'
            self._change('failed',t)
        if self.box_face and self.stage=='acquire' and t-self.stage_start>30:
            self.failure_reason='four_box_face_contacts_not_established';self._change('failed',t)
        if self.stage=='lift':
            carry_height=self.env.config.get('carry_height_m',.65)
            if self.env.palm_controller:
                palm_ready=ct['contacts']['box_face']['four_palm_contacts']
                self.palm_ready_time=getattr(self,'palm_ready_time',0.)+dt if palm_ready else 0.
                if self.palm_ready_time>=.3:self.palm_seated=True
                if not getattr(self,'palm_seated',False):carry_height=min(carry_height,.42)
            lift_speed=self.env.mass_grasp['lift_speed'] if self.mass_adaptive else .12
            if self.env.config.get('contact_load_lift'):
                # Do not ask the legs to stand before the palms carry the box.
                # A small lead starts load transfer; lost contacts cannot wind
                # up an open-loop height command while the box stays grounded.
                ready=contact.all() and geom_up>np.cos(np.deg2rad(15))
                self.height=min(carry_height,box[2]+.045,max(self.height,box[2])+(.06*dt if ready else 0.))
                self.height=max(self.ground_height,self.height)
            elif not self.mass_adaptive or contact.all():self.height=min(carry_height,self.height+lift_speed*dt)
            stable=both and abs(box[2]-carry_height)<self.env.config.get('lift_height_tolerance',.08) and np.linalg.norm(bv)<.20
            if self.env.config.get('contact_load_lift'):stable=stable and contact.all() and floor_support<1. and geom_up>np.cos(np.deg2rad(15))
            self.stable_time=self.stable_time+dt if stable else 0
            if self.stable_time>.6 and (not self.env.palm_controller or getattr(self,'palm_ready_time',0.)>=.3):
                self.formation_offsets=roots-box
                self.formation_offsets[:,2]=0
                if self.env.parallel:
                    self.formation_offsets[:,0]=np.clip(self.formation_offsets[:,0],[-.5,.28],[-.28,.5])
                    self.formation_offsets[:,1]=np.clip(self.formation_offsets[:,1],-.75,-.35)
                else:
                    self.formation_offsets[0,0]=np.clip(self.formation_offsets[0,0],-.60,-.40)
                    self.formation_offsets[1,0]=np.clip(self.formation_offsets[1,0],.40,.60)
                    self.formation_offsets[:,1]=np.clip(self.formation_offsets[:,1],-.15,.15)
                if self.goal_steering:
                    angle=float(np.arctan2(ct['object']['geometry_rotation_world'][1][0],ct['object']['geometry_rotation_world'][0][0]))
                    ca,sa=np.cos(angle),np.sin(angle)
                    self.formation_offsets=self.formation_offsets@np.array([[ca,-sa,0],[sa,ca,0],[0,0,1]])
                if self.continuous_heading:
                    # Preserve the assigned opposed formation, not a skewed pickup.
                    self.formation_offsets=np.array([[-.60,0,0],[.60,0,0]])
                self._change('transport',t)
        distance=np.linalg.norm(self.destination[:2]-box[:2])
        if self.stage=='transport':
            if self.goal_steering:
                from goal_steering import update_arrival_capture
                self.arrival_capture,self.capture_outside_seconds=update_arrival_capture(
                    self.arrival_capture,distance,dt,getattr(self,'capture_outside_seconds',0.),radius=self.env.config['goal_xy_tolerance_m'])
            arrived=distance<=self.env.config['goal_xy_tolerance_m'] and np.linalg.norm(bv)<.12 and both and geom_up>.94
            if self.env.config.get('settled_placement'):
                self.placement_contact_time=np.where(contact,t,self.placement_contact_time)
                self.placement_force_filtered+=(1.-np.exp(-dt/.15))*(
                    np.asarray(ct['contacts']['hand_force_on_box_N'])-self.placement_force_filtered)
                side_support=self.placement_force_filtered[:,:,2].sum(axis=1)
                weight=self.env.config['box_mass_kg']*9.81
                conditions=dict(distance=distance<=.55,box_speed=np.linalg.norm(bv[:2])<.20,
                    palms=bool((t-self.placement_contact_time<=.12).all()),
                    support=bool((side_support>.08*weight).all() and side_support.sum()>.60*weight),
                    tilt=geom_up>np.cos(np.deg2rad(35)),
                    angular=np.linalg.norm(ct['object']['angular_velocity_radps'])<.45,
                    robot_speed=max(np.linalg.norm(self.context_root_velocity[:,:2],axis=1))<.25)
                arrived=all(conditions.values())
                self.placement_gate_diagnostics=dict(conditions={k:bool(v) for k,v in conditions.items()},
                    distance_m=float(distance),side_support_N=side_support.tolist())
            self.stable_time=self.stable_time+dt if arrived else 0
            if self.stable_time>=(.2-1e-9 if self.env.config.get('settled_placement') else .6) and (self.goal_mode or self.navigation.progress>=self.navigation.arc[self.navigation.end]-.03):
                self._change('lower',t);self.height=float(box[2])
        if self.stage=='lower':
            if self.env.config.get('cooperative_support'):
                # A downward disturbance must not leave a frozen reference
                # ABOVE the actual box and command it to fight the ground.
                if self.retreat.active.any():self.height=min(self.height,float(box[2]))
                grounded=floor_support>1. and box[2]<self.ground_height+.15 and geom_up>np.cos(np.deg2rad(20))
                self.ground_transfer=float(np.clip(getattr(self,'ground_transfer',0.)+(dt if grounded else -2*dt),0.,1.))
            if self.preparing_placement:
                yaw=self.lower_box_yaw;axis=np.array([np.cos(yaw),np.sin(yaw)])
                offsets=(roots[:,:2]-box[:2])@axis
                clearance=self.env.config['placement_clearance']
                ready=offsets[0]<-clearance+.03 and offsets[1]>clearance-.03 and both
                self.preparation_stable=self.preparation_stable+dt if ready else 0.
                if self.preparation_stable>=.3:
                    self.preparing_placement=False;self.lower_descent_start=t
                elif t-self.stage_start>15.:
                    self.failure_reason='placement_clearance_timeout';self._change('failed',t)
            # Descending reference is monotonic. Never move it UP in response
            # to an erroneous lift, which would reward and lock in that error.
            body_load=max((float(np.linalg.norm(pair['force_on_box_N'])) for pair in ct['contacts']['pairs'] if pair.get('robot_index') is not None and pair.get('hand_index') is None),default=0.)
            coupled_retreat=self.env.config.get('guided_retreat') and body_load<25.
            if (not self.retreat.active.any() or coupled_retreat) and not self.preparing_placement and both and geom_up>.9:
                # The learned pose-to-height response has a nonzero offset.
                # A hard 9 cm tracking-error gate could freeze the reference
                # before it reached crouching poses. Slow rather than deadlock.
                lag=max(0.,float(box[2]-self.height)-.04)
                descent_rate=max(.008,.04/(1+lag/.05))
                if self.retreat.active.any():descent_rate=min(descent_rate,.012)
                self.height=max(self.ground_height,self.height-descent_rate*dt)
            half_extent=np.abs(np.asarray(ct['object']['geometry_rotation_world'])[2])@(np.asarray(self.env.config['box_size_m'])/2)
            bottom_clearance=float(box[2]-half_extent)
            if self.env.config.get('capture_placement_frame'):
                # Actual floor support plus rotated cuboid bottom, not a fixed
                # centre height that rejects harmless tilted floor contact.
                stable=(bottom_clearance<.008 and abs(bv[2])<.05 and floor_support>.85*self.env.config['box_mass_kg']*9.81 and geom_up>np.cos(np.deg2rad(12)))
            else:stable=box[2]<self.ground_height+.03 and abs(bv[2])<.07 and floor_support>.8*self.env.config['box_mass_kg']*9.81 and geom_up>.95
            self.stable_time=self.stable_time+dt if stable else 0
            if self.stable_time>=.2:self._change('release',t);self.grasp_active=False
        if self.stage=='release' and self.env.config.get('retreat_release'):
            self.env.grip_commands[:]=0
            # Ground support was verified before entering release. Start the
            # unloaded balance/retreat policy together with motor-driven hand
            # opening; keeping the loaded crouch latent can lean on the box.
            if self.env.config.get('staged_release'):
                # Open the actual hand contacts before moving the feet, so
                # unloaded retreat cannot drag the already grounded payload.
                self.release_move=getattr(self,'release_move',False) or (not contact.any() and t-self.release_start_time>=.2)
            else:self.release_move=True
            z,diag=self.release_controller.infer(ct,self.desired_yaws,self.last_z) if self.release_move else (self.release_latents,[])
            body_load=sum(np.linalg.norm(p['force_on_box_N']) for p in ct['contacts']['pairs'] if p['robot_index'] is not None and p['hand_index'] is None)
            stable=(not contact.any() and floor_support>.9*self.env.config['box_mass_kg']*9.81 and box[2]<self.ground_height+.03 and np.linalg.norm(bv)<.05 and body_load<1. and min(upright)>.95 and min(roots[:,2])>.65 and all(x['distance_m']>.68 for x in diag) and bool(diag))
            self.stable_time=self.stable_time+dt if stable else 0.
            if self.stable_time>1.:self._change('complete',t)
            self.last_z=z
            self.last_reward={'stage':self.stage,'height_target':self.height,'z_cosine_change':[0.,0.],'release_locomotion':diag}
            return {'latents':z}
        if self.stage=='release':
            stable=not contact.any() and box[2]<self.ground_height+.03 and np.linalg.norm(bv)<.08
            if self.env.config.get('crouch_release'):
                stable=stable and floor_support>.9*self.env.config['box_mass_kg']*9.81
            self.stable_time=self.stable_time+dt if stable else 0
            if self.stable_time>1.:self._change('complete',t)
            if self.env.config.get('compliant_release'):
                self.env.grip_commands[:]=0
                z=self.release_latents if self.env.config.get('crouch_release') else self.standing_latent if not contact.any() and self.stable_time>=.3 else self.last_z
                self.last_z_change=(1-torch.nn.functional.cosine_similarity(z,self.last_z)).cpu().tolist()
                self.last_z=z
                self.last_reward={'stage':self.stage,'height_target':self.height,'z_cosine_change':self.last_z_change,'release_open_hands':True}
                return {'latents':z}
            # Stand clear after contact has ended instead of chasing a moved box.
            if not contact.any():
                self.env.grip_commands[:]=0
                self.last_z_change=[0.,0.]
                self.last_reward={'stage':self.stage,'height_target':self.height,'z_cosine_change':[0,0]}
                return {'latents':self.standing_latent if hasattr(self,'standing_latent') else self.last_z}
        if self.stage=='complete' and self.env.config.get('crouch_release'):
            self.last_reward={'stage':self.stage,'height_target':self.height,'z_cosine_change':[0,0]}
            return {'latents':self.release_latents}
        if self.stage=='acquire':self.height=self.ground_height+.07
        if self.stage=='settle':self.height=self.ground_height
        if self.env.revo2:
            for i,r in enumerate(self.env.robots):
                for h,b in enumerate(r.hands):
                    point=self.env.data.xpos[b]+self.env.data.xmat[b].reshape(3,3)@HAND_OFFSETS[h]
                    near=np.linalg.norm(point-box)<.38
                    if self.env.config.get('handle_height_m',0):
                        sy=(1 if h==0 else -1)*(1 if i==0 else -1)
                        local=np.array([(-1 if i==0 else 1)*self.env.config.get('grip_x_m',.17),sy*(self.env.config['box_size_m'][1]/2+self.env.config.get('grip_standoff_m',.04)),self.env.config['handle_height_m']])
                        if self.env.parallel:local=self.env.object_anchors[i]+np.array([(-1 if h==0 else 1)*.17,-.04,self.env.config['handle_height_m']])
                        grip=box+np.array(ct['object']['geometry_rotation_world'])@local
                        distance_to_grip=np.linalg.norm(point-grip)
                        if distance_to_grip<.10 or (contact[i,h] and distance_to_grip<.16):self.grip_latched[i,h]=True
                        self.grip_lost_time[i,h]=self.grip_lost_time[i,h]+dt if not contact[i,h] and distance_to_grip>.16 else 0
                        if self.grip_lost_time[i,h]>.4:self.grip_latched[i,h]=False
                        near=bool(self.grip_latched[i,h])
                    closure=self.env.mass_grasp['closure'] if self.mass_adaptive else .9
                    if self.box_face:closure=self.env.config.get('palm_closure',.15)
                    self.env.grip_commands[i,h]=closure if self.stage in ('acquire','lift','transport','lower') and (near or contact[i,h]) else 0
        if self.env.calibrated_grasp:self.env.calibrated_grasp.closure_commands(self.stage)
        target_vel=np.zeros(3)
        self.effective_speed=self.speed
        self.cruise_fraction=float(np.clip((np.linalg.norm(self.destination[:2]-box[:2])-.4)/.5,0.,1.))
        if self.env.config.get('speed_tracking'):
            self.effective_speed=min(self.speed,.1)+(self.speed-min(self.speed,.1))*self.cruise_fraction
        if self.stage=='transport':
            target_vel[:2]=np.clip(1.2*(self.destination[:2]-box[:2]),-self.speed,self.speed)
            if self.goal_steering:
                from goal_steering import goal_command
                if self.env.config.get('terminal_feedback'):
                    from goal_steering import terminal_goal_command
                    target_vel[:2],self.travel_yaw,self.actor_subgoal,self.terminal_yaw,self.motion_command_diagnostics=terminal_goal_command(
                        box[:2],self.destination[:2],self.effective_speed,self.travel_yaw,dt,bv[:2],getattr(self,'terminal_yaw',None),self.arrival_capture,refined=self.env.config.get('settled_placement',False),heading_latch_radius=self.env.config.get('heading_latch_radius'),adaptive_approach=self.env.config.get('adaptive_approach',False),previous_lookahead=getattr(self,'actor_lookahead_memory',None))
                    self.actor_lookahead_memory=self.motion_command_diagnostics['actor_lookahead_m']
                else:target_vel[:2],self.travel_yaw,_=goal_command(box[:2],self.destination[:2],self.speed,self.travel_yaw,dt,bv[:2])
                self.desired_yaws=np.array([self.travel_yaw,self.travel_yaw+np.pi])
                if self.env.config.get('speed_tracking') and np.linalg.norm(self.destination[:2]-box[:2])>.7:
                    target_vel[:2],self.actor_subgoal,self.speed_diagnostics=self.speed_tracker.update(
                        box[:2],self.destination[:2],bv[:2],self.speed,dt,self.arrival_capture)
        if self.stage in ('lower','release'):
            target_vel[:2]=np.clip(1.2*(self.destination[:2]-box[:2])-.5*bv[:2],-.12,.12)
        if self.stage=='lift':target_vel[2]=np.clip(1.5*(self.height-box[2]),-.10,.12)
        if self.stage=='lower':target_vel[2]=np.clip(1.5*(self.height-box[2]),-.10,.05)
        if self.stage=='lower' and self.retreat.active.any():
            target_vel[2]=np.clip(target_vel[2],-.025,.025) if self.env.config.get('guided_retreat') else 0.
        target_vel=self.navigation.update(ct,self,target_vel)
        for k,r in enumerate(self.env.robots):
            R=self.env.data.xmat[r.base].reshape(3,3)
            error=self.desired_yaws[k]-np.arctan2(R[1,0],R[0,0])
            self.heading_errors[k]=np.arctan2(np.sin(error),np.cos(error))
        if self.env.config.get('axial_carry') and not self.goal_steering and self.stage=='transport':
            # Reduce shared progress when either body turns away; correct yaw
            # through reward inference, never by writing a root quaternion.
            heading_scale=np.clip((np.deg2rad(45)-max(abs(self.heading_errors)))/np.deg2rad(25),0,1)
            target_vel[:2]*=heading_scale
        # A single world-frame object command, before either robot's formation
        # or teammate corrections. Never use a robot-specific v as this target.
        self.shared_box_velocity=target_vel.copy()
        # Common formation: opposite sides of the same box. Teammate velocity and
        # force imbalance change the two robot targets independently.
        root_offsets=np.array([[-.62,0,0],[.62,0,0]])
        if self.env.parallel:root_offsets=np.array([[-.36,-.60,0],[.36,-.60,0]])
        if self.formation_offsets is not None:root_offsets=self.formation_offsets
        if self.env.palm_controller:
            spacing=.54+.09*np.clip((self.height-self.ground_height)/.60,0,1)
            root_offsets=np.array([[-spacing,0,0],[spacing,0,0]])
        if self.goal_steering and self.stage=='lower' and self.env.config.get('placement_clearance',0)>0:
            d=self.env.config['placement_clearance'];root_offsets=np.array([[-d,0,0],[d,0,0]])
        if self.goal_steering and self.stage in ('transport','lower'):
            # Formation follows the real object, not its initial world axes.
            geometry=np.array(ct['object']['geometry_rotation_world'])
            object_yaw=float(np.arctan2(geometry[1,0],geometry[0,0]))
            formation_yaw=self.travel_yaw if self.continuous_heading else object_yaw
            c,s=np.cos(formation_yaw),np.sin(formation_yaw)
            root_offsets=root_offsets@np.array([[c,s,0],[-s,c,0],[0,0,1]])
        root_offsets=self.navigation.formation(ct,root_offsets,self.stage)
        measured=np.array(ct['contacts']['hand_force_on_box_N'])
        if self.stage=='lower':
            root_offsets=root_offsets.copy()
            for k in range(2):
                if self.retreat.initialized[k]:
                    # Retreat clearance is relative to the shared moving box.
                    # A common translation must neither spend the escape
                    # budget nor drag the target back to an old world position.
                    root_offsets[k,:2]=self.retreat.origin_relative[k]+self.retreat.offset[k]
        if self.env.config.get('filtered_context') and ct['contact_window']['duration_s']>0:
            measured=np.array(ct['contact_window']['hand_mean_force_on_box_N'])
        load=max(0,self.env.config['box_mass_kg']*9.81-floor_support)
        robot_load=measured[:,:,2].sum(axis=1)
        for i in range(2):
            correction=.15*(robot_load[1-i]-robot_load[i])
            self.vertical_force_targets[i,:]=np.clip(load/4+correction,0,self.env.config['box_mass_kg']*9.81/2)
        if self.env.config.get('wrench_feedback') or (self.stage=='lower' and self.env.config.get('lower_wrench_feedback')):
            self.allocated_forces=self.allocate_wrench(ct,target_vel)
            self.vertical_force_targets=self.allocated_forces[:,:,2].copy()
        if hasattr(self,'cooperative_support') and self.stage in ('transport','lower'):
            self.cooperative_support.update(ct,self)
            # Transport keeps native compression. During placement the shared
            # allocator uses measured contact normals and friction constraints.
            if self.stage=='lower':
                self.allocated_forces=self.cooperative_support.target.copy()
                self.vertical_force_targets=self.allocated_forces[:,:,2].copy()
        geom_rot=np.array(ct['object']['geometry_rotation_world'])
        half=np.array(self.env.config['box_size_m'])/2
        root_vel=self.context_root_velocity if self.env.config.get('filtered_context') else raw_root_vel
        targets=[];rewards=[];new_z=[]
        for i,r in enumerate(self.env.robots):
            rotation=self.env.data.xmat[r.base].reshape(3,3)
            formation_error=box[:2]+root_offsets[i,:2]-roots[i,:2]
            v=target_vel.copy();v[:2]+=np.clip(.8*formation_error+.25*(root_vel[1-i,:2]-root_vel[i,:2]),-.15,.15)
            v[:2]=np.clip(v[:2],-.25,.25)
            self.smoothed_targets[i]+=alpha*(v-self.smoothed_targets[i])
            if self.env.config.get('filtered_context'):v=self.smoothed_targets[i].copy()
            if self.env.config.get('axial_carry') and not self.goal_steering and self.stage in ('transport','lower'):
                desired_yaw=self.env.config['robot_yaws_rad'][i]
                forward=np.array([np.cos(desired_yaw),np.sin(desired_yaw),0.])
                side=np.array([-np.sin(desired_yaw),np.cos(desired_yaw),0.])
                longitudinal=np.clip(np.dot(target_vel,forward)+.3*np.dot(np.r_[formation_error,0.],forward)
                    +.25*np.dot(root_vel[1-i]-root_vel[i],forward),-self.speed,self.speed)
                if self.stage=='transport':
                    longitudinal=(max(0,longitudinal) if i==0 else min(0,longitudinal))*heading_scale
                lateral=np.clip(.3*np.dot(np.r_[formation_error,0.],side),-.025,.025)
                # Explicit body-frame roles, rather than turning world +X into
                # a sideways command when the body has already rotated.
                axial_velocity=np.array([longitudinal,lateral,0.])
                v=rotation@axial_velocity
            if self.continuous_heading and self.stage=='transport':
                from heading_control import role_velocity_target
                v=role_velocity_target(target_vel,formation_error,root_vel[1-i]-root_vel[i],
                                       self.desired_yaws[i],1 if i==0 else -1,max(self.speed,float(np.linalg.norm(target_vel[:2]))))
            if self.stage=='lower' and self.retreat.active[i]:
                # Override inward formation/teammate corrections during escape.
                # Bound total displacement; a limit is reported, never teleported.
                v[:2]=(0. if self.retreat.limited[i] else self.retreat.speed)*self.retreat.direction[i]
                v[2]=0.
            v=self.navigation.robot_command(i,self.stage,v)
            self.velocity_targets[i]=v
            root_height=.48 if self.stage=='acquire' else .76
            if self.env.config.get('contact_load_lift') and self.stage=='lift':
                start=getattr(self,'pickup_root_heights',np.array([.48,.48]))[i]
                fraction=np.clip((self.height-self.ground_height)/max(self.env.config.get('carry_height_m',.65)-self.ground_height,.1),0,1)
                root_height=float(start+(.76-start)*fraction)
            if self.env.palm_controller and self.stage=='acquire':root_height=.35
            if self.env.palm_controller and self.stage=='lift':
                root_height=np.clip(.35+.41*(self.height-self.ground_height)/.60,.35,.76)
            if self.stage=='lower':root_height=np.clip(.43+.33*(self.height-self.ground_height)/.5,.43,.76)
            if self.goal_steering and self.stage=='lower':
                start_h=getattr(self,'lower_box_start',self.env.config.get('carry_height_m',.65))
                start_root=getattr(self,'lower_root_start',np.array([.76,.76]))[i]
                fraction=np.clip((self.height-self.ground_height)/max(start_h-self.ground_height,.05),0,1)
                root_height=.43+(start_root-.43)*fraction
                if self.preparing_placement:root_height=start_root
                elif self.env.config.get('lower_pose_feedback'):
                    root_height=np.clip(root_height+.5*(root_height-roots[i,2]),.36,.78)
            self.reward_robot_index=i
            if self.stage=='lower' and self.retreat.active.any() and not self.env.config.get('guided_retreat'):root_height=float(roots[i,2])
            desired_rel_world=np.r_[-root_offsets[i,:2],self.height-root_height]+self.env.object_anchors[i]
            if self.env.config.get('grasp_reference_offset',0):
                desired_rel_world=np.r_[-root_offsets[i,:2],self.height-root_height]+geom_rot@self.env.object_anchors[i]
            rel_target=rotation.T@desired_rel_world
            hand_offsets=[]
            for h in range(2):
                sy=(1 if h==0 else -1)*(1 if i==0 else -1)
                normal=geom_rot[:,1]*sy
                if self.env.parallel:
                    sy=1 if h==0 else -1
                    normal=geom_rot@np.array([-sy,0.,0.])
                normal_load=-np.dot(measured[i,h],normal)
                # Measured force -> small hand target correction -> reward -> z.
                compliance=np.clip((self.force_target-normal_load)*.0005,-.012,.012)
                offset=np.array([(-1 if i==0 else 1)*self.env.config.get('grip_x_m',.17),sy*(half[1]+self.env.config.get('grip_standoff_m',.04)-.015-compliance),0.])
                if self.box_face:
                    # Official virtual contact points lie near the Revo2 palm.
                    # Target the cuboid face directly, not the removed handle.
                    offset[1]=sy*(half[1]-(.0005 if self.env.config.get('real_palm') else .005)-compliance)
                    if self.env.config.get('official_hand_contact'):
                        # Virtual hand point is near the capsule centreline.
                        # Centreline stays one radius outside the surface;
                        # the small compression request is NOT a surface pose.
                        offset[1]=sy*(half[1]+.035-.005-compliance)
                if self.env.parallel:offset=np.array([-sy*(.17-compliance),-.04,0.])
                offset[2]=self.env.config.get('handle_height_m',0.)
                if self.stage=='release':
                    if self.env.parallel:offset[0]-=sy*.08
                    else:offset[1]+=sy*.08
                desired_offset=offset if self.stage in ('lift','transport','lower') else geom_rot@offset
                if self.box_face:desired_offset=geom_rot@offset
                if self.goal_steering and self.stage in ('transport','lower'):
                    desired_offset=geom_rot@offset
                if self.env.config.get('grasp_reference_offset',0):
                    # Hands stay on the same physical box faces. Only their
                    # coordinates relative to the policy's rigid reference change.
                    desired_offset=geom_rot@(offset-self.env.object_anchors[i])
                if self.env.config.get('hand_retarget'):
                    # Keep the policy's original virtual point and B schema.
                    # Translate the target by the measured Revo2 grip-center
                    # offset relative to that virtual point, in the wrist frame.
                    grip_delta=np.array([.02,-.025 if h==0 else .025,.005])
                    desired_offset=desired_offset-self.env.data.xmat[r.hands[h]].reshape(3,3)@grip_delta
                if self.stage in ('lift','transport','lower'):
                    desired_offset[2]+=np.clip(.0005*(self.vertical_force_targets[i,h]-measured[i,h,2]),-.008,.008)
                anchor_offset=self.env.object_anchors[i] if self.stage in ('lift','transport','lower') else geom_rot@self.env.object_anchors[i]
                if self.env.config.get('grasp_reference_offset',0):anchor_offset=geom_rot@self.env.object_anchors[i]
                hand_world=box+anchor_offset+desired_offset
                hand_world[2]=self.height+(desired_offset[2] if self.stage in ('lift','transport','lower') else self.env.config.get('handle_height_m',0.))
                if self.env.config.get('grasp_reference_offset',0):hand_world[2]=self.height+(geom_rot@offset)[2]
                if self.env.calibrated_grasp:
                    # Convert the calibrated physical grip to the official wrist
                    # virtual point. B/state98/privileged497 remain unchanged.
                    hand_world=self.env.calibrated_grasp.virtual_target(i,h,HAND_OFFSETS[h])
                    desired_offset=hand_world-box-anchor_offset
                if self.env.palm_controller:
                    hand_world=self.env.palm_controller.virtual_target(self,i,h,HAND_OFFSETS[h])
                    desired_offset=hand_world-box-anchor_offset
                if self.env.config.get('real_palm'):
                    # A reward target conversion, not a joint command or IK.
                    from real_palm import CENTERS
                    # Place the physical surface point on the actual box face.
                    # Correct differential height from shared object tilt/load.
                    hand_world=box+geom_rot@offset
                    hand_world[2]+=self.height-box[2]
                    if self.stage in ('lift','transport','lower'):
                        tilt_error=-(geom_rot@offset)[2]+offset[2]
                        load_error=self.vertical_force_targets[i,h]-measured[i,h,2]
                        hand_world[2]+=np.clip(self.env.config.get('palm_level_gain',.7)*tilt_error+.001*load_error,-.08,.08)
                    self.physical_palm_targets[i,h]=rotation.T@(hand_world-box-anchor_offset)
                    hand_world=hand_world+self.env.data.xmat[r.hands[h]].reshape(3,3)@(HAND_OFFSETS[h]-CENTERS[h])
                    desired_offset=hand_world-box-anchor_offset
                self.hand_targets[i,h]=hand_world
                # Keep grasp locations on the object while lowering the OBJECT.
                # Asking the state library for hands below the object selects
                # loss-of-contact states instead of controlled descent.
                hand_offsets.append(rotation.T@(desired_offset if self.stage in ('lift','transport','lower') else hand_world-box-anchor_offset))
            if self.dynamic and self.stage not in ('settle','complete','failed'):
                reward_root_quat=self.env.data.xquat[r.base].copy()
                if self.env.config.get('axial_carry') and not self.goal_steering and self.stage in ('transport','lower'):
                    wanted_yaw=self.env.config['robot_yaws_rad'][i]
                    reward_root_quat=np.array([np.cos(wanted_yaw/2),0.,0.,np.sin(wanted_yaw/2)])
                if self.continuous_heading:
                    wanted_yaw=self.desired_yaws[i]
                    reward_root_quat=np.array([np.cos(wanted_yaw/2),0.,0.,np.sin(wanted_yaw/2)])
                root_quat=torch.as_tensor(np.roll(reward_root_quat,-1),device=self.policy.device,dtype=torch.float32)[None]
                object_quat=np.array(self.env.config['box_geom_quaternion_wxyz'])*[1,-1,-1,-1]
                object_quat=object_quat/np.linalg.norm(object_quat)
                if self.env.parallel:
                    canonical=np.zeros(4);mujoco.mju_mulQuat(canonical,np.array([2**-.5,0,0,2**-.5]),object_quat);object_quat=canonical
                elif self.env.config.get('canonical_box_symmetry',False) and (np.cos(self.env.config['robot_yaws_rad'][i])<0 if self.env.config.get('axial_carry') else rotation[0,0]<0):
                    canonical=np.zeros(4);mujoco.mju_mulQuat(canonical,np.array([0.,0.,0.,1.]),object_quat)
                    object_quat=canonical
                if self.goal_steering and self.stage in ('transport','lower'):
                    # Follow actual box yaw while rewarding level roll/pitch.
                    box_heading=self.travel_yaw if self.env.config.get('box_heading_goal') else object_yaw
                    qyaw=np.array([np.cos(box_heading/2),0.,0.,np.sin(box_heading/2)])
                    rotated=np.zeros(4);mujoco.mju_mulQuat(rotated,qyaw,object_quat);object_quat=rotated
                object_quat=torch.as_tensor(np.roll(object_quat,-1),device=self.policy.device,dtype=torch.float32)[None]
                rotation_target=quat_to_tan_norm(quat_mul(quat_conjugate(root_quat,w_last=True),object_quat,w_last=True),w_last=True)[0]
                score,parts=self.reward(rotation.T@v,rel_target,np.array(hand_offsets),root_height,
                                        rotation.T@target_vel,rotation_target,world_rotation=rotation)
                score=self.navigation.score(parts,score,self.stage,i)
                yaw=np.arctan2(rotation[1,0],rotation[0,0])
                yaw_error=np.arctan2(np.sin(self.desired_yaws[i]-yaw),np.cos(self.desired_yaws[i]-yaw))
                yaw_target=np.clip(1.5*yaw_error,-.5,.5)
                heading=torch.exp(-((4*self.S[:,63]-yaw_target)/.35).square())
                if (self.continuous_heading or self.env.palm_controller) and self.stage in ('acquire','lift'):
                    score=score*(.6+.4*heading)
                    parts['yaw_rate']=heading
                if self.stage in ('transport','lower'):
                    if self.goal_steering:
                        # Steering is a separate feedback branch. Do not require
                        # the movement bank to already have the final heading.
                        score=score*(.85+.15*heading)
                        parts['yaw_rate']=heading
                        self.reward_diagnostics.update(heading_error_deg=float(np.degrees(yaw_error)),
                            assigned_role='forward' if i==0 else 'backward')
                    elif self.env.config.get('axial_carry'):
                        from axial_motion import axial_candidates
                        axial_valid,angle=axial_candidates(self.S,self.F,rotation_target,1. if i==0 else -1.)
                        before=int(self.reward_valid.sum())
                        self.reward_valid=self.reward_valid&axial_valid
                        posture_heading=torch.exp(-(angle/.25).square())
                        lateral=torch.exp(-((self.F[:,1]-float((rotation.T@v)[1]))/.05).square())
                        score=score*(.1+.9*posture_heading)*(.2+.8*heading)*(.2+.8*lateral)
                        parts.update(body_heading=posture_heading,yaw_rate=heading,lateral_speed=lateral)
                        self.reward_diagnostics.update(axial_candidates_before=before,
                            feasible_candidates=int(self.reward_valid.sum()),heading_error_deg=float(np.degrees(yaw_error)),
                            assigned_role='forward' if i==0 else 'backward')
                    else:score=score*(.6+.4*heading)
                if self.continuous_heading:
                    from heading_control import constrain_reward
                    actual_yaw_rate=float(ct['robots'][i]['angular_velocity_radps'][2])
                    score,self.reward_valid,extra_parts,extra_diag=constrain_reward(
                        self.S,self.F,score,self.reward_valid,rotation_target,
                        yaw_error,actual_yaw_rate,int(self.navigation.roles[i]),self.stage,lateral_limit=.25)
                    parts.update(extra_parts);self.reward_diagnostics.update(extra_diag)
                if hasattr(self,'bank_clearance'):
                    # Static state quality cannot guarantee the next real pose;
                    # use it together with measured clearance, not instead of it.
                    margin=.025
                    clearance=torch.exp(-(torch.relu(margin-self.bank_clearance)/.025).square())
                    score*=.005+.995*clearance
                    parts['geometry_clearance']=clearance
                    valid_clear=self.bank_clearance>=.002
                    self.reward_valid=valid_clear if self.reward_valid is None else self.reward_valid&valid_clear
                    self.reward_diagnostics['geometry_clear_candidates']=int(self.reward_valid.sum())
                # Official reward-weighted inference, but with B already cached.
                # All library rows participate; no online backward-network pass.
                temperature=max(self.temperature,40.) if self.stage in ('transport','lower') else self.temperature
                continuity=self.B_unit@torch.nn.functional.normalize(self.last_z[i],dim=0)
                prior_weight=self.env.config.get('z_prior',0.) if self.stage in ('transport','lower') else 0.
                valid=self.reward_valid
                exhausted=valid is not None and not bool(valid.any())
                selection_score=score
                if self.env.config.get('axial_carry') and not self.goal_steering and valid is not None and not exhausted:
                    # Multiplicative heading terms change the absolute score
                    # scale. Preserve selective inference instead of silently
                    # flattening softmax towards uniform over sparse support.
                    scale=score[valid].max().clamp_min(1e-8)
                    selection_score=score/scale
                    self.reward_diagnostics['selection_score_scale']=float(scale)
                logits=temperature*selection_score+prior_weight*continuity
                if valid is not None:logits=logits.masked_fill(~valid,-torch.inf)
                # Never silently restore forbidden states when coverage is poor.
                # With zero support retain the previous latent and report failure
                # of reward inference; this is not claimed to be a safe controller.
                prob=torch.zeros_like(score) if exhausted else torch.softmax(logits,dim=0)
                weight=prob*score.clamp_min(0)
                if self.continuous_heading or (self.goal_steering and self.stage in ('transport','lower')):
                    from goal_steering import supported_weights
                    normalized=score/score[valid].max().clamp_min(1e-8) if self.continuous_heading and bool(valid.any()) else score
                    if self.env.config.get('palm_mode_weight',0) and bool(valid.any()):
                        # Localize the reward mixture to compatible wrist poses;
                        # this changes only weights on cached B, never joint targets.
                        joints=[19,20,21,26,27,28]
                        best=int(score.masked_fill(~valid,-torch.inf).argmax())
                        delta=(self.S[:,joints]-self.S[best,joints])/.45
                        coherence=torch.exp(-delta.square().mean(-1))
                        factor=self.env.config['palm_mode_weight']
                        normalized=normalized*((1-factor)+factor*coherence)
                        parts['palm_mode_coherence']=coherence
                    weight,distribution=supported_weights(normalized,valid,temperature=16.,min_ess=self.env.config.get('min_ess',16.))
                    exhausted=distribution['no_feasible_candidates']
                    self.reward_diagnostics.update(distribution)
                inferred=self.last_z[i:i+1] if exhausted else self.policy.model.project_z(weight[None]@self.B)
                if self.stage=='transport' and self.env.config.get('reference_hold') and hasattr(self,'placement_guide'):
                    # Current-geometry pickup references, scored for a static
                    # carry at the commanded height. B was cached offline.
                    guide=self.hold_guide
                    static_score=torch.exp(-((guide['height']-self.height)/.045).square())
                    if hasattr(self,'guide_clearance'):
                        static_score*=torch.exp(-(torch.relu(.025-self.hold_clearance[i])/.025).square())
                    static_weight=torch.softmax(10*static_score,dim=0)*static_score
                    static_z=self.policy.model.project_z(static_weight[None]@guide['B'][i])
                    ratio=float(np.clip(np.linalg.norm(target_vel[:2])/self.effective_speed,0.,1.))
                    cruise=self.env.config.get('cruise_hold_mix',.35)
                    cruise=.35+(cruise-.35)*float(np.clip((np.linalg.norm(self.destination[:2]-box[:2])-.4)/.5,0.,1.))
                    hold_mix=cruise+(.85-cruise)*(1-ratio)
                    if self.env.config.get('feedback_hold') and np.linalg.norm(target_vel[:2])>.03 and not self.navigation.terminal_capture:
                        axis=target_vel[:2]/np.linalg.norm(target_vel[:2])
                        speed_error=float((v[:2]-self.context_root_velocity[i,:2])@axis)
                        hold_mix=float(np.clip(hold_mix-2.*speed_error,.10,.90))
                        self.reward_diagnostics['hold_speed_error_mps']=speed_error
                    if self.env.config.get('real_palm'):
                        hold_mix=min(hold_mix,self.env.config.get('palm_guide_cap',.25))
                    inferred=self.policy.model.project_z((1-hold_mix)*inferred+hold_mix*static_z)
                    self.reward_diagnostics['static_reference_mix']=hold_mix
                if self.goal_steering and (self.stage=='transport' or (self.continuous_heading and self.stage in ('acquire','lift','lower'))) and not exhausted:
                    from goal_steering import steering_weight
                    yaw_rate=float(np.array(ct['robots'][i]['angular_velocity_radps'])[2])
                    damping=self.env.config.get('heading_rate_damping',.25) if self.stage=='transport' else .25
                    if self.env.config.get('speed_tracking'):damping=.25+(damping-.25)*self.cruise_fraction
                    direction,blend,desired_rate=steering_weight(yaw_error,yaw_rate,self.env.config.get('steering_blend',.35),damping)
                    source=self.env.config.get('turn_source','official')
                    delta_turn=self.stage=='transport' and source=='delta'
                    if delta_turn:
                        # Antisymmetric steering increment removes the common
                        # transport component of the two published turn codes.
                        limit=self.env.config.get('turn_delta_limit',.25)
                        if self.env.config.get('speed_tracking'):limit=.25+(limit-.25)*self.cruise_fraction
                        blend=min(blend,limit)
                        turning=self.native_turn[1]-self.native_turn[-1]
                        actual_source='published_turn_delta'
                    elif self.stage=='transport' and source=='official':
                        turning=self.native_turn[direction]
                        # The measured right-turn response disturbed contact
                        # more than left turns in the loaded two-robot probe.
                        if direction<0:blend=min(blend,.20)
                        actual_source='published_transport_turn'
                    elif self.continuous_heading:
                        # Steering obeys the same heading/role/contact support as
                        # the main reward. It cannot introduce forward samples
                        # for the robot assigned to walk backward.
                        turn_score=normalized*(.2+.8*parts['heading_rate'])
                        turn_weight,turn_diag=supported_weights(turn_score,valid,16.,self.env.config.get('min_ess',16.))
                        turning=self.policy.model.project_z(turn_weight[None]@self.B)
                        self.reward_diagnostics['turn_forbidden_probability_mass']=float(turn_weight[~valid].sum())
                        self.reward_diagnostics['turn_effective_samples']=turn_diag['effective_samples']
                        actual_source='role_supported_reward'
                    elif self.env.config.get('turn_source','official')=='reward':
                        # Separate turn reward, with true rad/s and no heading gate.
                        turn_score=(self.S[:,82:84].clamp(0,1).prod(-1)*(-self.S[:,60]).clamp(0,1)*self.F[:,5].clamp(0,1)
                            *torch.exp(-((4*self.S[:,63]-.5*direction)/.30).square())
                            *torch.exp(-((self.F[:,3]-self.height)/.18).square()))
                        local_target=torch.as_tensor(rotation.T@v,device=score.device,dtype=score.dtype)
                        turn_motion=torch.exp(-((self.F[:,:2]-local_target[:2])/.20).square().sum(-1))
                        turn_score*=.15+.85*turn_motion
                        turn_valid=(self.S[:,82:84]>.5).all(-1)&(self.F[:,3]>.4)&(self.F[:,5]>.9)&(-self.S[:,60]>.9)
                        turn_weight,turn_diag=supported_weights(turn_score,turn_valid,10.,16.)
                        turning=self.policy.model.project_z(turn_weight[None]@self.B)
                        actual_source='reward'
                    else:
                        turning=self.native_turn[direction];actual_source='published_transport_turn'
                    self.reward_diagnostics['turn_source_actual']=actual_source
                    self.reward_diagnostics['turn_carry_cosine']=float(torch.nn.functional.cosine_similarity(inferred,turning).item())
                    if delta_turn and self.navigation.roles[i]<0:turning=turning*self.env.config.get('backward_turn_sign',1.)
                    inferred=self.policy.model.project_z(inferred+direction*blend*turning) if delta_turn else self.policy.model.project_z((1-blend)*inferred+blend*turning)
                    self.steering_diagnostics[i]={'blend':blend,'direction':direction,'desired_yaw_rate_radps':desired_rate,
                        'actual_yaw_rate_radps':yaw_rate,'source':actual_source}
                if self.anchor and not self.continuous_heading:
                    inferred=self.policy.model.project_z((1-self.anchor)*inferred+self.anchor*self._native()[i:i+1])
                if self.goal_steering and self.stage=='lower' and not self.preparing_placement and self.env.config.get('lower_anchor',0)>0:
                    lower_mix=self.env.config['lower_anchor']*min(1.,max(0.,(t-self.lower_descent_start)/1.))
                    inferred=self.policy.model.project_z((1-lower_mix)*inferred+lower_mix*self.native['lower_low'][i:i+1])
                if self.stage=='lower' and hasattr(self,'placement_guide'):
                    guide=self.placement_guide
                    lead=self.env.config.get('guide_height_lead',0.)
                    if self.env.config.get('balanced_lower_guide'):
                        tilt=float(np.degrees(np.arccos(np.clip(geom_up,-1.,1.))))
                        lead*=float(np.clip((15.-tilt)/15.,0.,1.))
                    guide_height=min(max(self.height-lead,float(guide['height'].min())),float(guide['height'].max()))
                    if self.env.config.get('balanced_lower_guide') and not self.preparing_placement:
                        # Correct the actual two box-end heights; unequal root
                        # heights alone need not imply unequal hand support.
                        end_offset=float(geom_rot[2,0]*(-1 if i==0 else 1)*self.env.config.get('grip_x_m',.23))
                        guide_height+=float(np.clip(-1.2*end_offset,-.15,.15))
                    elif self.env.config.get('cooperative_support') and not self.preparing_placement:
                        # Compensate unequal crouch progress from shared actual
                        # root heights without splitting the box height target.
                        guide_height+=float(np.clip(.4*(roots[1-i,2]-roots[i,2]),-.04,.04))
                    if self.preparing_placement:guide_height=min(max(self.height,float(guide['height'].min())),float(guide['height'].max()))
                    score_guide=torch.exp(-((guide['height']-guide_height)/.045).square())
                    if hasattr(self,'guide_clearance'):
                        score_guide*=torch.exp(-(torch.relu(.025-self.guide_clearance[i])/.025).square())
                    weight_guide=torch.softmax(10*score_guide,dim=0)*score_guide
                    latent_guide=self.policy.model.project_z(weight_guide[None]@guide['B'][i])
                    kinematic_guide=guide.get('metadata',{}).get('method','').startswith('offline collision-aware IK')
                    mix_start=self.stage_start if kinematic_guide else self.lower_descent_start
                    guide_mix=self.env.config.get('guide_mix',.8)*min(1.,max(0.,t-mix_start))
                    if self.env.config.get('real_palm'):
                        guide_mix=min(guide_mix,self.env.config.get('palm_lower_guide_cap',.85))
                    if self.preparing_placement and not kinematic_guide:guide_mix=min(guide_mix,.50)
                    if self.env.config.get('guided_retreat'):
                        # One smooth descent blend for both robots; a 15-degree
                        # threshold must not disable only one partner's crouch.
                        largest=float(np.max(np.abs(self.heading_errors)))
                        guide_mix*=1-.5*np.clip((largest-np.deg2rad(20))/np.deg2rad(30),0,1) if not self.env.config.get('capture_placement_frame') else 1.
                    elif self.retreat.active[i] or (self.continuous_heading and abs(yaw_error)>np.deg2rad(15)):
                        guide_mix=min(guide_mix,.15)
                    inferred=self.policy.model.project_z((1-guide_mix)*inferred+guide_mix*latent_guide)
                    self.reward_diagnostics['placement_guide_mix']=guide_mix
                    self.reward_diagnostics['placement_guide_height']=float((weight_guide*guide['height']).sum()/weight_guide.sum().clamp_min(1e-12))
                inferred=self.policy.model.project_z(.55*self.last_z[i:i+1]+.45*inferred)
                if self.stage in ('acquire','lift') and self.env.config.get('pickup_z_angle',np.pi)<np.pi:
                    cosine=torch.nn.functional.cosine_similarity(inferred,self.last_z[i:i+1]).clamp(-1,1)
                    angle=torch.acos(cosine);limit=self.env.config['pickup_z_angle']
                    mix=(limit/angle.clamp_min(limit)).item()
                    inferred=self.policy.model.project_z((1-mix)*self.last_z[i:i+1]+mix*inferred)
                if self.stage in ('transport','lower'):
                    cosine=torch.nn.functional.cosine_similarity(inferred,self.last_z[i:i+1]).clamp(-1,1)
                    angle=torch.acos(cosine)
                    limit=self.env.config.get('transport_z_angle',np.pi) if self.stage=='transport' else .08
                    mix=(limit/angle.clamp_min(limit)).item()
                    inferred=self.policy.model.project_z((1-mix)*self.last_z[i:i+1]+mix*inferred)
                new_z.append(inferred)
                mixture=weight/weight.sum().clamp_min(1e-12)
                rewards.append({k:float((value*mixture).sum()) for k,value in parts.items()} | {'max':float(score.max()),
                                'effective_samples':float(1/mixture.square().sum()) if not exhausted else 0.,
                                'selected_box_z':float(mixture@self.F[:,3]),'selected_root_z':float(mixture@self.F[:,4]),
                                'selected_root_velocity':(mixture@self.F[:,:3]).cpu().tolist(),
                                'selected_object_velocity':(mixture@self.S[:,73:76]).cpu().tolist(),
                                'selected_object_velocity_world':((mixture@self.S[:,73:76])@torch.as_tensor(rotation.T,device=score.device,dtype=score.dtype)).cpu().tolist(),
                                'no_feasible_candidates':exhausted,
                                'forbidden_probability_mass':float(prob[~valid].sum()) if valid is not None else 0.,
                                **self.reward_diagnostics})
            else:new_z.append(self._native()[i:i+1])
            target_xy=self.destination[:2] if self.stage in ('transport','lower','release') else box[:2]
            if self.stage=='lower' and self.env.config.get('lower_goal_gain',1.)!=1.:
                delta=self.env.config['lower_goal_gain']*(self.destination[:2]-box[:2])
                target_xy=box[:2]+delta*min(1.,.5/max(float(np.linalg.norm(delta)),1e-6))
            if self.goal_steering and self.stage=='transport':
                delta=self.destination[:2]-box[:2]
                dist=float(np.linalg.norm(delta))
                lookahead=min(self.env.config.get('goal_lookahead',.6),max(dist,self.env.config.get('actor_goal_margin',.45)))
                # The actor's learned goal deadband can stop ~30 cm early. Its
                # rolling subgoal stays ahead until the REAL goal is captured.
                # Completion, reward speed and placement always use the real goal.
                target_xy=self.destination[:2] if self.arrival_capture else box[:2]+delta*lookahead/max(dist,1e-6)
                if self.env.config.get('terminal_feedback'):target_xy=self.actor_subgoal
            elif self.env.config.get('axial_carry') and self.stage=='transport':
                delta=self.destination[:2]-box[:2]
                target_xy=box[:2]+delta*min(1.,self.env.config.get('goal_lookahead',.6)*heading_scale/max(np.linalg.norm(delta),1e-6))
            if self.stage=='transport':target_xy=self.navigation.actor_targets[i,:2]
            targets.append(np.r_[target_xy,self.height].tolist())
        z=torch.cat(new_z)
        self.last_z_change=(1-torch.nn.functional.cosine_similarity(z,self.last_z)).cpu().tolist()
        self.last_z=z;self.last_reward={'stage':self.stage,'height_target':self.height,'velocity_targets':self.velocity_targets.tolist(),
             'shared_box_velocity_target_world_mps':self.shared_box_velocity.tolist(),
             'continuous_heading':self.continuous_heading,
             'heading_errors_deg':np.degrees(self.heading_errors).tolist(),
             'desired_heading_world_deg':np.degrees(self.desired_yaws).tolist(),'steering':[dict(x) for x in self.steering_diagnostics],
             'placement_preparation':self.preparing_placement,
             'contact_retreat':self.retreat.diagnostics(),
             'actor_object_targets_m':targets,
             'vertical_force_targets_N':self.vertical_force_targets.tolist(),
             'allocated_hand_force_N':self.allocated_forces.tolist(),
             'force_target_N_per_hand':self.force_target,'rewards':rewards,'z_cosine_change':self.last_z_change}
        if self.mass_adaptive:self.last_reward['mass_grasp']={**self.env.mass_grasp,'ready_time_s':self.grasp_ready_time,
            'arm_feedback_force_N':self.mass_feedback_force.tolist()}
        if hasattr(self,'cooperative_support'):self.last_reward['cooperative_support']=self.cooperative_support.diagnostics
        self.last_reward['speed_tracking']=dict(self.speed_diagnostics)
        self.last_reward['goal_navigation' if self.goal_mode else 'path_tracking']=dict(self.navigation.diagnostics)
        return {'latents':z,'object_targets_m':targets}

    def cooperative_feedback(self,env,index,torque):
        # One shared wrench objective during lowering; do not add a second
        # position force which the force-tracking integral would cancel.
        base=self.wrench_feedback(env,index,torque) if self.stage=='lower' else self.mass_grasp_feedback(env,index,torque)
        supported=self.cooperative_support.feedback(env,index,base,self)
        return self.cooperative_support.palm_contact_compliance(env,index,supported,self)

    def calibrated_grasp_feedback(self,env,index,torque):
        return env.calibrated_grasp.motor_feedback(self,index,torque)

    def palm_feedback(self,env,index,torque):
        return env.palm_controller.feedback(self,index,torque)

    def mass_grasp_feedback(self,env,index,torque):
        # Compose with the existing placement/release controller. No forces are
        # applied to the box or floating base, only bounded arm motor torques.
        out=self.placement_xy_feedback(env,index,torque)
        blend=env.config.get('grasp_arm_blend',0.);limit=env.config.get('grasp_arm_limit',16.)
        if not self.mass_adaptive or blend==0:return out
        if self.stage not in ('acquire','lift','transport','lower'):return out
        r=env.robots[index];box=env.data.xpos[env.box_body]
        R=settled_frame.rotation(env)
        sensed=np.array(env.contacts()['hand_force_on_box_N'])
        for h,b in enumerate(r.hands):
            self.mass_feedback_force[index,h]=0
            if env.data.time-self.last_hand_contact[index,h]>1.:continue
            point=env.data.xpos[b]+env.data.xmat[b].reshape(3,3)@HAND_OFFSETS[h]
            offset=self.grasp_offsets[index,h].copy()
            if env.config.get('grasp_handle_target'):
                fraction=np.clip((env.data.time-self.grasp_since[index,h])/.7,0,1)
                wanted=np.array([(-1 if index==0 else 1)*env.config.get('grip_x_m',.19),
                    (1 if h==0 else -1)*(1 if index==0 else -1)*(env.config['box_size_m'][1]/2+.025),.035])
                offset=(1-fraction)*offset+fraction*wanted
            target=box+R@offset
            target[2]+=np.clip(self.height-box[2],-.025,.045)
            error=target-point
            if np.linalg.norm(error)>.20:continue
            jac=np.zeros((3,env.model.nv));jr=np.zeros_like(jac)
            mujoco.mj_jac(env.model,env.data,jac,jr,point,b)
            normal=R[:,1]*(1 if h==0 else -1)*(1 if index==0 else -1)
            compression=-float(sensed[index,h]@normal)
            force=600*error-20*(jac@env.data.qvel-self.context_box_velocity)
            force-=np.clip(self.force_target+.3*(self.force_target-compression),0,35)*normal
            force[2]+=self.vertical_force_targets[index,h]
            force=np.clip(force,[-45,-45,-35],[45,45,45])
            self.mass_feedback_force[index,h]=force
            arm=np.arange(15+7*h,22+7*h)
            actual=env.data.xmat[b].reshape(3,3);desired=R@self.grasp_rotations[index,h]
            orient=.5*sum(np.cross(actual[:,k],desired[:,k]) for k in range(3))
            moment=np.clip(3*orient-.2*(jr@env.data.qvel),-2,2)
            servo=env.data.qfrc_bias[r.dof[arm]]+jac[:,r.dof[arm]].T@force+jr[:,r.dof[arm]].T@moment-.15*env.data.qvel[r.dof[arm]]
            out[arm]+=np.clip(blend*(servo-out[arm]),-limit,limit)
        return out

    def _native(self):
        name={'acquire':'lift_low','lift':'hold','transport':'transport_slow','lower':'lower_low','release':'place'}.get(self.stage)
        return self.native[name] if name else self.policy.latents

    def reward(self, velocity,relative,hand_offsets,root_height,object_velocity,rotation_target,world_rotation=None):
        S,F=self.S,self.F;dev=S.device
        self.reward_valid=None;self.reward_diagnostics={}
        tensor=lambda x:torch.as_tensor(x,device=dev,dtype=torch.float32)
        exp=lambda error:torch.exp(-error.square().mean(dim=-1))
        parts={
            'speed':exp((F[:,:3]-tensor(velocity)) / tensor([.22,.22,.18])),
            'formation':exp((S[:,64:67]-tensor(relative)) / tensor([.20,.17,.20])),
            'hands':exp((S[:,90:96]-tensor(hand_offsets.reshape(-1)))/.16),
            'height':torch.exp(-((F[:,3]-self.height)/.16).square()),
            'posture':torch.exp(-((F[:,4]-root_height)/.20).square())*(-S[:,60]).clamp(0,1),
            'box_upright':F[:,5].clamp(0,1),
            'contact':S[:,82:84].mean(-1).clamp(0,1),
            'object_speed':exp((S[:,73:76]-tensor(object_velocity))/tensor([.15,.15,.10])),
            'orientation':exp((S[:,67:73]-rotation_target)/.35),
        }
        weights={'speed':.12,'formation':.12,'hands':.18,'height':.20,'posture':.12,'box_upright':.12,'contact':.14,'object_speed':0.,'orientation':0.}
        if self.stage=='acquire':weights.update(height=.10,contact=.25,hands=.23,speed=.04)
        if self.env.palm_controller and self.stage in ('acquire','lift'):
            parts['posture']=torch.exp(-((F[:,4]-root_height)/.09).square())*(-S[:,60]).clamp(0,1)
            weights.update(posture=.8,hands=.3,orientation=.15)
        if self.stage=='transport':
            parts['speed']=torch.exp(-((F[:,:2]-tensor(velocity[:2]))/tensor([.10,.10])).square().sum(-1))
            parts['object_speed']=torch.exp(-((S[:,73:75]-tensor(object_velocity[:2]))/.12).square().sum(-1))
            weights.update(speed=.45,object_speed=.20,height=.25,formation=.10,orientation=.12)
            if self.env.config.get('coordinated_motion'):
                # Full 3-D coordinate conversion keeps world horizontal speed
                # meaningful when the root tilts; local XY slicing does not.
                R=tensor(np.eye(3) if world_rotation is None else world_rotation)
                object_world=S[:,73:76]@R.T
                target_world=tensor(object_velocity)@R.T
                parts['object_speed']=torch.exp(-((object_world-target_world)/tensor([.12,.12,.10])).square().sum(-1))
                weights.update(speed=.25,object_speed=.65)
        if self.stage=='lift':weights.update(orientation=.15)
        if self.stage=='lower':
            parts['height']=torch.exp(-((F[:,3]-self.height)/.09).square())
            parts['posture']=torch.exp(-((F[:,4]-root_height)/.13).square())*(-S[:,60]).clamp(0,1)
            weights.update(speed=.08,formation=.08,hands=.12,height=.25,posture=.12,box_upright=.10,contact=.12,object_speed=.12,orientation=.15)
            if self.env.config.get('lower_pose_feedback') and not self.preparing_placement and hasattr(self,'pickup_joints') and hasattr(self,'lower_start_joints'):
                fraction=np.clip((self.lower_box_start-self.height)/max(self.lower_box_start-(self.ground_height+.07),.05),0,1)
                index=self.reward_robot_index
                target_joints=(1-fraction)*self.lower_start_joints[index]+fraction*self.pickup_joints[index]
                parts['lower_leg_pose']=exp((S[:,:12]-tensor(target_joints[:12]))/.35)
                weights.update(lower_leg_pose=.8,posture=.3)
            if self.preparing_placement:weights.update(speed=.7,formation=.7,height=.4,object_speed=.5,posture=.2)
            if self.env.config.get('smooth_lower'):
                parts['height']=torch.exp(-((F[:,3]-self.height)/.16).square())
        if self.stage=='release':parts['contact']=1-parts['contact']
        if self.env.config.get('goal_reward') and self.stage in ('lower','release'):
            parts['object_rotation_speed']=torch.exp(-((S[:,76:79]/.30).square().sum(-1)))
            weights['object_rotation_speed']=.15
            if self.stage in ('lower','release'):
                # Ground placement is a terminal near-goal state. Do not
                # reward maintaining the CURRENT nonzero goal error.
                parts['near_goal']=torch.exp(-((S[:,79:82]/.35).square().sum(-1)))
                weights['near_goal']=.20
            parts['box_upright']=torch.exp(-((1-F[:,5].clamp(-1,1))/.05).square())
            weights['box_upright']=.20
            if self.stage=='lower':
                parts['speed']=torch.exp(-((F[:,:2]-tensor(velocity[:2]))/.12).square().sum(-1))
                parts['object_speed']=exp((S[:,73:76]-tensor(object_velocity))/tensor([.10,.10,.10]))
                weights.update(speed=.25,object_speed=.30)
        if self.stage=='lower' and self.retreat.active[self.reward_robot_index]:
            parts['retreat_speed']=torch.exp(-((F[:,:2]-tensor(velocity[:2]))/.07).square().sum(-1))
            weights.update(retreat_speed=1.2,formation=.3,object_speed=.4,hands=.25,contact=.25)
        if self.env.config.get('real_palm') and self.stage in ('acquire','lift','transport','lower'):
            i=self.reward_robot_index;local_R=tensor(np.eye(3) if world_rotation is None else world_rotation)
            box_R=settled_frame.rotation(self.env)
            desired=torch.stack([local_R.T@tensor(-((1 if h==0 else -1)*(1 if i==0 else -1))*box_R[:,1]) for h in range(2)])
            theta=torch.acos((self.palm_bank_normals*desired[None]).sum(-1).clamp(-1,1))
            parts['palm_parallel']=torch.exp(-(theta/np.deg2rad(15)).square()).amin(-1)
            weights['palm_parallel']=self.env.config.get('palm_alignment_weight',.1)
            delta=self.palm_bank_offsets-tensor(self.physical_palm_targets[i])[None]
            parts['palm_position']=torch.exp(-(delta/.06).square().sum(-1)).amin(-1)
            parts['palm_face_pair']=parts['palm_parallel']*parts['palm_position']
            weights['palm_position']=self.env.config.get('palm_position_weight',.6)
            weights['palm_face_pair']=.5*self.env.config.get('palm_position_weight',.6)
            if self.env.config.get('palm_visibility_weight',0):
                gap=self.palm_mesh_gaps
                blocked=torch.relu(gap[:,:,0]-gap[:,:,1:].amin(-1)+.001)
                parts['palm_visible']=torch.exp(-(blocked/.01).square()).amin(-1)
                parts['palm_surface']=torch.exp(-(gap[:,:,0]/.04).square()).amin(-1)
                parts['palm_contact_geometry']=parts['palm_visible']*parts['palm_surface']
                ramp=float(np.clip((self.env.data.time-self.stage_start)/3.,0.,1.)) if self.stage=='transport' else .25 if self.stage=='lower' else 0.
                weights['palm_contact_geometry']=ramp*self.env.config['palm_visibility_weight']
            if self.env.config.get('palm_twist_deg') is not None:
                angle=np.deg2rad(self.env.config['palm_twist_deg'])
                tangent=box_R@np.array([np.cos(angle)*(1 if i==0 else -1),0.,-np.sin(angle)])
                wanted=local_R.T@tensor(tangent)
                cosine=(self.palm_bank_rotations[:,:,:,0]*wanted[None,None]).sum(-1).clamp(-1,1)
                parts['palm_twist']=torch.exp(-((1-cosine)/.12).square()).amin(-1)
                weights['palm_twist']=.6
            if self.stage in ('lift','transport','lower'):
                parts['box_level']=torch.exp(-((1-F[:,5].clamp(-1,1))/.025).square())
                omega_target=np.clip(2*np.cross(box_R[:,2],np.array([0.,0.,1.])),-.4,.4)
                parts['level_rate']=torch.exp(-((S[:,76:79]-local_R.T@tensor(omega_target))/.25).square().sum(-1))
                weights.update(box_level=.35,level_rate=.25)
            self.reward_diagnostics['palm_bank_within_20deg']=int((theta.amax(-1)<np.deg2rad(20)).sum())
        score=sum(weights[k]*parts[k] for k in weights)/sum(weights.values())
        score*=(-S[:,60]).clamp(0,1)
        if self.env.palm_controller and self.stage in ('acquire','lift'):
            self.reward_valid=(F[:,4]>.28)&(F[:,4]<root_height+.10)&(-S[:,60]>.80)&((F[:,3]-self.height).abs()<.15)
            self.reward_diagnostics={'feasible_candidates':int(self.reward_valid.sum()),'squat_height_target_m':float(root_height)}
        if self.stage in ('transport','lower'):
            # Exclude non-carry states instead of letting fast dropped-box
            # states trade off against grasp quality in an additive reward.
            valid=(S[:,82:84]>.5).all(-1)&(F[:,5]>.90)&(-S[:,60]>.90)
            if self.stage=='transport':valid=valid&(F[:,3]>.40)&(F[:,4]>.62)&(S[:,75].abs()<.18)
            else:
                valid=valid&(S[:,75]<.04)&(S[:,75]>-.25)
                if not self.env.config.get('smooth_lower'):valid=valid&((F[:,3]-self.height).abs()<.13)
            if self.env.config.get('coordinated_motion'):
                from motion_constraints import directional_candidates
                R=tensor(np.eye(3) if world_rotation is None else world_rotation)
                object_world=S[:,73:76]@R.T
                target_world=tensor(object_velocity)@R.T
                direction_valid,diagnostics=directional_candidates(object_world,target_world,self.stage)
                if self.stage=='transport':
                    # Higher speed priority must not buy an incompatible box
                    # height or tilted carry pose. Same 20-degree tilt bound as
                    # the physical assessment; height band is +/- 12 cm.
                    valid=valid&((F[:,3]-self.height).abs()<=.12)&(F[:,5]>=np.cos(np.deg2rad(20)))&(-S[:,60]>=np.cos(np.deg2rad(20)))
                base_count=int(valid.sum())
                rejected=int((valid&~direction_valid).sum())
                valid=valid&direction_valid
                if self.goal_steering:
                    # Keep physical carrying constraints, soften exact height,
                    # orientation and lateral-speed targets instead of starving B.
                    valid=(S[:,82:84]>.5).all(-1)&(F[:,5]>.90)&(-S[:,60]>.90)
                    if self.stage=='transport':valid &= (F[:,3]>.40)&(F[:,4]>.58)&(S[:,75].abs()<.25)
                    else:
                        valid &= (S[:,75]<.04)&(S[:,75]>-.25)
                        valid &= (F[:,3]-self.height).abs()<.13
                    valid &= direction_valid
                    base_count=int(valid.sum());rejected=0
                if self.env.config.get('body_clearance_reward'):
                    # Reward physically separated body/box states, not just
                    # a distant nominal formation mixed with close-body poses.
                    gap=self.env.config['box_size_m'][0]/2+.14
                    if self.stage=='lower':gap+=.06*np.clip((.65-self.height)/.5,0,1)
                    spacing=torch.linalg.vector_norm(S[:,64:66],dim=-1)
                    clearance=torch.exp(-(torch.relu(gap-spacing)/.04).square())
                    score=score*(.03+.97*clearance)
                    if self.stage=='transport':
                        score*=.02+.98*torch.exp(-((F[:,3]-self.height)/.12).square())
                    parts['body_clearance']=clearance
                    diagnostics['requested_body_box_spacing_m']=float(gap)
                self.reward_valid=valid
                self.reward_diagnostics={**diagnostics,'grasp_candidates':base_count,'feasible_candidates':int(valid.sum()),
                    'direction_rejected_grasp_candidates':rejected}
            elif valid.sum()>=16:score=score*valid
        return score,parts

    def release_compliance(self,env,index,torque):
        if self.env.config.get('crouch_release') or self.env.config.get('retreat_release'):
            if self.stage not in ('release','complete'):return torque
            elapsed=env.data.time-self.release_start_time
        else:
            if self.stage!='release' or env.data.time-self.stage_start>1.:return torque
            elapsed=env.data.time-self.stage_start
        r=env.robots[index];out=torque.copy();fraction=np.clip((elapsed-.1)/.5,0,1)
        fraction=fraction*fraction*(3-2*fraction)
        for h,b in enumerate(r.hands):
            arm=np.arange(15+7*h,22+7*h)
            point=env.data.xpos[b]+env.data.xmat[b].reshape(3,3)@HAND_OFFSETS[h]
            J=np.zeros((3,env.model.nv));Jr=np.zeros_like(J)
            mujoco.mj_jac(env.model,env.data,J,Jr,point,b)
            target=self.release_points[index,h]+.10*fraction*self.release_normals[index,h]
            if self.env.config.get('retreat_release') and self.release_move:
                target=target+env.data.xpos[r.base]-self.release_root_positions[index]
            force=np.clip(160*(target-point)-10*(J@env.data.qvel),-25,25)
            R=env.data.xmat[b].reshape(3,3);desired=self.release_rotations[index,h]
            error=.5*sum(np.cross(R[:,k],desired[:,k]) for k in range(3))
            moment=2*error-.15*(Jr@env.data.qvel)
            out[arm]=env.data.qfrc_bias[r.dof[arm]]+J[:,r.dof[arm]].T@force+Jr[:,r.dof[arm]].T@moment-.1*env.data.qvel[r.dof[arm]]
        return out

    def placement_xy_feedback(self,env,index,torque):
        """Bounded arm-motor correction for shared-object horizontal drift.

        Adds no vertical command and never writes object/root forces or states.
        The frozen policy remains responsible for balance and descent.
        """
        if self.stage=='release' or (self.stage=='complete' and env.config.get('crouch_release')):return self.release_compliance(env,index,torque)
        if self.stage!='lower':return torque
        box=env.data.xpos[env.box_body]
        error=self.destination[:2]-box[:2]
        desired=np.r_[np.clip(40*error-6*self.context_box_velocity[:2],-8.,8.),0.]
        out=torque.copy();r=env.robots[index]
        for h,b in enumerate(r.hands):
            if not env.contacts()['hand_contact'][index][h]:continue
            point=env.data.xpos[b]+env.data.xmat[b].reshape(3,3)@HAND_OFFSETS[h]
            J=np.zeros((3,env.model.nv));Jr=np.zeros_like(J)
            mujoco.mj_jac(env.model,env.data,J,Jr,point,b)
            arm=np.arange(15+7*h,22+7*h)
            out[arm]+=np.clip(J[:,r.dof[arm]].T@desired,-3.,3.)
        if env.config.get('lower_wrench_feedback'):out=self.wrench_feedback(env,index,out)
        return out

    def placement_servo(self,env,index,torque):
        """Actual arm motors lower held grasp points; legs remain under I-BFM.

        Captured grasp offsets avoid a hand-model-specific reach assumption.
        This optional impedance layer never writes root/object poses or forces.
        """
        if self.stage=='release' or (self.stage=='complete' and env.config.get('crouch_release')):return self.release_compliance(env,index,torque)
        if self.stage!='lower' or self.preparing_placement:return torque
        r=env.robots[index];out=torque.copy();box=env.data.xpos[env.box_body]
        R=settled_frame.rotation(env)
        yaw=self.lower_box_yaw;c,s=np.cos(yaw),np.sin(yaw)
        target_R=np.array([[c,-s,0],[s,c,0],[0,0,1.]])
        desired_box=np.r_[box[:2]+np.clip(self.destination[:2]-box[:2],-.05,.05),self.height]
        ramp=min(1.,max(0.,(env.data.time-self.lower_descent_start)/1.))
        for h,b in enumerate(r.hands):
            arm=np.arange(15+7*h,22+7*h)
            point=env.data.xpos[b]+env.data.xmat[b].reshape(3,3)@HAND_OFFSETS[h]
            J=np.zeros((3,env.model.nv));Jr=np.zeros_like(J)
            mujoco.mj_jac(env.model,env.data,J,Jr,point,b)
            desired=desired_box+target_R@self.lower_grip_offsets[index,h]
            normal=target_R[:,1]*np.sign(self.lower_grip_offsets[index,h,1])
            force=np.array([80.,80.,160.])*(desired-point)-np.array([8.,8.,12.])*(J@env.data.qvel)
            force-=4.*normal
            force[2]+=self.vertical_force_targets[index,h]
            force=np.clip(force,[-20,-20,-30],[20,20,30])
            current=env.data.xmat[b].reshape(3,3);wanted=target_R@self.lower_grip_rotations[index,h]
            angle=.5*sum(np.cross(current[:,k],wanted[:,k]) for k in range(3))
            moment=np.clip(3*angle-.2*(Jr@env.data.qvel),-1.5,1.5)
            arm_torque=env.data.qfrc_bias[r.dof[arm]]+J[:,r.dof[arm]].T@force+Jr[:,r.dof[arm]].T@moment
            out[arm]+=ramp*np.clip(arm_torque-torque[arm],-5.,5.)
        return out

    def impedance(self, env, index, torque):
        if not self.grasp_active or self.stage not in ('lift','transport','lower'):
            return torque
        r=env.robots[index];result=torque.copy()
        rotation=settled_frame.rotation(env)
        force=np.array(env.contacts()['hand_force_on_box_N'])
        for h,body in enumerate(r.hands):
            point=env.data.xpos[body]+env.data.xmat[body].reshape(3,3)@HAND_OFFSETS[h]
            jac=np.zeros((3,env.model.nv));rotjac=np.zeros_like(jac)
            mujoco.mj_jac(env.model,env.data,jac,rotjac,point,body)
            vel=jac@env.data.qvel
            normal=rotation[:,1]*(1 if h==0 else -1)*(1 if index==0 else -1)
            normal_load=-force[index,h]@normal
            feed=np.clip(self.force_target+.3*(self.force_target-normal_load),0,18)
            wrench=220*(self.hand_targets[index,h]-point)-12*(vel-self.velocity_targets[index])-feed*normal
            wrench[2]+=self.vertical_force_targets[index,h]
            wrench=np.clip(wrench,-35,35)
            arm=np.arange(15+7*h,22+7*h)
            result[arm]=.25*torque[arm]+jac[:,r.dof[arm]].T@wrench
        return result

    def residual_force_feedback(self,env,index,torque):
        """Bounded motor-only correction around the frozen policy's PD torque.

        No root/object forces, inverse pose writing or attachment constraints.
        Correct vertical grasp height and differential load; leave walking to pi.
        """
        if self.stage not in ('lift','transport','lower'):return torque
        r=env.robots[index];result=torque.copy()
        for h,body in enumerate(r.hands):
            point=env.data.xpos[body]+env.data.xmat[body].reshape(3,3)@HAND_OFFSETS[h]
            jac=np.zeros((3,env.model.nv));rotjac=np.zeros_like(jac)
            mujoco.mj_jac(env.model,env.data,jac,rotjac,point,body)
            velocity=jac@env.data.qvel
            error=self.hand_targets[index,h]-point
            wrench=np.array([15.,15.,65.])*error-np.array([2.,2.,5.])*(velocity-self.velocity_targets[index])
            wrench=np.clip(wrench,[-6,-6,-10],[6,6,10])
            arm=np.arange(15+7*h,22+7*h)
            residual=jac[:,r.dof[arm]].T@wrench
            result[arm]+=np.clip(residual,-2.,2.)
        return result

    def grip_load_guard(self,env,index,torque):
        """Relax excessive compression through arm motors; no object forces."""
        if self.stage not in ('lower','release'):return torque
        forces=np.array(env.contacts()['hand_force_on_box_N']);r=env.robots[index];result=torque.copy()
        for h,body in enumerate(r.hands):
            point=env.data.xpos[body]+env.data.xmat[body].reshape(3,3)@HAND_OFFSETS[h]
            normal=point-env.data.xpos[env.box_body];normal[2]=0
            normal/=max(np.linalg.norm(normal),1e-6)
            compression=-forces[index,h]@normal
            if compression<=20:continue
            jac=np.zeros((3,env.model.nv));rotjac=np.zeros_like(jac)
            mujoco.mj_jac(env.model,env.data,jac,rotjac,point,body)
            wrench=min(.7*(compression-20),40)*normal
            arm=np.arange(15+7*h,22+7*h)
            result[arm]+=np.clip(jac[:,r.dof[arm]].T@wrench,-3.,3.)
        return result

    def allocate_wrench(self,ct,velocity):
        """One desired object wrench, shared among four real contact locations."""
        if self.stage not in ('transport','lower'):return np.zeros((2,2,3))
        env=self.env;box=np.array(ct['object']['position_m']);v=np.array(ct['object']['linear_velocity_mps'])
        omega=np.array(ct['object']['angular_velocity_radps']);R=np.array(ct['object']['geometry_rotation_world'])
        floor=sum(p['force_on_box_N'][2] for p in ct['contacts']['pairs'] if p['other_geom']=='floor')
        force=env.config['box_mass_kg']*.7*(velocity-v)
        force[2]+=max(0,env.config['box_mass_kg']*9.81-floor)+5*(self.height-box[2])
        force[2]=np.clip(force[2],0,2*env.config['box_mass_kg']*9.81)
        moment=1.5*np.cross(R[:,2],np.array([0.,0.,1.]))-.15*omega;moment[2]=0
        G=np.zeros((6,12));squeeze=np.zeros(12)
        for i,r in enumerate(env.robots):
            for h,b in enumerate(r.hands):
                k=2*i+h;point=env.data.xpos[b]+env.data.xmat[b].reshape(3,3)@HAND_OFFSETS[h]
                contacts=[p['position_m'] for p in ct['contacts']['pairs'] if p['robot_index']==i and p['hand_index']==h]
                if contacts:point=np.mean(contacts,axis=0)
                arm=point-box;x,y,z=arm
                G[:3,3*k:3*k+3]=np.eye(3);G[3:,3*k:3*k+3]=[[0,-z,y],[z,0,-x],[-y,x,0]]
                normal=arm.copy();normal[2]=0;normal/=max(np.linalg.norm(normal),1e-6)
                squeeze[3*k:3*k+3]=-10*normal
        inverse=np.linalg.pinv(G,rcond=1e-3)
        value=inverse@np.r_[force,moment]+(np.eye(12)-inverse@G)@squeeze
        return np.clip(value.reshape(2,2,3),-25,25)

    def wrench_feedback(self,env,index,torque):
        """Low gain PI force correction through the actual arm motors only."""
        if self.stage not in ('transport','lower','release'):
            self.force_integral[index]=0;return torque
        if self.force_filter_step!=env.physics_steps:
            sensed=np.array(env.contacts()['hand_force_on_box_N'])
            alpha=1-np.exp(-env.model.opt.timestep/.03)
            self.filtered_forces+=alpha*(sensed-self.filtered_forces)
            self.force_filter_step=env.physics_steps
        r=env.robots[index];result=torque.copy();contact=env.contacts()['hand_contact']
        ramp=min(1.,max(0,(env.data.time-self.stage_start)/.5))
        for h,b in enumerate(r.hands):
            arm=np.arange(15+7*h,22+7*h)
            if not contact[index][h]:self.force_integral[index,arm]*=.97;continue
            point=env.data.xpos[b]+env.data.xmat[b].reshape(3,3)@HAND_OFFSETS[h]
            jac=np.zeros((3,env.model.nv));jr=np.zeros_like(jac)
            mujoco.mj_jac(env.model,env.data,jac,jr,point,b)
            error=np.clip(self.allocated_forces[index,h]-self.filtered_forces[index,h],-25,25)
            correction=jac[:,r.dof[arm]].T@error
            self.force_integral[index,arm]=np.clip(self.force_integral[index,arm]+2*env.model.opt.timestep*correction,-2.5,2.5)
            result[arm]+=ramp*np.clip(.15*correction+self.force_integral[index,arm],-3,3)
        return result
