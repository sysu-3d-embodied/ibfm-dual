"""Official align/lower/place latent schedule with shared-ct correction.

All motion is produced by the frozen policy and normal joint PD. The actual
MuJoCo floor reaction, not a target height, permits release. No IK or forces
on the object/root, no joint pose override, no legacy lowering reference.
"""
import numpy as np
import torch
import joblib
from environment import REPO, HAND_OFFSETS
from contact_retreat import ContactRetreat, measured_body_contact


class OfficialPlacement:
    def __init__(self,c):
        self.c=c;self.e=c.env;self.p=c.policy
        self.dt=1/self.e.config['coordination_hz']
        folder=REPO/'tasks/carry_box/latents'
        self.skills={name:torch.as_tensor(joblib.load(folder/f'z_{name}.pkl'),
                     device=self.p.device,dtype=c.S.dtype).reshape(1,-1)
                     for name in ('align','lower','place','hold','lower_low','place_low','place_mid','place_high')}
        self.started=None;self.floor_stable=0.;self.released_stable=0.
        self.lowering_started=None;self.spacing_stable=0.
        self.mode=self.e.config.get('official_placement_mode','standoff')
        self.diagnostics={}
        self.xy_paused=False
        self.pause_radius=float(self.e.config['goal_xy_tolerance_m'])
        self.resume_radius=self.pause_radius
        self.resume_since=None
        self.release_since=None
        self.last_lower_tick=None
        self.active_lower_s=0.
        self.height_reference=None
        self.xy_integral=np.zeros(2)
        self.placement_trace=[]
        self.unloaded_withdrawal=False
        self.body_retreat=ContactRetreat(speed=.032,max_distance=.02,measured_only=True)
        self.retreat_velocity=np.zeros((2,2))
        self.contact_trace=[]
        self.retreat_decisions=[]
        self.descent_speed=0.
        self.last_palm_contact=np.full((2,2),-10.)
        self.support_filtered=np.zeros((2,2,3))
        self.normal_filtered=np.zeros((2,2))
        self.support_sample_t=None
        self.descent_diagnostics={}
        self.floor_touch_event=None
        self.release_anchor=None
        self.leveling=False
        self.e.placement_contact_sensor=self.observe_body_contacts

    def observe_body_contacts(self,contacts):
        if self.c.stage not in ('lower','release'):return
        e=self.e
        t=float(e.data.time)
        if self.c.stage=='lower' and self.floor_touch_event is None:
            self.capture_floor_touch(contacts,t)
        if self.support_sample_t is None:
            self.support_sample_t=t
        elif t>self.support_sample_t:
            alpha=1.-np.exp(-(t-self.support_sample_t)/.15)
            self.support_filtered+=alpha*(np.asarray(contacts['hand_force_on_box_N'])-self.support_filtered)
            self.normal_filtered+=alpha*(np.asarray(contacts['hand_normal_contact_load_N'])-self.normal_filtered)
            self.support_sample_t=t
        box=e.data.xpos[e.box_body]
        roots=np.array([e.data.xpos[r.base] for r in e.robots])
        guard=self.body_retreat
        state={'time_s':t,'robots':[{'position_m':r} for r in roots],
               'object':{'position_m':box},'contacts':contacts}
        guard.update(state,True,e.model.opt.timestep)
        sample=[]
        for i in range(2):
            actual=float((roots[i,:2]-box[:2]-guard.origin_relative[i])@guard.direction[i])
            command=float(np.linalg.norm(guard.offset[i]))
            speed=0.
            if guard.active[i] and not guard.limited[i]:
                feedforward=guard.speed if command<guard.max_distance-1e-8 else 0.
                speed=float(np.clip(feedforward+2.*(command-actual),0.,guard.speed))
            self.retreat_velocity[i]=speed*guard.direction[i]
            pairs=[p for p in contacts['pairs'] if p['robot_index']==i and measured_body_contact(p)]
            peak=max(pairs,key=lambda p:p['normal_load_N'],default=None)
            sample.append(dict(force_N=float(guard.force[i]),parts=sorted(set(guard.names[i])),
                point_m=peak['position_m'] if peak else None,active=bool(guard.active[i]),
                command_m=command,measured_m=actual,velocity_bias_mps=speed))
        self.contact_trace.append(dict(t=t,stage=self.c.stage,robots=sample))

    def capture_floor_touch(self,contacts,t):
        """Latch a real box-floor contact during lowering, including edge contact."""
        pairs=[p for p in contacts['pairs'] if p['other_geom']=='floor' and p['normal_load_N']>1e-5]
        if pairs and self.floor_touch_event is None:
            self.floor_touch_event=dict(time_s=float(t),normal_load_N=float(sum(p['normal_load_N'] for p in pairs)),
                contact_points_m=[p['position_m'] for p in pairs])

    @staticmethod
    def blend(t,settle,duration):
        f=float(np.clip((t-settle)/duration,0,1))
        return f*f*(3-2*f)

    def update_descent(self,t,box,v,R,contact,grounded,angular):
        """Coordinate descent with horizontal convergence and measured support."""
        c=self.c
        distance=float(np.linalg.norm(box[:2]-c.destination[:2]))
        speed=float(np.linalg.norm(v[:2]))
        if self.height_reference is None:
            self.height_reference=float(box[2])
        dt=0. if self.last_lower_tick is None else max(0.,t-self.last_lower_tick)
        self.last_lower_tick=t
        bottom=float(box[2]-abs(R[2])@(np.array(self.e.config['box_size_m'])/2))
        contacts=self.e.contacts()
        weight=self.e.config['box_mass_kg']*9.81
        floor=sum(p['force_on_box_N'][2] for p in contacts['pairs'] if p['other_geom']=='floor')
        self.last_palm_contact=np.where(contact,t,self.last_palm_contact)
        side_support=self.support_filtered[:,:,2].sum(axis=1)
        side_capacity=self.normal_filtered.sum(axis=1)*float(self.e.config['box_friction'][0])
        recent_grip=(t-self.last_palm_contact<=.15).any(axis=1)
        vertical_support=bool((side_support>.04*weight).all())
        controlled_descent=(bool((side_capacity>.15*weight).all()) and side_capacity.sum()>.6*weight
                            and abs(v[2])<.15)
        supported=bool(recent_grip.all() and (vertical_support or controlled_descent))
        near_floor=bottom<.015 and floor>.45*weight
        allowed=.18+.14*float(np.clip((bottom-.10)/.25,0.,1.))
        xy_factor=float(np.clip((allowed-distance)/.06,0.,1.))
        tilt=float(np.arccos(np.clip(R[2,2],-1.,1.)))
        self.leveling=tilt>np.deg2rad(25)
        tilt_factor=float(np.clip((np.deg2rad(60)-tilt)/np.deg2rad(35),.15,1.))
        speed_factor=float(np.clip((.18-speed)/.10,0.,1.))
        factor=min(xy_factor,tilt_factor,speed_factor,1. if supported or near_floor else 0.)
        paused=factor<=1e-6
        if paused and not self.xy_paused:
            self.pause_height=float(box[2])
            c.events.append(dict(event='descent_paused',time_s=t,error_m=distance,
                                 side_support_N=side_support.tolist(),tilt_deg=float(np.degrees(tilt))))
        if self.xy_paused and not paused:
            c.events.append(dict(event='descent_resumed',time_s=t,error_m=distance))
        self.xy_paused=paused
        rate=float(np.interp(bottom,[0.,.03,.10],[.04,.07,.16]))
        self.descent_speed=rate*factor
        if self.lowering_started is not None:
            self.active_lower_s+=factor*dt
            self.height_reference=max(c.ground_height,self.height_reference-self.descent_speed*dt)
            self.height_reference=min(self.height_reference,max(c.ground_height,float(box[2])))
        if near_floor:
            self.height_reference=c.ground_height
        if paused and not near_floor:
            self.height_reference=max(c.ground_height,float(self.pause_height))
        c.height=self.height_reference
        ready=self.floor_touch_event is not None
        self.release_since=(t if self.release_since is None else self.release_since) if ready else None
        self.floor_stable=0. if self.release_since is None else t-self.release_since
        self.descent_diagnostics=dict(descent_speed_mps=self.descent_speed,factor=factor,
            side_support_N=side_support.tolist(),friction_capacity_estimate_N=side_capacity.tolist(),
            controlled_descent=bool(controlled_descent),allowed_horizontal_m=allowed,bottom_m=bottom,
            height_reference_m=c.height,actual_height_m=float(box[2]),floor_N=float(floor),
            distance_m=distance,speed_mps=speed,tilt_deg=float(np.degrees(tilt)),ready=bool(ready))
        self.placement_trace.append(dict(t=t,paused=self.xy_paused,error_m=distance,
            height_reference_m=c.height,actual_height_m=float(box[2]),grounded=bool(grounded),
            horizontal_speed_mps=speed,release_stable_s=self.floor_stable))

    def shared_xy_velocity(self,box,v):
        delta=self.c.destination[:2]-box[:2]
        self.xy_integral=np.clip(self.xy_integral+delta*self.dt*.60,-.10,.10)
        velocity=2.4*delta-.80*v[:2]+self.xy_integral
        limit=.35 if self.xy_paused else .23
        return velocity*min(1.,limit/max(np.linalg.norm(velocity),1e-9))

    def loaded_correction(self,i,box,R,roots,rot,velocity,base,omega,heading_error):
        """Score both actors against the same world box velocity and held height."""
        c=self.c
        tensor=c.pickup.tensor
        S,F=c.S,c.F
        anchor=R@self.e.object_anchors[i]
        yaw=np.arctan2(R[1,0],R[0,0])
        ca,sa=np.cos(yaw),np.sin(yaw)
        level_rotation=np.array([[ca,-sa,0.],[sa,ca,0.],[0.,0.,1.]])
        hand_offsets=np.asarray([level_rotation@off for off in self.grip_offsets[i]])
        # Level the REFERENCE plane. Following the already tilted handles
        # would retain a height difference between the two sides.
        hand_offsets[:,2]+=np.clip(self.grip_offsets[i,:,2]-hand_offsets[:,2],-.10,.10)
        hand=tensor(np.array([rot.T@(point-anchor) for point in hand_offsets]))
        robot_v=velocity.copy()
        robot_v[:2]+=np.clip(.55*(box[:2]+self.root_offsets[i,:2]-roots[i,:2]),-.06,.06)
        # Bias the colliding actor's velocity reward only. The box and hand
        # references of the two actors still use the common placement target.
        robot_v[:2]+=self.retreat_velocity[i]
        box_v=velocity.copy()
        box_v[2]=np.clip(1.1*(c.height-box[2])-self.descent_speed,-.12,.06)
        if self.xy_paused:
            box_v[2]=np.clip(1.1*(self.pause_height-box[2]),-.02,.05)
        level_rate=1.8*np.cross(R[:,2],np.array([0.,0.,1.]))-.35*np.r_[omega[:2],0.]
        level_rate=np.clip(level_rate,-.7,.7)
        box_v+=np.cross(level_rate,anchor)
        box_error=(S[:,73:76]-tensor(rot.T@box_v)) / tensor([.13,.13,.12])
        robot_error=(F[:,:2]-tensor((rot.T@robot_v)[:2]))/.16
        height_error=(F[:,3]-c.height)/.13
        hands_error=((c.palm_bank_offsets-hand[None])/.16).square().sum(-1).mean(-1)
        spin_error=(S[:,76:79]-tensor(rot.T@level_rate))/.48
        yaw_error=(4*S[:,63]-float(np.clip(1.4*heading_error,-.5,.5)))/.45
        cost=(1.4*box_error.square().sum(1)+robot_error.square().sum(1)+
              .9*height_error.square()+.65*hands_error+((1.-F[:,5])/.09).square()+
              .55*spin_error.square().sum(1)+.35*yaw_error.square())
        valid=(S[:,82:84]>.5).all(1)&(-S[:,60]>.80)&(F[:,5]>.90)
        if not bool(valid.any()):
            raise ValueError('No two-hand upright samples for placement correction')
        prior=c.B_unit@torch.nn.functional.normalize(base[0],dim=0)
        weights=torch.softmax((-.5*cost+1.25*prior).masked_fill(~valid,-torch.inf),0)
        z=self.p.model.project_z(weights[None]@c.B)
        return z,dict(shared_box_velocity_world_mps=box_v.tolist(),effective_samples=float(1./weights.square().sum()),
                      no_feasible_candidates=False)

    def clear_landing_area(self,i,ct,rot,box,root):
        """Once unloaded, move feet away from the box before standing still."""
        c=self.c
        xy=root[:2]-box[:2]
        distance=max(float(np.linalg.norm(xy)),1e-6)
        away=xy/distance
        measured=np.asarray(ct['robots'][i]['linear_velocity_mps'])[:2]
        speed=np.clip(1.2*(.94-distance),0.,.35)
        speed=max(speed,float(self.retreat_velocity[i]@away))
        desired=away*speed-.4*measured
        local=rot.T@np.r_[desired,0.]
        forward=rot[:2,0]
        yaw_error=np.arctan2(-away[1],-away[0])-np.arctan2(forward[1],forward[0])
        turn=np.clip(1.6*np.arctan2(np.sin(yaw_error),np.cos(yaw_error)),-.6,.6)
        bank=c.release_controller.bank
        S,F=bank['state'],bank['features']
        cost=((F[:,:2]-c.pickup.tensor(local[:2]))/.11).square().sum(1)
        cost+=((4*S[:,63]-float(turn))/.37).square()+((F[:,4]-.76)/.13).square()+(F[:,2]/.2).square()
        valid=(S[:,82:84]<.5).all(1)&(-S[:,60]>.90)&(F[:,4]>.63)
        weights=torch.softmax((-.5*cost).masked_fill(~valid,-torch.inf),0)
        return self.p.model.project_z(weights[None]@bank['B']), dict(clearance_m=distance,away_target_mps=float(speed),
            no_feasible_candidates=False)

    def step(self,ct):
        c,e=self.c,self.e;t=float(ct['time_s'])
        box=np.asarray(ct['object']['position_m']);v=np.asarray(ct['object']['linear_velocity_mps'])
        R=np.asarray(ct['object']['geometry_rotation_world'])
        roots=np.array([r['position_m'] for r in ct['robots']])
        contact=np.asarray(ct['contacts']['hand_contact'],dtype=bool)
        floor=sum(p['force_on_box_N'][2] for p in ct['contacts']['pairs'] if p['other_geom']=='floor')
        body_load=sum(np.linalg.norm(p['force_on_box_N']) for p in ct['contacts']['pairs']
                      if p.get('robot_index') is not None and p.get('hand_index') is None)
        mg=e.config['box_mass_kg']*9.81
        bottom=float(box[2]-abs(R[2])@(np.array(e.config['box_size_m'])/2))
        up=np.array([e.data.xmat[r.base].reshape(3,3)[2,2] for r in e.robots])
        if self.started is None:
            self.started=t;self.start_height=float(box[2]);self.root_offsets=roots-box
            self.grip_offsets=np.array([[R.T@(e.data.xpos[b]+e.data.xmat[b].reshape(3,3)@HAND_OFFSETS[h]-box)
                for h,b in enumerate(r.hands)] for r in e.robots])
            c.events.append({'time_s':t,'event':'official_ground_placement_started',
                'schedule':'align -> lower -> place','legacy_guide_used':False,'mode':self.mode})
            if self.mode in ('height-banded','official-place-bands','official-place-target-bands'):self.lowering_started=t
        elapsed=t-self.started
        c.peak_height=max(c.peak_height,float(box[2]));c.preparing_placement=False
        c.retreat.active[:]=False
        if min(roots[:,2])<.28 or min(up)<.45:
            c.failure_reason='placement_robot_posture_limit';c._change('failed',t)
        if elapsed>50. and c.stage!='complete':
            c.failure_reason='official_placement_timeout';c._change('failed',t)
        grounded=bottom<.008 and floor>.90*mg and abs(v[2])<.04 and R[2,2]>np.cos(np.deg2rad(12))
        if c.stage=='lower':
            angular=float(np.linalg.norm(ct['object']['angular_velocity_radps']))
            self.update_descent(t,box,v,R,contact,grounded,angular)
        if c.stage=='lower':
            self.capture_floor_touch(ct['contacts'],t)
        predicted_xy=box[:2]+.30*v[:2]
        release_radius=.18-.40*float(np.linalg.norm(v[:2]))
        release_ready=(floor>.85*mg and bottom<.008 and box[2]-c.ground_height<.035
                       and R[2,2]>np.cos(np.deg2rad(12)) and abs(v[2])<.04
                       and np.linalg.norm(predicted_xy-c.destination[:2])<release_radius and np.linalg.norm(v[:2])<.04)
        self.release_since=(t if self.release_since is None else self.release_since) if release_ready else None
        if c.stage=='lower' and self.floor_touch_event is not None and self.release_since is not None and t-self.release_since>=.25-1e-8:
            c._change('release',t);c.grasp_active=False
            e.dual_release_requested_at=t
            self.release_anchor=box.copy()
            c.events[-1].update(floor_support_N=float(floor),bottom_clearance_m=bottom,
                                trigger='grounded_predicted_landing_and_shared_release',release_robot_indices=[0,1],
                                floor_contact_event=self.floor_touch_event,
                                contact_to_release_delay_s=t-self.floor_touch_event['time_s'],
                                horizontal_error_m=float(np.linalg.norm(box[:2]-c.destination[:2])))
        if c.stage=='release':
            if not self.unloaded_withdrawal and not contact.any() and floor>.85*mg:
                self.unloaded_withdrawal=True
                c.events.append(dict(event='unloaded_feet_clear_box',time_s=t,
                                     error_m=float(np.linalg.norm(box[:2]-c.destination[:2]))))
            stable=(not contact.any() and floor>.9*mg and np.linalg.norm(v)<.05 and body_load<1.
                    and R[2,2]>np.cos(np.deg2rad(12)) and min(up)>.9
                    and np.min(np.linalg.norm(roots[:,:2]-box[:2],axis=1))>.74
                    and np.linalg.norm(box[:2]-c.destination[:2])<=self.pause_radius)
            self.released_stable=self.released_stable+self.dt if stable else 0.
            if self.released_stable>=1.:c._change('complete',t)
        if c.stage in ('failed','complete'):
            c.last_reward={'stage':c.stage,'height_target':c.ground_height,'rewards':[],
                'official_placement':{'floor_support_N':float(floor),'bottom_clearance_m':bottom}}
            return {'latents':c.standing_latent,'object_targets_m':np.repeat(c.destination[None],2,axis=0)}
        spacing=np.abs((roots-box)@R[:,0])
        wanted_spacing=min(.75,c.pickup.plan['grip_x_m']+c.pickup.plan['median_palm_forward_from_root_m'])
        prepare=c.stage=='lower' and self.lowering_started is None
        if prepare:
            ready=bool((spacing>wanted_spacing-.035).all() and contact.all() and R[2,2]>.97)
            self.spacing_stable=self.spacing_stable+self.dt if ready else 0.
            if self.spacing_stable>=.3:
                self.lowering_started=t;prepare=False
                self.start_height=float(box[2]);self.root_offsets=roots-box
                c.events.append({'time_s':t,'event':'placement_standoff_ready','root_spacing_m':spacing.tolist()})
            elif elapsed>18.:
                c.failure_reason='placement_standoff_timeout';c._change('failed',t)
                c.last_reward={'stage':c.stage,'height_target':float(box[2]),'rewards':[]}
                return {'latents':c.standing_latent}
        if c.stage=='lower':
            lower_elapsed=self.active_lower_s
            a=self.blend(lower_elapsed,.1,1.)
            lower=self.skills['lower_low'] if self.mode=='height-banded' else self.skills['lower']
            if self.mode in ('official-place-bands','official-place-target-bands'):
                band_height=box[2] if self.mode=='official-place-bands' else c.height
                lift=float(np.clip((band_height-c.ground_height)/.35,0,1))
                if lift>=.75:lower=self.skills['place_high']
                elif lift>=.45:
                    f=(.75-lift)/.30
                    lower=self.p.model.project_z((1-f)*self.skills['place_high']+f*self.skills['place_mid'])
                elif lift>=.15:
                    f=(.45-lift)/.30
                    lower=self.p.model.project_z((1-f)*self.skills['place_mid']+f*self.skills['place_low'])
                else:lower=self.skills['place_low']
            base=self.skills['hold'] if prepare else self.p.model.project_z((1-a)*self.skills['align']+a*lower)
            if self.xy_paused:
                base=self.skills['hold']
        else:
            a=self.blend(t-c.stage_start,0.,2.)
            base=self.p.model.project_z((1-a)*self.skills['lower']+a*self.skills['place'])
            c.height=c.ground_height
        results=[];diag=[];targets=[];heading=[]
        shared_v=self.shared_xy_velocity(box,v) if c.stage=='lower' else np.zeros(2)
        for i,r in enumerate(e.robots):
            rot=e.data.xmat[r.base].reshape(3,3)
            yaw=np.arctan2(rot[1,0],rot[0,0])
            err=np.arctan2(np.sin(c.desired_yaws[i]-yaw),np.cos(c.desired_yaws[i]-yaw))
            heading.append(err)
            velocity=np.r_[shared_v,0.]
            if prepare:
                S,F=c.S,c.F;T=c.pickup.tensor
                outward=np.clip(.8*(wanted_spacing-spacing[i]),-.02,.16)
                local_velocity=rot.T@((-1 if i==0 else 1)*outward*R[:,0])
                wanted=box+(-1 if i==0 else 1)*wanted_spacing*R[:,0];wanted[2]=.76
                relative=rot.T@(np.r_[box[:2],c.height]+R@e.object_anchors[i]-wanted)
                speed=torch.exp(-((F[:,:2]-T(local_velocity[:2]))/.075).square().sum(-1))
                formation=torch.exp(-((S[:,64:67]-T(relative))/.12).square().mean(-1))
                still=torch.exp(-(S[:,73:76]/.12).square().sum(-1))
                posture=torch.exp(-((F[:,4]-.76)/.10).square())*(-S[:,60]).clamp(0,1)
                rate=torch.exp(-((4*S[:,63]-float(np.clip(1.5*err,-.3,.3)))/.25).square())
                reward=.35*speed+.30*formation+.15*still+.15*posture+.05*rate
                valid=(S[:,82:84]>.5).all(-1)&(F[:,4]>.60)&(F[:,3]>.45)&(-S[:,60]>.9)&(F[:,5]>.95)
                if outward>.025:
                    directed=valid&(F[:,0]<-.025)
                    if int(directed.sum())>=32:valid=directed
                logits=(14*reward).masked_fill(~valid,-torch.inf)
                w=torch.softmax(logits,0)
                correction=self.p.model.project_z(w[None]@c.B)
                d={'effective_samples':float(1/w.square().sum()),'feasible_candidates':int(valid.sum()),
                   'no_feasible_candidates':False,'heading_feedback_active':True,
                   'outward_target_mps':float(outward),'root_spacing_m':float(spacing[i]),'wanted_spacing_m':wanted_spacing}
            elif c.stage=='lower':
                correction,d=self.loaded_correction(i,box,R,roots,rot,velocity,base,
                    np.asarray(ct['object']['angular_velocity_radps']),err)
            elif self.unloaded_withdrawal:
                correction,d=self.clear_landing_area(i,ct,rot,box,roots[i])
            else:
                S,F=c.S,c.F
                release_speed=F[:,:2]
                if np.any(self.retreat_velocity[i]):
                    local=(rot.T@np.r_[self.retreat_velocity[i],0.])[:2]
                    release_speed=release_speed-c.pickup.tensor(local)
                reward=(.40*(1-S[:,82:84].clamp(0,1).amax(-1))+.25*(-S[:,60]).clamp(0,1)
                    +.20*torch.exp(-(release_speed/.10).square().sum(-1))
                    +.15*torch.exp(-((F[:,3]-c.ground_height)/.1).square()))
                valid=(-S[:,60]>.9)&(F[:,4]>.35)
                logits=(8*reward+2*(c.B_unit@torch.nn.functional.normalize(base[0],dim=0))).masked_fill(~valid,-torch.inf)
                w=torch.softmax(logits,0)
                correction=self.p.model.project_z(w[None]@c.B)
                d={'effective_samples':float(1/w.square().sum()),'feasible_candidates':int(valid.sum()),'no_feasible_candidates':False}
            mix=.90 if prepare else .20 if c.stage=='lower' else .08
            if c.stage=='release' and self.unloaded_withdrawal:
                mix=1.
            if c.stage=='lower' and not prepare:
                error=float(np.linalg.norm(c.destination[:2]-box[:2]))
                mix=.60 if self.xy_paused else .48+.26*min(1.,error/self.pause_radius)
                if self.leveling:mix=.60
                if not self.xy_paused and floor>.45*mg:
                    # While unloading, give the official low-place skill enough
                    # authority to settle the second edge on the floor.
                    mix=.23+.12*min(1.,error/self.pause_radius)
            z=self.p.model.project_z((1-mix)*base+mix*correction)
            if prepare:z=self.p.model.project_z(.7*c.last_z[i:i+1]+.3*z)
            target=np.r_[c.destination[:2],c.height]
            if c.stage=='release' and self.release_anchor is not None:
                # Keep the physical landing location during unloading. The
                # benchmark destination is unchanged; avoid a new horizontal
                # reaching command while the hands are withdrawing.
                target[:2]=self.release_anchor[:2]
            if c.stage=='lower' and not prepare:
                target[:2]+=.65*shared_v
                target[2]-=np.clip(1.25*(R@e.object_anchors[i])[2],-.12,.12)
            if prepare:
                # Same official goal-lookahead mechanism, now toward each
                # robot's outward staging point. This is a policy goal only;
                # the measured object pose and shared physical goal stay intact.
                target[:2]+=(-1 if i==0 else 1)*min(.35,max(0.,wanted_spacing-spacing[i])*1.5)*R[:2,0]
            results.append(z);targets.append(target)
            d.update(robot=i,ct_mix=mix,official_blend=a,phase=c.stage)
            diag.append(d)
        z=torch.cat(results)
        if np.any(self.retreat_velocity):
            self.retreat_decisions.append(dict(t=t,stage=c.stage,
                requested_velocity_world_mps=self.retreat_velocity.tolist(),
                unloaded_withdrawal=self.unloaded_withdrawal))
        c.last_z_change=(1-torch.nn.functional.cosine_similarity(z,c.last_z)).detach().cpu().tolist()
        c.last_z=z;c.release_move=False
        c.heading_errors=np.array(heading)
        c.last_reward={'stage':c.stage,'height_target':c.height,'rewards':diag,
            'heading_errors_deg':np.degrees(heading).tolist(),
            'z_cosine_change':c.last_z_change,'actor_object_targets_m':[x.tolist() for x in targets],
            'official_placement':{'schedule':'spacing -> align -> lower -> place','preparing_standoff':prepare,
              'blend':a,'floor_support_N':float(floor),
              'bottom_clearance_m':bottom,'floor_stable_s':self.floor_stable,'body_load_N':float(body_load),
              'released_stable_s':self.released_stable,'legacy_guide_used':False,'added_arm_feedback':False}}
        return {'latents':z,'object_targets_m':targets}
