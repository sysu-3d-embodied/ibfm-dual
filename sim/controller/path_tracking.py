"""Geometric leader/object path following with a shared physical follower.

The frozen policy and B schema are unchanged. No physics poses, velocities or
object forces are written. Source timing is deliberately unused.
"""
import numpy as np


def bound(v, limit):
    v=np.asarray(v,dtype=float)
    return v*min(1.,limit/max(float(np.linalg.norm(v)),1e-9))


def smooth(x):
    kernel=np.array([1.,2.,3.,2.,1.])/9
    return np.column_stack([np.convolve(np.pad(x[:,j],(2,2),mode='edge'),kernel,'valid') for j in range(x.shape[1])])


class PathTracker:
    def __init__(self, filename, speed=.15, profile=False, ground_height=.15):
        d=np.load(filename,allow_pickle=False)
        if str(d['coordinate_system'])!='Z-up meters':raise ValueError('Expected Z-up metres')
        self.raw_a=d['robot_a_position_world_m'].astype(float)
        self.raw_o=d['object_position_world_m'].astype(float)
        # Change only center-height origin for the new box; preserve XY and arc length.
        self.raw_o[:,2]+=ground_height-self.raw_o[0,2]
        self.a=smooth(self.raw_a);self.o=smooth(self.raw_o)
        if self.a.shape!=self.o.shape or self.a.shape[1]!=3:raise ValueError('Both path arrays must be [T,3]')
        self.start=int(np.flatnonzero(self.raw_o[:,2]>self.raw_o[0,2]+.025)[0])-1
        peak=int(np.argmax(self.o[:,2]));ground=self.raw_o[0,2]
        self.lower=int(np.flatnonzero((np.arange(len(self.o))>peak)&(self.o[:,2]<self.o[peak,2]-.065))[0])
        self.end=int(np.flatnonzero((np.arange(len(self.o))>self.lower)&(self.o[:,2]<ground+.035))[0])
        delta=np.maximum(np.linalg.norm(np.diff(self.o,axis=0),axis=1),.3*np.linalg.norm(np.diff(self.a,axis=0),axis=1))
        self.arc=np.r_[0.,np.cumsum(np.maximum(delta,1e-5))]
        self.a_arc=np.r_[0.,np.cumsum(np.maximum(np.linalg.norm(np.diff(self.a[:,:2],axis=0),axis=1),1e-5))]
        self.progress=0.;self.last_stage='settle';self.speed=speed;self.profile=profile
        self.actor_speed_integrals=np.zeros(2);self.actor_lookaheads=np.full(2,.5)
        self.terminal_capture=False
        self.speed_filtered=speed;self.velocity_filtered=np.zeros(3);self.error_integral=np.zeros(2)
        self.frame=0.;self.roles=np.array([1,-1]);self.heading=0.
        self.velocity=np.zeros(3);self.robot_velocity=np.zeros((2,3));self.actor_target=self.o[0].copy()
        self.ref_a=self.a[0].copy();self.ref_o=self.o[0].copy();self.diagnostics={}

    def sample(self, s):
        def interp(x):return np.array([np.interp(s,self.arc,x[:,j]) for j in range(3)])
        return interp(self.a),interp(self.o)

    def update(self, ct, c, velocity):
        self.leader_weight=c.env.config.get('leader_position_weight',.18);self.leader_velocity_follow=c.env.config.get('leader_velocity_follow',False)
        dt=1/c.env.config['coordination_hz'];stage=c.stage;refined=c.env.config.get('path_refined',False)
        box=np.asarray(ct['object']['position_m']);roots=np.array([x['position_m'] for x in ct['robots']])
        vroot=np.array([x['linear_velocity_mps'] for x in ct['robots']])
        if c.env.config.get('adaptive_actor_speed'):vroot=c.context_root_velocity.copy()
        vbox=np.array(ct['object']['linear_velocity_mps'])
        if stage=='transport' and self.last_stage!='transport':
            self.progress=self.arc[self.start];self.transport_start=ct['time_s']
        self.last_stage=stage
        if stage in ('transport','lower'):
            a,o=self.sample(self.progress)
            fraction=np.clip((self.progress-self.arc[self.start])/(self.arc[self.end]-self.arc[self.start]),0,1)
            multiplier=(1. if fraction<.30 else 1.25 if fraction<.68 else .8) if self.profile else 1.
            speed_request=self.speed*multiplier
            if c.env.config.get('path_speed_stages'):
                speed_request=c.env.config['path_speed_stages'][0 if fraction<.30 else 1 if fraction<.68 else 2]
            if refined:
                self.speed_filtered+=float(np.clip(speed_request-self.speed_filtered,-c.env.config.get('path_acceleration',.06)*dt,c.env.config.get('path_acceleration',.06)*dt))
                self.commanded_speed=self.speed_filtered
            else:self.commanded_speed=speed_request
            distance=np.linalg.norm(box[:2]-o[:2])
            progress_scale=float(np.clip((.30-distance)/.15,0.,1.))
            contacts=np.array(ct['contacts']['hand_contact'])
            if not contacts.any(axis=1).all():progress_scale=0.
            if stage=='lower':progress_scale=max(progress_scale,.25)
            self.progress_rate=self.commanded_speed*progress_scale
            self.progress=min(self.arc[self.end],self.progress+self.progress_rate*dt)
        else:self.commanded_speed=0.
        self.frame=float(np.interp(self.progress,self.arc,np.arange(len(self.arc))))
        self.ref_a,self.ref_o=self.sample(self.progress)
        if self.progress>=self.arc[self.end]-1e-6:self.ref_o[:2]=self.raw_o[-1,:2]
        a2,o2=self.sample(min(self.arc[self.end],self.progress+.06))
        denom=max(min(self.arc[self.end],self.progress+.06)-self.progress,1e-6)
        feedforward_speed=getattr(self,'progress_rate',0.) if refined else self.commanded_speed
        vo_ff=(o2-self.ref_o)/denom*feedforward_speed
        va_ff=(a2-self.ref_a)/denom*feedforward_speed
        if self.progress>=self.arc[self.end]-1e-6:vo_ff[:]=0;va_ff[:]=0
        paired_a=self.ref_a.copy()
        self.a_source_frame=self.frame
        if c.env.config.get('geometric_leader') and stage=='transport' and self.frame>=55:
            first=max(55,int(self.frame)-10);last=min(self.end,int(self.frame)+15)
            best=None
            for k in range(first,last):
                segment=self.a[k+1,:2]-self.a[k,:2];u=float(np.clip((roots[0,:2]-self.a[k,:2])@segment/max(segment@segment,1e-10),0,1))
                distance=float(np.linalg.norm(self.a[k,:2]+u*segment-roots[0,:2]))
                if best is None or distance<best[0]:best=(distance,k,u)
            if best is not None:
                _,k,u=best
                a_s=(1-u)*self.a_arc[k]+u*self.a_arc[k+1]
                a_target_s=min(self.a_arc[self.end],a_s+.04)
                self.a_source_frame=float(np.interp(a_target_s,self.a_arc,np.arange(len(self.a_arc))))
                self.ref_a=np.array([np.interp(a_target_s,self.a_arc,self.a[:,j]) for j in range(3)])
                tangent=self.a[k+1,:2]-self.a[k,:2];tangent/=max(np.linalg.norm(tangent),1e-6)
                va_ff[:2]=tangent*getattr(self,'progress_rate',self.commanded_speed)
        active=stage in ('transport','lower')
        v=velocity.copy()
        if active:
            error=self.ref_o[:2]-box[:2]
            if refined and stage=='transport':self.error_integral=bound(self.error_integral+.12*error*dt,.04)
            v[:2]=bound(vo_ff[:2]+(1.4 if refined else 1.1)*error-.25*vbox[:2]+(self.error_integral if refined else 0.),.25 if refined else .30)
            v[2]=np.clip(vo_ff[2]+1.2*(self.ref_o[2]-box[2]),-.08,.10)
            if stage=='transport':c.height=float(np.clip(self.ref_o[2],.60,.65))
            # Let the physical lowering controller descend at its contact-gated rate.
            v[2]=np.clip(1.2*(c.height-box[2]),-.08,.10)
        if refined and stage=='transport':
            self.velocity_filtered[:2]+=bound(v[:2]-self.velocity_filtered[:2],.20*dt)
            v[:2]=self.velocity_filtered[:2]
        terminal=stage=='transport' and self.progress>=self.arc[self.end]-.04
        distance_to_goal=np.linalg.norm(box[:2]-self.raw_o[-1,:2])
        if refined and terminal and distance_to_goal<.09:self.terminal_capture=True
        if distance_to_goal>.16:self.terminal_capture=False
        if refined and self.terminal_capture:
            v[:2]=-.6*vbox[:2];self.error_integral[:]=0;self.velocity_filtered[:2]=v[:2]
        self.velocity=v.copy()
        # Body yaw is determined by which side of the box the reference A occupies,
        # not by velocity sign. Walking backward must not turn A away from the box.
        desired=self.ref_o[:2]-paired_a[:2] if active else np.array([1.,0.])
        wanted=np.arctan2(desired[1],desired[0])
        diff=np.arctan2(np.sin(wanted-self.heading),np.cos(wanted-self.heading))
        self.heading+=float(np.clip(diff,-.25*dt,.25*dt))
        c.travel_yaw=self.heading;c.desired_yaws=np.array([self.heading,self.heading+np.pi])
        if stage in ('lower','release') and hasattr(self,'placement_yaws'):
            c.desired_yaws=self.placement_yaws.copy();c.travel_yaw=self.placement_box_yaw
        fwd=np.array([np.cos(self.heading),np.sin(self.heading)])
        if abs(v[:2]@fwd)>.025:self.roles=np.array([1,-1])*(1 if v[:2]@fwd>=0 else -1)
        b_target=box+np.r_[.60*fwd,0.]
        reachable_a=self.ref_a.copy()
        offset=reachable_a[:2]-box[:2]
        if np.linalg.norm(offset)>.62:reachable_a[:2]=box[:2]+bound(offset,.62)
        self.robot_positions=np.array([reachable_a,b_target])
        # Keep the raw A target for scoring/metrics. Contact/phase rewards may
        # override impossible stance requests; no independent path rescaling.
        leader_preference=va_ff[:2]+(1.1 if refined else .65)*(reachable_a[:2]-roots[0,:2])
        self.robot_velocity[0,:2]=bound(v[:2]+bound(leader_preference-v[:2],.02 if terminal and refined else .08 if refined else .05),.30)
        self.robot_velocity[1,:2]=bound(v[:2]+bound(.5*(b_target[:2]-roots[1,:2]),.04)+bound(.35*(vroot[0,:2]-vroot[1,:2]),.06),.30)
        if c.env.config.get('adaptive_actor_speed') and stage=='transport':
            self.robot_velocity[1,:2]=bound(.3*v[:2]+.7*vroot[0,:2]+bound(.5*(b_target[:2]-roots[1,:2]),.04)+bound(.25*(vroot[0,:2]-vroot[1,:2]),.05),.30)
        if self.leader_velocity_follow and stage=='transport':
            tangent=v[:2]/max(np.linalg.norm(v[:2]),1e-8)
            correction=.5*(b_target[:2]-roots[1,:2]);correction-=tangent*(correction@tangent)
            self.robot_velocity[1,:2]=bound(vroot[0,:2]+bound(.8*(vroot[0,:2]-vroot[1,:2]),.06)+bound(correction,.04),.30)
        if refined and self.terminal_capture:self.robot_velocity[:,:2]=v[:2]
        self.leader_speed_request=0.
        if stage=='transport' and c.env.config.get('leader_speed_test') and not terminal:
            elapsed=ct['time_s']-self.transport_start
            self.leader_speed_request=.06 if 8.<=elapsed<12. else -.05 if 16.<=elapsed<20. else 0.
            pulse_direction=v[:2]/max(np.linalg.norm(v[:2]),1e-8)
            self.robot_velocity[0,:2]=bound(self.robot_velocity[0,:2]+self.leader_speed_request*pulse_direction,.30)
        self.robot_velocity[:,2]=0.
        if stage in ('acquire','settle'):
            self.robot_velocity[:]=0.
        direction=v[:2]/max(np.linalg.norm(v[:2]),1e-9)
        self.actor_target=np.r_[box[:2]+direction*.5,c.height] if np.linalg.norm(v[:2])>.015 else np.r_[self.ref_o[:2],c.height]
        if stage=='transport' and c.env.config.get('curve_preview') and self.progress<self.arc[self.end]-.1:
            _,future=self.sample(min(self.arc[self.end],self.progress+.30))
            delta=future[:2]-box[:2];length=np.linalg.norm(delta)
            if length>.03:self.actor_target[:2]=box[:2]+delta/length*.46
        if refined and self.terminal_capture:self.actor_target[:2]=self.raw_o[-1,:2]
        self.actor_targets=np.repeat(self.actor_target[None],2,axis=0)
        if stage=='transport' and c.env.config.get('leader_goal_feedback',0.) and np.linalg.norm(v[:2])>.015:
            along=float((reachable_a[:2]-roots[0,:2])@fwd)*self.roles[0]
            distance=float(np.clip(.5+c.env.config['leader_goal_feedback']*along,.28,.65))
            self.actor_targets[0,:2]=box[:2]+direction*distance
        actor_speed_feedback=[]
        if stage=='transport' and c.env.config.get('adaptive_actor_speed') and not self.terminal_capture and np.linalg.norm(v[:2])>.015:
            for k in range(2):
                desired=float(self.robot_velocity[k,:2]@direction);measured=float(vroot[k,:2]@direction);error=desired-measured
                self.actor_speed_integrals[k]=float(np.clip(self.actor_speed_integrals[k]+.25*error*dt,-.12,.12))
                wanted=float(np.clip(.5+1.5*error+1.2*self.actor_speed_integrals[k],.30,.85))
                self.actor_lookaheads[k]+=(1-np.exp(-dt/.25))*(wanted-self.actor_lookaheads[k])
                self.actor_targets[k,:2]=box[:2]+direction*self.actor_lookaheads[k]
                actor_speed_feedback.append(dict(desired_mps=desired,measured_mps=measured,error_mps=error,lookahead_m=float(self.actor_lookaheads[k])))
        self.diagnostics={
            'actor_speed_feedback':actor_speed_feedback,'source_frame':self.frame,'source_frame_start':self.start,'source_frame_end':self.end,
            'path_progress_m':self.progress,'path_length_m':float(self.arc[self.end]),
            'path_complete':bool(self.progress>=self.arc[self.end]-1e-6),
            'leader_only_speed_request_mps':self.leader_speed_request,'terminal_capture':self.terminal_capture,'path_refined':refined,'progress_rate_mps':getattr(self,'progress_rate',0.),'path_speed_command_mps':self.commanded_speed,'reference_clock':'geometric arc length; no FPS used',
            'a_source_frame':self.a_source_frame,'paired_a_reference_position_m':paired_a.tolist(),'paired_a_error_xy_m':float(np.linalg.norm(roots[0,:2]-paired_a[:2])),'a_reference_position_m':self.ref_a.tolist(),'object_reference_position_m':self.ref_o.tolist(),
            'a_position_error_xy_m':float(np.linalg.norm(roots[0,:2]-self.ref_a[:2])),
            'object_position_error_xy_m':float(np.linalg.norm(box[:2]-self.ref_o[:2])),
            'object_position_error_3d_m':float(np.linalg.norm(box-self.ref_o)),
            'a_velocity_target_world_mps':self.robot_velocity[0].tolist(),
            'b_velocity_target_world_mps':self.robot_velocity[1].tolist(),
            'follower_velocity_difference_world_mps':(vroot[0]-vroot[1]).tolist(),
            'follower_measured_velocity_feedback_mps':bound(.35*(vroot[0,:2]-vroot[1,:2]),.06).tolist(),
            'actor_object_goal_world_m':self.actor_targets.tolist(),'leader_unconstrained_velocity_mps':leader_preference.tolist(),'roles':self.roles.tolist(),'body_yaw_target_rad':self.heading,
            'pregrasp_body_reference_not_replayed':True,
            'a_reachable_target_m':reachable_a.tolist(),
            'reference_height_during_transport_clamped_min_m':.60,
        }
        return v

    def formation(self, ct, offsets, stage):
        if stage!='transport':return offsets
        box=np.asarray(ct['object']['position_m'])
        out=offsets.copy()
        # Reference position is represented by a desired robot-object relative
        # state, so every library row gets a meaningful, different position score.
        out[0,:2]=self.robot_positions[0,:2]-box[:2]
        distance=np.linalg.norm(out[0,:2])
        if distance>.80:out[0,:2]*=.80/distance
        out[1,:2]=self.robot_positions[1,:2]-box[:2]
        return out

    def robot_command(self,index,stage,base):
        return self.robot_velocity[index].copy() if stage=='transport' else base

    def score(self, parts, score, stage, index):
        if stage!='transport':return score
        # Keep physical grasp/posture constraints while giving the leader's root
        # path and the shared object's path explicit priorities.
        score=score+.30*parts['object_speed']
        score=score+(.35 if index==0 else 1.0 if getattr(self,'leader_velocity_follow',False) else .20)*parts['speed']+(getattr(self,'leader_weight',.18) if index==0 else .08)*parts['formation']
        parts['a_path_tracking' if index==0 else 'b_following']=parts['speed']*parts['formation']
        return score
