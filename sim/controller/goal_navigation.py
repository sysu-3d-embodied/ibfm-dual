"""Shared physical endpoint navigation. No motion file or sampled trajectory.

Only task targets and rewards are changed. The frozen actor, B, contact
observations, grasp/placement skills and motor feedback retain their schemas.
"""
import numpy as np


def bound(v, limit):
    v=np.asarray(v,dtype=float)
    return v*min(1.,float(limit)/max(float(np.linalg.norm(v)),1e-9))


class GoalNavigator:
    def __init__(self, goal_xy, ground_height, speed, spacing=.60):
        xy=np.asarray(goal_xy,dtype=float)
        if xy.shape!=(2,) or not np.isfinite(xy).all():
            raise ValueError('Goal must be two finite world coordinates in metres')
        if not .35<=spacing<=.80:raise ValueError('Goal formation spacing must be in [0.35, 0.80] m')
        self.destination=np.r_[xy,float(ground_height)]
        self.speed=float(speed);self.spacing=float(spacing)
        self.roles=np.array([1,-1]);self.terminal_capture=False
        self.velocity_filtered=np.zeros(3);self.robot_velocity=np.zeros((2,3))
        self.actor_speed_integrals=np.zeros(2);self.actor_lookaheads=np.full(2,.5)
        self.robot_positions=np.zeros((2,3));self.actor_targets=np.repeat(self.destination[None],2,axis=0)
        self.transport_start=None;self.diagnostics={}

    def update(self,ct,c,velocity):
        dt=1/c.env.config['coordination_hz'];stage=c.stage
        box=np.asarray(ct['object']['position_m']);bv=np.asarray(ct['object']['linear_velocity_mps'])
        roots=np.array([x['position_m'] for x in ct['robots']])
        measured=np.array([x['linear_velocity_mps'] for x in ct['robots']])
        if c.env.config.get('filtered_context'):measured=c.context_root_velocity.copy()
        error=self.destination[:2]-box[:2];distance=float(np.linalg.norm(error))
        direction=error/max(distance,1e-9)
        # Existing endpoint steering sets a rate-limited yaw independently of
        # any saved path. Opposed body headings are retained during correction.
        heading=float(c.travel_yaw)
        c.desired_yaws=np.array([heading,heading+np.pi])
        axis=np.array([np.cos(heading),np.sin(heading),0.])
        self.robot_positions=np.array([box-self.spacing*axis,box+self.spacing*axis])
        if stage=='transport' and self.transport_start is None:self.transport_start=float(ct['time_s'])
        self.near_goal_latched=getattr(self,'near_goal_latched',False)
        if distance<.40:self.near_goal_latched=True
        if distance>.70:self.near_goal_latched=False
        self.terminal_capture=bool(c.arrival_capture or self.near_goal_latched)
        v=np.asarray(velocity,dtype=float).copy()
        if stage=='transport':
            c.height=float(c.env.config.get('carry_height_m',.65))
            if self.terminal_capture:
                v[:2]=bound(.8*error-.8*bv[:2],.10)
                self.velocity_filtered[:2]=v[:2]
            else:
                self.velocity_filtered[:2]+=bound(v[:2]-self.velocity_filtered[:2],.20*dt)
                v[:2]=self.velocity_filtered[:2]
            v[2]=float(np.clip(1.2*(c.height-box[2]),-.08,.10))
        if stage=='transport':
            tilt=np.degrees(np.arccos(np.clip(ct['object']['geometry_rotation_world'][2][2],-1.,1.)))
            scale=float(np.clip((40.-tilt)/25.,.15,1.))
            v[:2]*=scale
            self.velocity_filtered[:2]=v[:2]
        along=float(v[:2]@axis[:2])
        if stage=='transport' and not self.terminal_capture and abs(along)>.015:
            # A small endpoint overshoot may require A to back up and B to
            # advance. A permanently fixed role would filter these states out.
            self.roles=np.array([1,-1])*(1 if along>0 else -1)
        formation=self.robot_positions[:,:2]-roots[:,:2]
        self.robot_velocity[:]=0.
        # A follows the common goal. B reacts to A's measured speed plus a
        # bounded relative-formation correction; neither tracks a saved path.
        self.robot_velocity[0,:2]=bound(v[:2]+bound(.5*formation[0],.04),.30)
        peer=bound(.25*(measured[0,:2]-measured[1,:2]),.05)
        self.robot_velocity[1,:2]=bound(.3*v[:2]+.7*measured[0,:2]+bound(.5*formation[1],.04)+peer,.30)
        pulse=0.
        if stage=='transport' and c.env.config.get('leader_speed_test') and not self.terminal_capture:
            elapsed=ct['time_s']-self.transport_start
            pulse=.06 if 8.<=elapsed<12. else -.05 if 16.<=elapsed<20. else 0.
            self.robot_velocity[0,:2]=bound(self.robot_velocity[0,:2]+pulse*direction,.30)
        if self.terminal_capture:self.robot_velocity[:,:2]=v[:2]
        if stage!='transport':self.robot_velocity[:]=0.
        active=stage=='transport' and not self.terminal_capture
        actor_speed_feedback=[]
        self.actor_targets=np.repeat(np.r_[self.destination[:2],c.height][None],2,axis=0)
        if active and distance>1e-6:
            for i in range(2):
                target=float(self.robot_velocity[i,:2]@direction)
                actual=float(measured[i,:2]@direction);speed_error=target-actual
                self.actor_speed_integrals[i]=float(np.clip(self.actor_speed_integrals[i]+.25*speed_error*dt,-.12,.12))
                wanted=float(np.clip(.5+1.5*speed_error+1.2*self.actor_speed_integrals[i],.30,.85))
                self.actor_lookaheads[i]+=(1-np.exp(-dt/.25))*(wanted-self.actor_lookaheads[i])
                self.actor_targets[i,:2]=box[:2]+direction*self.actor_lookaheads[i]
                actor_speed_feedback.append(dict(desired_mps=target,measured_mps=actual,
                    error_mps=speed_error,lookahead_m=float(self.actor_lookaheads[i])))
        self.diagnostics={
            'mode':'world_goal_only','reference_file':None,'tracks_robot_a_path':False,'tracks_object_path':False,
            'goal_world_m':self.destination.tolist(),'goal_distance_xy_m':distance,
            'terminal_capture':self.terminal_capture,'shared_velocity_world_mps':v.tolist(),
            'formation_targets_world_m':self.robot_positions.tolist(),
            'a_velocity_target_world_mps':self.robot_velocity[0].tolist(),
            'b_velocity_target_world_mps':self.robot_velocity[1].tolist(),
            'follower_measured_a_velocity_world_mps':measured[0].tolist(),
            'follower_relative_velocity_feedback_mps':peer.tolist(),
            'actor_speed_feedback':actor_speed_feedback,'actor_object_goal_world_m':self.actor_targets.tolist(),
            'leader_only_speed_request_mps':pulse,'roles':self.roles.tolist(),
            'body_yaw_targets_rad':c.desired_yaws.tolist(),
        }
        return v

    def formation(self,ct,offsets,stage):
        if stage!='transport':return offsets
        result=offsets.copy();box=np.asarray(ct['object']['position_m'])
        result[:,:2]=self.robot_positions[:,:2]-box[:2]
        return result

    def robot_command(self,index,stage,base):
        return self.robot_velocity[index].copy() if stage=='transport' else base

    def score(self,parts,score,stage,index):
        if stage!='transport':return score
        parts['goal_coordinated_motion']=parts['object_speed']*parts['speed']*parts['formation']
        return score+.30*parts['object_speed']+.35*parts['speed']+.18*parts['formation']
