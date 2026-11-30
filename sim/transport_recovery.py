"""Restart the shared physical carry after losing the load or a carrier's balance."""
import math
import numpy as np
import torch
from staged_coordinator import Coordinator as OriginalCoordinator
from goal_navigation import GoalNavigator
from speed_tracking import SpeedTracker
from contact_retreat import ContactRetreat

class Coordinator(OriginalCoordinator):
    alignment_style="staging"
    staging_radius=.86
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.drop_time=0.
        self.standing_time=0.
        self.recovery_count=0
        self.recovery_history=[]
        self.ready_time=0.
        self.recovery_loco={}

    def _note(self,kind,ct,**extra):
        self.recovery_history.append(dict(event=kind,time_s=float(ct["time_s"]),attempt=self.recovery_count,
                                          box_m=list(ct["object"]["position_m"]),**extra))

    def _start_recovery(self,ct,reason):
        self.recovery_count+=1
        self._note("recovery_start",ct,reason=reason,from_stage=self.stage)
        self._change("recover",float(ct["time_s"]))
        self.grasp_active=False
        self.env.grip_commands.fill(0)
        self.grip_latched.fill(False)
        self.standing_time=0.
        self.drop_time=0.
        self.failure_reason=None

    def _restart_pickup(self,ct,box):
        self.start_box=box.copy()
        self.height=self.peak_height=float(box[2])
        self.formation_offsets=None
        self.arrival_capture=False
        self.preparing_placement=False
        self.official_placement_active=False
        self.grasp_ready_time=self.lost_grasp_time=0.
        self.last_hand_contact.fill(-10.)
        self.grasp_since.fill(-10.)
        self.grasp_offsets.fill(0.)
        self.grasp_rotations.fill(0.)
        self.grip_lost_time.fill(0.)
        self.force_integral.fill(0.)
        self.filtered_forces.fill(0.)
        self.allocated_forces.fill(0.)
        self.force_filter_step=-1
        self.smoothed_targets.fill(0.)
        self.shared_box_velocity.fill(0.)
        self.context_root_velocity[:]=[r["linear_velocity_mps"] for r in ct["robots"]]
        self.context_box_velocity[:]=ct["object"]["linear_velocity_mps"]
        self.last_z=self.standing_latent.clone()
        self.retreat=ContactRetreat()
        self.speed_tracker=SpeedTracker(self.env.config.get("speed_lookahead_base",.6))
        if self.goal_mode:
            self.navigation=GoalNavigator(self.destination[:2],self.ground_height,self.speed,
                                          spacing=self.env.config.get("goal_standoff_m",.60))
        if hasattr(self,"cooperative_support"):
            self.cooperative_support=type(self.cooperative_support)(self.env)
        # The actor's real physical state and observation history continue.
        # Re-arm only the task-level grasp evidence and its reach targets.
        p=self.pickup
        p.modes=["approach","approach"]
        p.contact_stable=p.lift_stable=p.lost_contact=0.
        p.initial_height=float(box[2])
        p.standoff.fill(p.plan["root_standoff_m"])
        p.reach_ready.fill(0.)
        axis=np.asarray(ct["object"]["geometry_rotation_world"])[:,0]
        self.travel_yaw=math.atan2(axis[1],axis[0])
        self.desired_yaws[:]=[self.travel_yaw,self.travel_yaw+math.pi]
        self.ready_time=0.
        self._change("reapproach",float(ct["time_s"]))
        self._note("reapproach",ct,stable_s=self.standing_time)

    def _walk_latent(self,velocity,rate):
        # Match unobstructed, upright locomotion examples in the frozen
        # robot/object state bank. Velocities and yaw rate are body-relative.
        key=tuple(np.round(np.r_[velocity,rate]/[.08,.08,.25]).astype(int))
        if key not in self.recovery_loco:
            vx,vy,w=np.asarray(key)*[.08,.08,.25]
            mask=(self.F[:,4]>.65)&(-self.S[:,60]>.9)&(self.S[:,82:84].amax(1)<.5)
            cost=((self.F[:,0]-vx)/.15).square()+((self.F[:,1]-vy)/.13).square()+((4*self.S[:,63]-w)/.35).square()
            weights=torch.softmax((-cost).masked_fill(~mask,-torch.inf),dim=0)
            self.recovery_loco[key]=self.policy.model.project_z(weights[None]@self.B)
        return self.recovery_loco[key]

    def _reapproach(self,ct,box,z,upright):
        t=float(ct["time_s"])
        roots=np.array([r["position_m"] for r in ct["robots"]])
        rot=np.asarray(ct["object"]["geometry_rotation_world"])
        axis=rot[:2,0].copy()
        axis/=max(np.linalg.norm(axis),1e-8)
        yaxis=np.array([-axis[1],axis[0]])
        sides=np.array([-1.,1.])
        local_x=(roots[:,:2]-box[:2])@axis
        local_y=(roots[:,:2]-box[:2])@yaxis
        radius=self.pickup.plan["root_standoff_m"] if self.alignment_style=="sync" else self.staging_radius
        latents=[]; ready=[]; headings=[]
        for i,robot in enumerate(self.env.robots):
            R=self.env.data.xmat[robot.base].reshape(3,3)
            yaw=math.atan2(R[1,0],R[0,0])
            desired=-sides[i]*axis
            target=box[:2]+sides[i]*radius*axis
            error=target-roots[i,:2]
            inward=box[:2]-roots[i,:2]
            if self.alignment_style=="sync":
                in_position=(.32<sides[i]*local_x[i]<radius+.09 and abs(local_y[i])<.29)
            else:
                in_position=np.linalg.norm(error)<.14
            direction=desired if in_position else (inward if self.alignment_style=="sync" else error)
            bearing=math.atan2(direction[1],direction[0])-yaw
            bearing=math.atan2(math.sin(bearing),math.cos(bearing))
            head_error=math.atan2(desired[1],desired[0])-yaw
            head_error=math.atan2(math.sin(head_error),math.cos(head_error))
            steer=head_error if self.alignment_style=="staging" else bearing
            aligned=abs(head_error)<math.radians(21)
            ready.append(bool(in_position and aligned and z[i]>.62 and upright[i]>.82))
            headings.append(float(head_error))
            stand=self.standing_latent[i:i+1]
            turn=self.pickup.turn[1 if steer>=0 else -1]
            if ready[-1]: latent=stand
            elif self.alignment_style=="staging":
                egovel=(R.T@np.r_[error,0.])[:2]
                egovel*=min(1.,.34/max(np.linalg.norm(egovel),1e-8))
                if in_position: egovel[:]=0.
                walk=self._walk_latent(egovel,float(np.clip(1.5*steer,-1.,1.)))
                a=min(.62,abs(steer)/1.5)
                latent=self.policy.model.project_z((1-a)*walk+a*turn)
            else:
                a=min(1.,abs(steer)/math.radians(55))
                base=stand if in_position else self.pickup.approach
                latent=self.policy.model.project_z((1-a)*base+a*turn)
            latents.append(latent)
        self.ready_time=self.ready_time+1/self.env.config["coordination_hz"] if all(ready) else 0.
        self.pickup.modes=["approach","approach"]
        self.last_reward={"stage":"reapproach","rewards":[],"ready":ready,"local_x":local_x.tolist(),
                          "local_y":local_y.tolist(),"heading_rad":headings}
        if self.ready_time>=.2-1e-8:
            mode="acquire" if self.alignment_style=="sync" else "approach"
            self.pickup.modes=[mode,mode]
            self._change(mode,t)
            self._note("aligned",ct,local_x=local_x.tolist(),local_y=local_y.tolist(),heading_rad=headings)
            return self.pickup.step(ct)
        return {"latents":torch.cat(latents),"object_targets_m":np.repeat(box[None],2,axis=0)}

    def __call__(self,ct):
        box=np.asarray(ct["object"]["position_m"])
        vel=np.asarray(ct["object"]["linear_velocity_mps"])
        z=np.array([r["position_m"][2] for r in ct["robots"]])
        upright=np.array([self.env.data.xmat[r.base].reshape(3,3)[2,2] for r in self.env.robots])
        body_v=np.array([r["linear_velocity_mps"] for r in ct["robots"]])
        hands=np.asarray(ct["contacts"]["hand_contact"],dtype=bool)
        floor=sum(p["force_on_box_N"][2] for p in ct["contacts"]["pairs"]
                  if p["other_geom"] in ("floor","initial_box_support","target_box_support"))
        mg=self.env.config["box_mass_kg"]*9.81
        dt=1/self.env.config["coordination_hz"]
        fallen=min(z)<.28 or min(upright)<.45
        if self.stage=="transport":
            dropped=floor>.70*mg and not hands.all()
            self.drop_time=self.drop_time+dt if dropped else 0.
            if fallen or self.drop_time>=.4-1e-8:
                self._start_recovery(ct,"carrier_posture" if fallen else "load_on_ground")
        elif self.recovery_count and self.stage in ("reapproach","approach","acquire","lift") and fallen:
            self._start_recovery(ct,"posture_during_regrasp")
        if self.stage=="recover":
            safe=(min(z)>.60 and min(upright)>.85 and np.linalg.norm(body_v,axis=1).max()<.38
                  and floor>.65*mg and np.linalg.norm(vel)<.14)
            self.standing_time=self.standing_time+dt if safe else 0.
            if self.standing_time<.4-1e-8:
                self.last_reward={"stage":"recover","rewards":[]}
                return {"latents":self.standing_latent,"object_targets_m":np.repeat(box[None],2,axis=0)}
            self._restart_pickup(ct,box)
        if self.stage=="reapproach":
            return self._reapproach(ct,box,z,upright)
        prior=self.stage
        update=super().__call__(ct)
        if self.recovery_count and prior!=self.stage:
            pressure=np.asarray(ct["contacts"]["box_face"]["side_pressure_N"])
            self._note("stage",ct,old=prior,new=self.stage,side_pressure_N=pressure.tolist(),
                       floor_support_N=float(floor),root_z_m=z.tolist())
            if self.stage=="failed" and prior in ("approach","acquire","lift"):
                self._start_recovery(ct,getattr(self,"failure_reason",None) or "retry_pickup")
                self.last_reward={"stage":"recover","rewards":[]}
                return {"latents":self.standing_latent,"object_targets_m":np.repeat(box[None],2,axis=0)}
        return update

    def cooperative_feedback(self,env,index,torque):
        if self.stage in ("recover","reapproach"): return torque
        return super().cooperative_feedback(env,index,torque)
