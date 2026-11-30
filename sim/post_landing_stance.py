"""Restore the original opposed approach geometry using frozen I-BFM actions after a drop."""
import math
import numpy as np
import torch


def align(coordinator, ct, box, heights, upright):
    c=coordinator
    env=c.env
    rotation=np.asarray(ct["object"]["geometry_rotation_world"])
    axis=np.asarray(rotation[:2,0]).copy()
    axis/=max(np.linalg.norm(axis),1e-8)
    across=np.array([-axis[1],axis[0]])
    trim=getattr(c,"trim_stance",False)
    capture=getattr(c,"capture_stance",False)
    if trim and not hasattr(c,"staging_bias"):
        c.staging_bias=np.zeros((2,3))
    latents=[]
    settled=[]
    geometry=[]
    for i,(side,robot) in enumerate(zip((-1.,1.),env.robots)):
        state=ct["robots"][i]
        root=np.asarray(state["position_m"])[:2]
        velocity=np.asarray(state["linear_velocity_mps"])[:2]
        omega=float(state["angular_velocity_radps"][2])
        target=box[:2]+side*c.staging_radius*axis
        error=target-root
        R=env.data.xmat[robot.base].reshape(3,3)
        yaw=math.atan2(R[1,0],R[0,0])
        front=-side*axis
        raw=math.atan2(front[1],front[0])-yaw
        angle=math.atan2(math.sin(raw),math.cos(raw))
        longitudinal=float(error@axis)
        transverse=float(error@across)
        in_position=abs(longitudinal)<.08 and abs(transverse)<(.065 if trim else .048)
        facing=abs(angle)<math.radians(9 if trim else 8)
        if capture:
            in_position=abs(longitudinal)<.10 and abs(transverse)<.085
            facing=abs(angle)<math.radians(12)
        stand=c.standing_latent[i:i+1]
        if in_position and facing:
            latent=stand
            if trim:c.staging_bias[i]*=.85
        else:
            velocity_cmd=1.8*error-.32*velocity
            if trim:
                dt=1/env.config["coordination_hz"]
                c.staging_bias[i,:2]=np.clip(c.staging_bias[i,:2]+.9*dt*error,-.19,.19)
                c.staging_bias[i,2]=np.clip(c.staging_bias[i,2]+.6*dt*angle,-.45,.45)
                velocity_cmd+=c.staging_bias[i,:2]+.6*error
            velocity_cmd*=min(1.,.32/max(np.linalg.norm(velocity_cmd),1e-8))
            local=(R.T@np.r_[velocity_cmd,0])[:2]
            yaw_rate=float(np.clip(1.8*angle-.15*omega,-1.,1.))
            if trim:yaw_rate=float(np.clip(yaw_rate+c.staging_bias[i,2],-1.,1.))
            walk=c._walk_latent(local,yaw_rate)
            if abs(angle)>math.radians(5 if trim else 12):
                turn=c.pickup.turn[1 if angle>=0 else -1]
                mix=min(.57,abs(angle)/1.5+.16*(trim and in_position))
                latent=c.policy.model.project_z((1-mix)*walk+mix*turn)
            else:
                latent=walk
        latents.append(latent)
        settled.append(bool(in_position and facing and np.linalg.norm(velocity)<(.23 if capture else .22 if trim else .15)
                            and abs(omega)<.40 and heights[i]>.63 and upright[i]>.87))
        geometry.append(dict(axial_error_m=longitudinal,lateral_error_m=transverse,
                             yaw_error_deg=math.degrees(angle),speed_mps=float(np.linalg.norm(velocity))))
    c.ready_time=c.ready_time+1/env.config["coordination_hz"] if all(settled) else 0.
    c.pickup.modes=["approach","approach"]
    c.last_reward={"stage":"reapproach","rewards":[],"ready":settled,"geometry":geometry}
    handoff=c.ready_time>=(.2 if capture else .3 if trim else .6)-1e-8
    if getattr(c,"settle_after_alignment",False):
        if handoff and c.aligned_since is None:c.aligned_since=float(ct["time_s"])
        if c.aligned_since is not None:
            if any(abs(v["lateral_error_m"])>.13 or abs(v["axial_error_m"])>.18 or abs(v["yaw_error_deg"])>19 for v in geometry):
                c.aligned_since=None
                c.ready_time=0.
            else:
                latents=[c.standing_latent[i:i+1] for i in range(2)]
        handoff=c.aligned_since is not None and float(ct["time_s"])-c.aligned_since>=.9-1e-8
    if handoff:
        c._change("approach",float(ct["time_s"]))
        c._note("aligned",ct,geometry=geometry,stable_s=c.ready_time)
        return c.pickup.step(ct)
    return {"latents":torch.cat(latents),"object_targets_m":np.repeat(box[None],2,axis=0)}