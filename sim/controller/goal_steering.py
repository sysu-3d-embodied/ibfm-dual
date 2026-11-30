"""Goal-relative steering and supported reward mixtures; no trajectory tracking."""
import numpy as np
import torch


def wrap(angle):
    return np.arctan2(np.sin(angle),np.cos(angle))


def update_arrival_capture(captured,distance,dt,outside_seconds,radius=.12):
    """A captured goal cannot remain motionless outside its acceptance radius."""
    if distance<=radius:return True,0.
    outside_seconds=outside_seconds+dt if captured else 0.
    if distance>max(.20,radius) or outside_seconds>=.5:return False,0.
    return captured,outside_seconds


def goal_command(box_xy,goal_xy,max_speed,previous_yaw,dt,velocity_xy=None):
    error=np.asarray(goal_xy)-np.asarray(box_xy)
    distance=float(np.linalg.norm(error))
    # Near arrival preserve the last reference: atan2 becomes ill-conditioned.
    raw=float(np.arctan2(error[1],error[0])) if distance>.12 else previous_yaw
    yaw=previous_yaw+float(np.clip(wrap(raw-previous_yaw),-.45*dt,.45*dt))
    speed=min(max_speed,.65*distance,np.sqrt(2*.20*distance))
    velocity=speed*error/max(distance,1e-8)
    # No heading-based speed multiplier and no original-path cross-track term.
    return velocity,wrap(yaw),distance


def supported_weights(score,valid,temperature=16.,min_ess=16.):
    """Flatten a peaky supported mixture; never add physically invalid rows."""
    positive=valid&torch.isfinite(score)&(score>0)
    if not bool(positive.any()):return torch.zeros_like(score),{'no_feasible_candidates':True,'effective_samples':0.,'temperature_used':0.}
    score=score.clamp_min(0);beta=float(temperature)
    count=int(positive.sum());target=min(float(min_ess),count)
    for _ in range(9):
        probability=torch.softmax((beta*score).masked_fill(~positive,-torch.inf),dim=0)
        weight=probability*score
        mixture=weight/weight.sum().clamp_min(1e-20)
        ess=float(1/mixture.square().sum())
        if ess>=target or beta==0:break
        beta=beta*.5 if beta>.25 else 0.
    return weight,{'no_feasible_candidates':False,'effective_samples':ess,
                   'temperature_used':beta,'feasible_candidates':count,'ess_target_met':ess>=target}


def steering_weight(error,yaw_rate,max_weight=.35,rate_damping=.25):
    desired=float(np.clip(1.2*error,-.5,.5))
    residual=desired-rate_damping*yaw_rate
    alpha=min(max_weight,abs(residual)/.5*max_weight)
    if abs(error)<np.deg2rad(2) and abs(yaw_rate)<.05:alpha=0.
    return (1 if residual>=0 else -1),alpha,desired


def terminal_goal_command(box_xy,goal_xy,max_speed,previous_yaw,dt,velocity_xy,terminal_yaw=None,captured=False,refined=False,heading_latch_radius=None,adaptive_approach=False,previous_lookahead=None):
    """Low-speed final approach with an explicit measured-position capture.
    The actor needs a lookahead beyond its ~30 cm learned goal deadband.
    Only this internal subgoal is biased; success uses the fixed real goal.
    Capture immediately removes the bias and requests a static carry.
    """
    delta=np.asarray(goal_xy)-np.asarray(box_xy);distance=float(np.linalg.norm(delta))
    direction=delta/max(distance,1e-8)
    terminal_radius=.30 if refined else .8
    latch_radius=terminal_radius if heading_latch_radius is None else heading_latch_radius
    if refined and distance>latch_radius+.05:terminal_yaw=None
    if terminal_yaw is None and distance<latch_radius:terminal_yaw=previous_yaw
    raw=float(np.arctan2(delta[1],delta[0])) if terminal_yaw is None else terminal_yaw
    yaw=wrap(previous_yaw+float(np.clip(wrap(raw-previous_yaw),-.2*dt,.2*dt)))
    desired=max_speed*(.7 if distance<terminal_radius else 1.)
    if adaptive_approach:desired=min(max_speed,.25*distance)
    measured=float(np.dot(velocity_xy,direction))
    speed=0. if captured else float(np.clip(desired-.3*(measured-desired),0.,max_speed))
    lookahead=0. if captured else min(.6,max(.45,distance))
    if adaptive_approach and not captured and distance<.6:
        # Supply extra actor goal distance only when measured progress is too
        # slow. A constant 45 cm lookahead can drive past the real destination.
        extra=.30*float(np.clip(1.-measured/max(desired,.02),0.,1.))
        wanted=min(.6,distance+extra)
        lookahead=wanted if previous_lookahead is None else previous_lookahead+(1.-np.exp(-dt/.15))*(wanted-previous_lookahead)
    target=np.asarray(goal_xy).copy() if captured and refined else np.asarray(box_xy)+direction*lookahead
    return speed*direction,yaw,target,terminal_yaw,{'goal_distance_m':distance,
        'desired_speed_mps':desired,'speed_mps':speed,'measured_toward_speed_mps':measured,
        'actor_lookahead_m':lookahead,'terminal_heading_latched':terminal_yaw is not None,'capture_active':bool(captured),
        'adaptive_approach':bool(adaptive_approach)}
