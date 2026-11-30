"""Context-driven opposed heading and role support, independent of hand IK.
All corrections enter reward -> cached B -> z -> frozen policy; no root torque.
"""
import numpy as np
import torch
from axial_motion import heading_error_from_relative_rotation


def role_velocity_target(box_velocity,formation_error,teammate_delta,heading,role,speed):
    forward=np.array([np.cos(heading),np.sin(heading),0.])
    side=np.array([-np.sin(heading),np.cos(heading),0.])
    correction=np.r_[.3*np.asarray(formation_error)+.25*np.asarray(teammate_delta)[:2],0.]
    longitudinal=float(np.asarray(box_velocity)@forward)+float(np.clip(correction@forward,-.04,.04))
    longitudinal=role*np.clip(role*longitudinal,0.,speed+.04)
    lateral=float(np.clip((np.asarray(box_velocity)+correction)@side,-.035,.035))
    target=longitudinal*forward+lateral*side
    target[2]=box_velocity[2]
    return target


def constrain_reward(state,features,score,base_valid,relative_rotation,yaw_error,yaw_rate,role,stage,lateral_limit=.12):
    angle=heading_error_from_relative_rotation(state,relative_rotation)
    wanted_rate=float(np.clip(1.5*yaw_error-.25*yaw_rate,-.5,.5))
    pose=torch.exp(-(angle/.25).square())
    rate=torch.exp(-((4*state[:,63]-wanted_rate)/.20).square())
    valid=torch.ones_like(score,dtype=torch.bool) if base_valid is None else base_valid.clone()
    valid &= (-state[:,60]>.80)&(angle.abs()<=np.deg2rad(45))
    if stage=='transport':
        valid &= (role*features[:,0]>=-.015)&(features[:,1].abs()<=lateral_limit)
    score=score*(.10+.90*pose)*(.15+.85*rate)
    return score,valid,{'heading_pose':pose,'heading_rate':rate},{
        'heading_feedback_active':True,'desired_yaw_rate_radps':wanted_rate,
        'heading_error_deg':float(np.degrees(yaw_error)),
        'assigned_role':'forward' if role>0 else 'backward',
        'role_filter_active':stage=='transport','sample_heading_limit_deg':45.,
        'feasible_candidates':int(valid.sum())}
