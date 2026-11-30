"""Measured speed feedback changes reward targets and actor goal, never physics."""
import numpy as np


class SpeedTracker:
    def __init__(self,lookahead_base=.6):
        self.integral=0.
        self.command=0.
        self.lookahead=.6
        self.lookahead_base=lookahead_base

    def update(self,box_xy,goal_xy,velocity,requested,dt,captured=False):
        delta=np.asarray(goal_xy)-np.asarray(box_xy)
        distance=float(np.linalg.norm(delta));direction=delta/max(distance,1e-8)
        measured=float(np.asarray(velocity)@direction)
        desired=min(requested,max(0.,.4*(distance-.06)))
        error=desired-measured
        if captured:
            self.integral=0.;self.command=0.
            return np.zeros(2),np.asarray(goal_xy).copy(),dict(desired_speed=0.,measured_speed=measured,reward_speed=0.,lookahead=0.)
        if distance>.7:
            candidate=float(np.clip(self.integral+.25*error*dt,-.08,.15))
            raw=desired+.7*error+candidate
            if 0.<raw<.36 or (raw>=.36 and error<0) or (raw<=0 and error>0):self.integral=candidate
        else:self.integral*=np.exp(-dt/.5)
        raw=float(np.clip(desired+.7*error+self.integral,0.,.36))
        self.command+=float(np.clip(raw-self.command,-.20*dt,.15*dt))
        far=float(np.clip((distance-.4)/.5,0.,1.))
        wanted=(1-far)*max(.45,distance)+far*float(np.clip(self.lookahead_base+1.5*error+1.2*self.integral,.45,1.0))
        wanted=min(wanted,1.0)
        self.lookahead+=(1-np.exp(-dt/.25))*(wanted-self.lookahead)
        target=np.asarray(box_xy)+direction*self.lookahead
        return self.command*direction,target,dict(desired_speed=desired,measured_speed=measured,reward_speed=self.command,integral=self.integral,lookahead=self.lookahead)
