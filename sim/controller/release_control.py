"""After unloading, infer an object-free retreat from cached B and real context."""
import numpy as np
import torch
from goal_steering import supported_weights


class ReleaseController:
    def __init__(self,policy,bank):
        self.policy=policy;self.bank=bank

    def infer(self,ct,desired_yaws,previous):
        S,F,B=(self.bank[k] for k in ('state','features','B'))
        box=np.array(ct['object']['position_m']);result=[];diagnostics=[]
        for k,robot in enumerate(ct['robots']):
            root=np.array(robot['position_m']);distance=float(np.linalg.norm(root[:2]-box[:2]))
            w,x,y,z=robot['quaternion_wxyz']
            yaw=np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))
            error=np.arctan2(np.sin(desired_yaws[k]-yaw),np.cos(desired_yaws[k]-yaw))
            speed=-float(np.clip(.6*(.75-distance),0,.12))
            desired_rate=float(np.clip(1.2*error,-.35,.35))
            score=(torch.exp(-((F[:,0]-speed)/.12).square()-(F[:,1]/.10).square())
                   *torch.exp(-((4*S[:,63]-desired_rate)/.25).square())
                   *torch.exp(-((F[:,4]-.76)/.12).square())*(-S[:,60]).clamp(0,1))
            valid=(-S[:,60]>.90)&(F[:,4]>.58)&(S[:,82:84]<.5).all(-1)
            weight,diag=supported_weights(score,valid,12.,64.)
            if diag['no_feasible_candidates']:raise RuntimeError('No release locomotion support')
            inferred=self.policy.model.project_z(weight[None]@B)
            inferred=self.policy.model.project_z(.6*previous[k:k+1]+.4*inferred)
            result.append(inferred)
            diagnostics.append(dict(distance_m=distance,body_forward_speed_target_mps=speed,
                                    yaw_error_deg=float(np.degrees(error)),**diag))
        return torch.cat(result),diagnostics
