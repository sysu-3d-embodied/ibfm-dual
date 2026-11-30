from base202_recovery import Coordinator as Baseline
import numpy as np

class Coordinator(Baseline):
    def __call__(self,ct):
        # An object already resting at the destination must not be lifted and
        # dragged away merely because one palm is missing at the phase gate.
        # This uses measured support, geometry and speed; the score is unchanged.
        if self.stage=='transport':
            from settled_box import support_triangle_fraction
            t=float(ct['time_s']);box=np.asarray(ct['object']['position_m'])
            v=np.asarray(ct['object']['linear_velocity_mps'])
            R=np.asarray(ct['object']['geometry_rotation_world'])
            floor=sum(p['force_on_box_N'][2] for p in ct['contacts']['pairs'] if p['other_geom']=='floor')
            upright=min(self.env.data.xmat[r.base].reshape(3,3)[2,2] for r in self.env.robots)
            full_face=support_triangle_fraction(self.env,ct['contacts'],np.abs(self.env.data.geom_xmat[self.env.box_geom].reshape(3,3)[2]))>=.30
            ready=(np.linalg.norm(box-self.destination)<.18 and floor>.90*self.env.config['box_mass_kg']*9.81
                and full_face and R[2,2]>np.cos(np.deg2rad(8)) and np.linalg.norm(v)<.065
                and np.linalg.norm(ct['object']['angular_velocity_radps'])<.35 and upright>.70)
            self.destination_ground_since=(t if getattr(self,'destination_ground_since',None) is None else self.destination_ground_since) if ready else None
            if self.destination_ground_since is not None and t-self.destination_ground_since>=.1-1e-8:
                self._change('release',t);self.grasp_active=False
                self.env.dual_release_requested_at=t
                self.placement.release_anchor=box.copy()
                self.placement.capture_floor_touch(ct['contacts'],t)
                self.events[-1].update(trigger='measured_settled_destination_handoff',floor_support_N=float(floor),
                    full_face_support=bool(full_face),error_3d_m=float(np.linalg.norm(box-self.destination)),
                    speed_mps=float(np.linalg.norm(v)),release_robot_indices=[0,1])
        result=super().__call__(ct)
        if self.stage=='lower':
            box=np.asarray(ct['object']['position_m']);v=np.asarray(ct['object']['linear_velocity_mps'])
            self.shared_box_velocity=np.r_[self.placement.shared_xy_velocity(box,v),-self.placement.descent_speed]
            self.cooperative_support.update(ct,self)
            self.allocated_forces=self.cooperative_support.target.copy()
            self.vertical_force_targets=self.allocated_forces[:,:,2].copy()
        self.last_reward['bounded_support']=self.cooperative_support.diagnostics
        return result

    def cooperative_feedback(self,env,index,torque):
        output=super().cooperative_feedback(env,index,torque)
        if self.stage=='lower':
            output=self.cooperative_support.feedback(env,index,output,self)
        return output
