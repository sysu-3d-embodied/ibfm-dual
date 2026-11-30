"""Palm pose/pressure feedback through real arm motors, around frozen I-BFM.

IK operates on a scratch data object only. The simulated floating bases, box,
and robot joints are never repositioned by the controller.
"""
import mujoco
import settled_frame
import numpy as np


class PalmControl:
    def __init__(self,env):
        self.env=env;self.scratch=mujoco.MjData(env.model)
        # Measured proximal palm surface, not the recessed centre or fingertips.
        self.centers=np.array([[.080,-.016,0.],[.080,.016,0.]])
        self.targets=np.zeros((2,2,3));self.rotations=np.zeros((2,2,3,3))
        self.commands=np.zeros((2,29));self.last_step=-1
        self.pose_errors=np.zeros((2,2,2));self.blend=np.zeros(2)
        self.engaged=np.zeros(2,dtype=bool)
        self.ik_seeds={}
        self.depth=np.full((2,2),.004)
        self.posture_ref=None

    def frame(self,c,i,h):
        e=self.env;R=settled_frame.rotation(e)
        # A common task orientation prevents one premature contact rotating the
        # targets away from the other hand and feeding the resulting yaw error.
        yaw=float(getattr(c,'travel_yaw',e.config['robot_yaws_rad'][0]));a,b=np.cos(yaw),np.sin(yaw)
        level=np.array([[a,-b,0.],[b,a,0.],[0.,0.,1.]])
        # Flat palm on the actual side face; the four fingers point along X.
        side=(1 if h==0 else -1)*(1 if i==0 else -1)
        p=np.array([(-1 if i==0 else 1)*e.config['grip_x_m'],side*e.config['box_size_m'][1]/2,.12])
        depth=self.depth[i,h]
        p[1]-=side*depth
        target=e.data.xpos[e.box_body]+level@p
        if c.stage=='acquire':target[2]=min(target[2],.30)
        if c.stage in ('lift','transport','lower'):
            target[2]+=np.clip(.5*(c.height-e.data.xpos[e.box_body,2]),-.035,.035)
        # Fingers point above the top edge. Otherwise their pads protrude
        # beyond the recessed palm and block actual palm/side-face contact.
        angle=np.pi/4;ca,sa=np.cos(angle),np.sin(angle)
        wanted=level@(np.eye(3) if i==0 else np.diag([-1.,-1.,1.]))@np.array([[ca,0.,-sa],[0.,1.,0.],[sa,0.,ca]])
        if e.config.get('palm_face')=='end':
            outward=level[:,0]*(-1 if i==0 else 1)
            target=e.data.xpos[e.box_body]+level@np.array([(-1 if i==0 else 1)*(e.config['box_size_m'][0]/2-depth),side*.105,.10])
            if c.stage in ('lift','transport','lower'):target[2]+=np.clip(.5*(c.height-e.data.xpos[e.box_body,2]),-.035,.035)
            finger=level@np.array([0.,side,0.])
            wrist_y=outward*(1 if h==0 else -1)
            wanted=np.column_stack([finger,wrist_y,np.cross(finger,wrist_y)])
        return target,wanted

    def virtual_target(self,c,i,h,official):
        p,R=self.frame(c,i,h)
        return p+R@(official-self.centers[h])

    def update(self,c):
        e=self.env;m=e.model;d=self.scratch
        pressure=np.array(e.contacts()['hand_normal_contact_load_N'])
        self.depth=np.clip(self.depth+.0007*.02*(c.force_target-pressure),-.04,.015)
        if self.posture_ref is None:self.posture_ref=np.array([e.data.qpos[r.qpos[[14,1,7]]] for r in e.robots])
        fraction=np.clip((c.height-.15)/.60,0,1)
        lean=.4*(1-fraction) if c.stage in ('lift','lower') else .4 if c.stage=='acquire' else 0.
        for i,r in enumerate(e.robots):
            goal=np.array([lean,.30,-.30])
            if e.data.xpos[r.base,2]>.60:self.posture_ref[i,1:]=e.data.qpos[r.qpos[[1,7]]]
            self.posture_ref[i]+=np.clip(goal-self.posture_ref[i],[-.008,-.006,-.006],[.008,.006,.006])
            self.commands[i]=e.data.qpos[r.qpos]
            for h,body in enumerate(r.hands):
                target,wanted=self.frame(c,i,h);self.targets[i,h]=target;self.rotations[i,h]=wanted
                arm=np.arange(15+7*h,22+7*h);qa=r.qpos[arm];va=r.dof[arm]
                d.qpos[:]=e.data.qpos;d.qvel[:]=0
                if (i,h) in self.ik_seeds:d.qpos[qa]=self.ik_seeds[i,h]
                for _ in range(10):
                    mujoco.mj_kinematics(m,d);mujoco.mj_comPos(m,d)
                    R=d.xmat[body].reshape(3,3);point=d.xpos[body]+R@self.centers[h]
                    q=np.zeros(4);error=np.zeros(3)
                    mujoco.mju_mat2Quat(q,(wanted@R.T).reshape(-1))
                    if q[0]<0:q=-q
                    mujoco.mju_quat2Vel(error,q,1.)
                    J=np.zeros((3,m.nv));Jr=np.zeros_like(J)
                    mujoco.mj_jac(m,d,J,Jr,point,body)
                    normal=wanted[:,1]
                    # Palm normal is essential; in-plane finger direction is
                    # a soft preference so a wrist limit cannot block seating.
                    W=.12*np.eye(3)-.115*np.outer(normal,normal)
                    A=np.r_[J[:,va],W@Jr[:,va]]
                    delta=A.T@np.linalg.solve(A@A.T+.005**2*np.eye(6),np.r_[target-point,W@error])
                    d.qpos[qa]=np.clip(d.qpos[qa]+np.clip(delta,-.12,.12),e.physical_limits[i,arm,0],e.physical_limits[i,arm,1])
                self.ik_seeds[i,h]=d.qpos[qa].copy()
                # Bound the per-tick target movement even while the floor is
                # temporarily outside the arms' reachable workspace.
                self.commands[i,arm]=e.data.qpos[qa]+np.clip(d.qpos[qa]-e.data.qpos[qa],-.22,.22)
                actual=e.data.xmat[body].reshape(3,3)
                self.pose_errors[i,h]=[np.linalg.norm(target-(e.data.xpos[body]+actual@self.centers[h])),
                    np.arccos(np.clip((np.trace(actual.T@wanted)-1)/2,-1,1))]
        self.last_step=e.policy_steps

    def feedback(self,c,index,torque):
        e=self.env
        if c.stage=='release':return c.release_compliance(e,index,torque)
        if c.stage not in ('acquire','lift','transport','lower'):return torque
        if self.last_step!=e.policy_steps:self.update(c)
        r=e.robots[index];out=torque.copy()
        ramp=np.clip((e.data.time-c.stage_start)/.6,0,1)
        blend=e.config.get('palm_arm_blend',.9)*ramp;self.blend[index]=blend
        for h,body in enumerate(r.hands):
            arm=np.arange(15+7*h,22+7*h);va=r.dof[arm]
            kp=np.array([70.,70.,55.,65.,20.,20.,20.]);kd=np.array([2.,2.,1.5,2.,.7,.7,.7])
            servo=e.data.qfrc_bias[va]+kp*(self.commands[index,arm]-e.data.qpos[r.qpos[arm]])-kd*e.data.qvel[va]
            ready=np.clip((.65-e.data.xpos[r.base,2])/.15,0,1) if c.stage=='acquire' else 1.
            out[arm]=(1-blend*ready)*out[arm]+blend*ready*servo
            point=e.data.xpos[body]+e.data.xmat[body].reshape(3,3)@self.centers[h]
            error=self.targets[index,h]-point
            if np.linalg.norm(error)<.25:
                J=np.zeros((3,e.model.nv));Jr=np.zeros_like(J)
                mujoco.mj_jac(e.model,e.data,J,Jr,point,body)
                normal=self.rotations[index,h][:,1]*(1 if h==0 else -1)
                force=120*error-6*(J@e.data.qvel-c.context_box_velocity)-c.force_target*normal
                if c.stage in ('lift','transport','lower'):force[2]+=c.vertical_force_targets[index,h]
                arm=np.arange(15+7*h,22+7*h)
                out[arm]+=blend*ready*np.clip(J[:,r.dof[arm]].T@np.clip(force,-12.,12.),-2.,2.)
        if c.stage in ('acquire','lower'):
            goal=.31 if c.stage=='acquire' else np.clip(.35+.41*(c.height-.15)/.60,.35,.76)
            error=max(0.,e.data.xpos[r.base,2]-goal-.02)
            correction=np.array([-min(8.,70*error),min(14.,140*error),-min(4.,40*error)])
            for side in (0,6):out[np.array([0,3,4])+side]+=ramp*correction
        q=e.data.qpos[r.qpos[14]];dq=e.data.qvel[r.dof[14]]
        target=self.posture_ref[index,0]
        servo=e.data.qfrc_bias[r.dof[14]]+40*(target-q)-4*dq
        out[14]=(1-blend)*out[14]+blend*servo
        stance=np.clip((.60-e.data.xpos[r.base,2])/.10,0,1)*ramp
        if stance>0:
            for k,joint in [(1,1),(2,7)]:
                q=e.data.qpos[r.qpos[joint]];dq=e.data.qvel[r.dof[joint]]
                target=self.posture_ref[index,k]
                servo=e.data.qfrc_bias[r.dof[joint]]+70*(target-q)-4*dq
                out[joint]=(1-stance)*out[joint]+stance*servo
        return out
