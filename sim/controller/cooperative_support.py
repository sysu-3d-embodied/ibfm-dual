"""Shared-object wrench allocation and bounded arm-motor compatibility feedback.

The I-BFM policies still command every actuated joint. This layer adds a bounded
arm torque residual using measured contacts; it cannot attach or move the box.
"""
import settled_frame
import numpy as np


def skew(x):
    a,b,c=np.asarray(x)
    return np.array([[0.,-c,b],[c,0.,-a],[-b,a,0.]])


def allocate_contacts(points,normals,active,center,wrench,mu=.8,squeeze=6.,limit=28.,force_prior=None):
    """Small convex least-squares allocation with conservative friction cones.

    A projected gradient solve minimizes common wrench error and departure
    from a symmetric compressive prior. Inactive hands always get zero force.
    The residual is reported rather than claiming an infeasible wrench was met.
    """
    points=np.asarray(points).reshape(4,3);normals=np.asarray(normals).reshape(4,3)
    active=np.asarray(active,dtype=bool).reshape(4);center=np.asarray(center)
    G=np.zeros((6,12));prior=np.zeros((4,3))
    for j in range(4):
        if active[j]:
            G[:3,3*j:3*j+3]=np.eye(3)
            G[3:,3*j:3*j+3]=skew(points[j]-center)
            prior[j]=squeeze*normals[j]
    if force_prior is not None:prior=np.asarray(force_prior).reshape(4,3)*active[:,None]
    scale=np.array([1.,1.,1.,4.,4.,4.]);A=scale[:,None]*G;b=scale*np.asarray(wrench)
    H=A.T@A+.04*np.eye(12);rhs=A.T@b+.04*prior.ravel()
    x=np.linalg.solve(H,rhs).reshape(4,3)
    step=.95/max(np.linalg.norm(H,ord=np.inf),1.)
    # Euclidean projection onto each truncated Coulomb cone reduces to one
    # scalar normal-pressure minimization followed by tangential scaling.
    def feasible(y):
        y=y.copy()
        for j in range(4):
            if not active[j]:y[j]=0.;continue
            n=normals[j];raw=float(y[j]@n);pressure=float(np.clip(raw,squeeze,limit))
            tangent=y[j]-raw*n
            if np.linalg.norm(tangent)>mu*pressure:
                pressure=float(np.clip((raw+mu*np.linalg.norm(tangent))/(1+mu*mu),squeeze,limit))
            tangent*=min(1.,mu*pressure/max(np.linalg.norm(tangent),1e-12))
            y[j]=pressure*n+tangent
        return y
    x=feasible(x)
    for _ in range(24):x=feasible((x.ravel()-step*(H@x.ravel()-rhs)).reshape(4,3))
    return x.reshape(2,2,3),G@x.ravel()-np.asarray(wrench)


def internal_force_prior(prior,points,wanted):
    """Set two axial internal-force components without changing box wrench."""
    result=np.asarray(prior,dtype=float).copy()
    for h in range(2):
        partner=1-h
        axis=points[1,partner]-points[0,h]
        length=float(np.linalg.norm(axis))
        if length<1e-8:continue
        axis=axis/length
        current=.5*float((result[0,h]-result[1,partner])@axis)
        correction=(wanted-current)*axis
        result[0,h]+=correction;result[1,partner]-=correction
    return result


class CooperativeSupport:
    def __init__(self,env):
        self.env=env;self.target=np.zeros((2,2,3));self.filtered=np.zeros((2,2,3))
        self.integral=np.zeros((2,2,3));self.last_step=-1;self.start=None
        self.points=np.zeros((2,2,3));self.normals=np.zeros((2,2,3))
        self.velocity=np.zeros(3);self.angular=np.zeros(3);self.active=np.zeros((2,2),bool)
        self.diagnostics={};self.last_correction=np.zeros((2,29))

    def palm_contact_compliance(self,env,index,torque,c):
        """Bounded measured contact-moment compliance; no position IK/targets.

        Only three wrist motor residuals, while the policy retains every
        joint position command. Contact force at fingertips may tip the hand
        toward its palmar surface instead of being opposed by a rigid wrist.
        """
        limit=env.config.get('palm_contact_moment',0.)
        if not limit or c.stage not in ('transport','lower'):return torque
        import mujoco
        from real_palm import CENTERS,NORMALS
        out=torque.copy();robot=env.robots[index];con=env.contacts()
        boxR=settled_frame.rotation(env)
        for h,body in enumerate(robot.hands):
            pairs=[p for p in con['pairs'] if p.get('robot_index')==index and p.get('hand_index')==h and p['normal_load_N']>.1]
            if not pairs:continue
            R=env.data.xmat[body].reshape(3,3);center=env.data.xpos[body]+R@CENTERS[h]
            side=(1 if h==0 else -1)*(1 if index==0 else -1);wanted=-side*boxR[:,1]
            actual=R@NORMALS[h]
            reaction=-sum((np.cross(np.array(p['position_m'])-center,np.array(p['force_on_box_N'])) for p in pairs),np.zeros(3))
            reaction-=wanted*(reaction@wanted)
            J=np.zeros((3,env.model.nv));Jr=np.zeros_like(J);mujoco.mj_jac(env.model,env.data,J,Jr,center,body)
            angular=Jr@env.data.qvel
            moment=.8*np.cross(actual,wanted)+.5*np.clip(reaction,-.7,.7)-.04*angular
            wrist=np.arange(19+7*h,22+7*h)
            out[wrist]+=np.clip(Jr[:,robot.dof[wrist]].T@moment,-limit,limit)
        return out

    def update(self,ct,c):
        box=np.array(ct['object']['position_m']);R=np.array(ct['object']['geometry_rotation_world'])
        v=np.array(ct['object']['linear_velocity_mps']);omega=np.array(ct['object']['angular_velocity_radps'])
        self.active=np.array(ct['contacts']['hand_contact']);self.velocity=c.shared_box_velocity.copy()
        if self.start is None and self.active.all() and c.stage=='transport':self.start=ct['time_s']
        from environment import HAND_OFFSETS
        for i,r in enumerate(self.env.robots):
            for h,body in enumerate(r.hands):
                pairs=[p for p in ct['contacts']['pairs'] if p['robot_index']==i and p['hand_index']==h and p['normal_load_N']>1e-5]
                default=self.env.data.xpos[body]+self.env.data.xmat[body].reshape(3,3)@HAND_OFFSETS[h]
                self.points[i,h]=default
                normal=-R[:,1]*((1 if h==0 else -1)*(1 if i==0 else -1))
                if pairs:
                    weights=np.array([p['normal_load_N'] for p in pairs]);weights/=weights.sum()
                    self.points[i,h]=weights@np.array([p['position_m'] for p in pairs])
                    normal=np.sum([p['normal_force_on_box_N'] for p in pairs],axis=0)
                    normal/=max(np.linalg.norm(normal),1e-8)
                self.normals[i,h]=normal
        mass=ct['object']['mass_kg'];floor=max(0.,sum(p['force_on_box_N'][2] for p in ct['contacts']['pairs'] if p['other_geom']=='floor'))
        desired_acc=np.clip(3.*(self.velocity-v),-.6,.6)
        desired_acc[2]+=np.clip(4.*(c.height-box[2]),-.6,.6)
        force=mass*desired_acc;force[2]+=max(0.,mass*9.81-floor)
        if c.stage=='lower':force[:2]=np.clip(35.*(c.destination[:2]-box[:2])-6.*v[:2],-6.,6.)
        force[2]=np.clip(force[2],0.,1.6*mass*9.81)
        if c.stage=='lower':force[2]*=1.-getattr(c,'ground_transfer',0.)
        tilt_axis=np.cross(R[:,2],np.array([0.,0.,1.]))
        yaw=float(np.arctan2(R[1,0],R[0,0]));yaw_error=np.arctan2(np.sin(c.travel_yaw-yaw),np.cos(c.travel_yaw-yaw))
        moment=(6. if self.env.config.get('real_palm') else 2.5)*tilt_axis-.6*omega;moment[2]=.5*yaw_error-.25*omega[2]
        self.angular=np.clip(1.5*tilt_axis,-.25,.25);self.angular[2]=np.clip(.5*yaw_error,-.15,.15)
        squeeze=max(6.,1.5*mass*9.81/(4*self.env.config['box_friction'][0]))
        prior=np.array(ct['contacts']['hand_force_on_box_N'])
        internal_targets=[]
        separation_limit=self.env.config.get('lower_separation_force',0) if c.stage=='lower' else self.env.config.get('transport_separation_force',0) if c.stage=='transport' else 0.
        self.separation_enabled=False
        if self.active.all() and separation_limit:
            clearance=ct['contacts'].get('body_box_clearance',[])
            gap=min((x['distance_m'] for x in clearance),default=.10)
            wanted=float(np.clip(100.*(.06-gap),0.,separation_limit))
            self.separation_enabled=gap<.06
            if c.stage=='transport' and self.env.config.get('path_spread_force',0.)>0:
                roots=np.array([robot['position_m'] for robot in ct['robots']])
                actual_distance=np.linalg.norm(roots[:,:2]-box[:2],axis=1)
                target_distance=np.linalg.norm(c.navigation.robot_positions[:,:2]-box[:2],axis=1)
                wanted=float(np.clip(35.*np.maximum(target_distance-actual_distance,0.).mean(),0.,self.env.config['path_spread_force']))
                self.separation_enabled=wanted>.1
            prior=internal_force_prior(prior,self.points,wanted)
            internal_targets=[wanted,wanted]
            # Equal opposite forces along each connecting contact line have
            # zero net box force AND moment. Cone projection remains active.
        self.target,residual=allocate_contacts(self.points,self.normals,self.active,box,np.r_[force,moment],
            mu=.8*self.env.config['box_friction'][0],squeeze=squeeze,
            force_prior=prior)
        self.diagnostics={'desired_object_wrench':np.r_[force,moment].tolist(),
            'allocated_hand_forces_N':self.target.tolist(),'allocation_residual':residual.tolist(),
            'ground_load_transfer':float(getattr(c,'ground_transfer',0.)),
            'internal_separation_targets_N':internal_targets,
            'active':self.active.tolist(),'friction_margin':.8,'arm_residual_limit_Nm':2.5,
            'last_arm_residual_max_Nm':float(np.abs(self.last_correction).max())}

    def feedback(self,env,index,torque,c):
        if c.stage not in ('transport','lower') or self.start is None:return torque
        import mujoco
        from environment import HAND_OFFSETS
        contacts=env.contacts();flags=np.asarray(contacts['hand_contact'],bool)
        if self.last_step!=env.physics_steps:
            alpha=1-np.exp(-env.model.opt.timestep/.06)
            self.filtered+=alpha*(np.asarray(contacts['hand_force_on_box_N'])-self.filtered)
            self.last_step=env.physics_steps
        out=torque.copy();robot=env.robots[index]
        ramp=min(1.,max(0.,(env.data.time-self.start)/1.))
        tilt=np.degrees(np.arccos(np.clip(settled_frame.rotation(env)[2,2],-1.,1.)))
        gain=float(np.clip((tilt-3.)/12.,0.,1.))
        active_z=self.points[:,:,2][flags]
        center_z=float(active_z.mean()) if active_z.size else 0.
        force_error=self.target[:,:,2]-self.filtered[:,:,2]
        mean_error=float(force_error[flags].mean()) if flags.any() else 0.
        for h,body in enumerate(robot.hands):
            arm=np.arange(15+7*h,22+7*h)
            if not flags[index,h]:self.integral[index,h]*=.9;self.last_correction[index,arm]=0.;continue
            pairs=[p for p in contacts['pairs'] if p['robot_index']==index and p['hand_index']==h]
            point=np.mean([p['position_m'] for p in pairs],axis=0) if pairs else env.data.xpos[body]+env.data.xmat[body].reshape(3,3)@HAND_OFFSETS[h]
            J=np.zeros((3,env.model.nv));Jr=np.zeros_like(J);mujoco.mj_jac(env.model,env.data,J,Jr,point,body)
            measured_v=J@env.data.qvel
            differential=force_error[index,h]-mean_error
            self.integral[index,h,2]=np.clip(self.integral[index,h,2]+.5*env.model.opt.timestep*gain*np.clip(differential,-12.,12.),-3.,3.)
            level=40.*(center_z-point[2])-.8*(measured_v[2]-self.velocity[2])
            force=np.array([0.,0.,gain*(.25*np.clip(differential,-12.,12.)+np.clip(level,-8.,8.)+self.integral[index,h,2])])
            if c.stage=='transport' and flags.all():
                # A bounded horizontal force couple realizes the shared yaw
                # objective through the existing palm contacts and arm motors.
                # Opposite tangential forces have zero net horizontal force.
                R=settled_frame.rotation(env)
                yaw=np.arctan2(R[1,0],R[0,0])
                error=np.arctan2(np.sin(c.travel_yaw-yaw),np.cos(c.travel_yaw-yaw))
                omega=env._body_state(env.box_body)['angular_velocity_radps'][2]
                moment=float(np.clip(2.5*error-.6*omega,-1.8,1.8))
                offsets=self.points[:,:,:2]-self.points[:,:,:2].mean(axis=(0,1))
                tangent=np.array([-offsets[index,h,1],offsets[index,h,0]])
                force[:2]+=moment*tangent/max(float((offsets*offsets).sum()),.05)
            if c.stage=='lower':
                # Track the common force and velocity during load transfer.
                force+=.12*np.clip(self.target[index,h]-self.filtered[index,h],-18.,18.)
                force[2]+=.6*(self.velocity[2]-measured_v[2])
            residual=ramp*np.clip(J[:,robot.dof[arm]].T@force,-2.5,2.5)
            out[arm]+=residual;self.last_correction[index,arm]=residual
        return out
