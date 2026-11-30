"""Official phase/height latent schedule plus bounded ct reward adaptation.

No IK, joint-pose command, root force, contact fabrication or box constraint.
Reach planning selects measured FK samples; it never solves for joint angles.
"""
import json
import numpy as np
import torch
import joblib
from environment import REPO, HERE, HAND_OFFSETS


class OfficialPickup:
    def __init__(self, c):
        self.c=c;self.e=c.env;self.p=c.policy
        self.dt=1/self.e.config['coordination_hz']
        folder=REPO/'tasks/carry_box/latents'
        def load(name):
            return torch.as_tensor(joblib.load(folder/f'{name}.pkl'),device=self.p.device,dtype=c.S.dtype).reshape(1,-1)
        self.approach=load('z_approach')
        self.base_lift=load('z_lift')
        # Match the official HeightBandedController activation condition.
        h=c.ground_height
        self.height_profile_enabled=bool(c.destination[2]>=.50 and (.30<=h<.50 or h>=.65))
        self.turn={int(k):torch.as_tensor(v,device=self.p.device,dtype=c.S.dtype).reshape(1,-1)
                   for k,v in joblib.load(folder/'z_turn.pkl').items()}
        self.skills={skill:{band:load(f'z_{skill}_{band}') for band in ('low','mid','high')}
                     for skill in ('acquire','lift')}
        self.modes=['approach','approach'];self.contact_stable=0.;self.lift_stable=0.;self.lost_contact=0.
        self.last_time=-1.;self.diagnostics={};self.initial_height=c.ground_height
        self.plan=self.reach_plan()
        self.standoff=np.full(2,self.plan['root_standoff_m'])
        self.reach_ready=np.zeros(2)

    def tensor(self,x):
        return torch.as_tensor(x,device=self.p.device,dtype=self.c.S.dtype)

    def banded(self,skill,height):
        centres=np.array([.325,.61,.91]);names=['low','mid','high']
        if height<=centres[0]:return self.skills[skill]['low'],'low'
        if height>=centres[2]:return self.skills[skill]['high'],'high'
        j=0 if height<=centres[1] else 1
        a=float((height-centres[j])/(centres[j+1]-centres[j]))
        return self.p.model.project_z((1-a)*self.skills[skill][names[j]]+a*self.skills[skill][names[j+1]]),names[j]+'_'+names[j+1]

    def reach_plan(self):
        c=self.c;S=c.S.detach().cpu().numpy();F=c.F.detach().cpu().numpy()
        P=c.palm_bank_offsets.detach().cpu().numpy()
        half=np.array(self.e.config['box_size_m'])/2
        grip_x=half[0]-.075
        # P is a palm-minus-object vector in root coordinates, NOT palm-minus-root.
        palm_root=P+S[:,None,64:67]
        valid=((S[:,82:84]>.5).all(-1)&(-S[:,60]>.90)&(F[:,5]>.9)
               &(abs(F[:,3]-c.ground_height)<.14)&(F[:,4]>.35)&(F[:,4]<.82)
               &(palm_root[:,:,0].min(-1)>.12)&(palm_root[:,:,0].max(-1)<.55))
        ids=np.flatnonzero(valid)
        if len(ids)<8:raise ValueError('Insufficient real FK grasp samples for reach planning')
        width_error=np.mean((abs(P[ids,:,1])-half[1])**2,axis=1)
        height_error=(F[ids,3]-c.ground_height)**2
        score=width_error/.07**2+height_error/.10**2
        ids=ids[np.argsort(score)[:min(64,len(ids))]]
        forward=float(np.median(palm_root[ids,:,0]))
        distance=float(np.clip(grip_x+.75*forward,half[0]+.11,half[0]+.34))
        height=float(np.clip(c.ground_height+np.median(P[ids,:,2]),c.ground_height-.04,half[2]*2-.04))
        return {'method':'forward-kinematic state-library reach envelope; no inverse kinematics',
                'box_size_m':(2*half).tolist(),'supporting_samples':len(ids),'sample_indices':ids.tolist(),
                'median_palm_forward_from_root_m':forward,'root_standoff_m':distance,
                'arm_extension_fraction':.75,'official_height_profile_enabled':self.height_profile_enabled,
                'grip_x_m':grip_x,'palm_height_world_m':height,
                'root_height_m':float(np.median(F[ids,4])),
                'minimum_root_standoff_m':float(half[0]+.11),
                'planned_targets_are_not_physical_contacts':True}

    def reward_latent(self,i,ct,mode,base,velocity,target_relative,palm_relative,height,root_height,yaw_error):
        c=self.c;S,F=c.S,c.F
        speed=torch.exp(-((F[:,:2]-self.tensor(velocity[:2]))/.18).square().sum(-1))
        posture=(-S[:,60]).clamp(0,1)
        rate=torch.exp(-((4*S[:,63]-float(np.clip(1.5*yaw_error,-.5,.5)))/.30).square())
        if mode=='approach':
            r=.65*speed+.25*rate+.10*posture
            valid=(F[:,4]>.60)&(posture>.85)
        else:
            hands=torch.exp(-((c.palm_bank_offsets-self.tensor(palm_relative)[None])/.10).square().sum(-1)).mean(-1)
            contact=S[:,82:84].clamp(0,1).amin(-1)
            body=torch.exp(-((S[:,64:67]-self.tensor(target_relative))/.18).square().mean(-1))
            level=F[:,5].clamp(0,1)
            h=torch.exp(-((F[:,3]-height)/.12).square())
            # Skill prior carries the posture transition; do not fix an early squat.
            r=.35*hands+.20*contact+.15*body+.10*h+.10*speed+.05*level+.05*rate
            valid=(posture>.8)&(F[:,4]>.30)&(F[:,5]>.8)
        valid &= torch.isfinite(r)
        if not bool(valid.any()):raise ValueError('No valid ct reward candidates')
        similarity=c.B_unit@torch.nn.functional.normalize(base[0],dim=0)
        logits=10*r+2*similarity
        logits=logits.masked_fill(~valid,-torch.inf)
        w=torch.softmax(logits,dim=0)*r.clamp_min(1e-6)
        z=self.p.model.project_z(w[None]@c.B)
        q=w/w.sum()
        return z,{'effective_samples':float(1/q.square().sum()),'reward_mean':float(q@r),
                  'feasible_candidates':int(valid.sum()),'heading_feedback_active':True,
                  'turn_source_actual':'official_skill_with_ct_reward','no_feasible_candidates':False}

    def step(self,ct):
        c,e=self.c,self.e;t=float(ct['time_s']);box=np.array(ct['object']['position_m'])
        roots=np.array([r['position_m'] for r in ct['robots']]);rv=np.array([r['linear_velocity_mps'] for r in ct['robots']])
        vel=np.array(ct['object']['linear_velocity_mps']);R=np.array(ct['object']['geometry_rotation_world'])
        up=float(R[2,2]);floor=sum(p['force_on_box_N'][2] for p in ct['contacts']['pairs'] if p['other_geom']=='floor')
        contact=np.array(ct['contacts']['hand_contact'],dtype=bool)
        pressure=np.array(ct['contacts']['box_face']['side_pressure_N'])
        # Stable solved compressive contact, not planned markers or visual overlap.
        four=bool(contact.all() and (pressure>1.).all())
        self.contact_stable=self.contact_stable+self.dt if four else 0.
        c.peak_height=max(c.peak_height,float(box[2]))
        alpha=1-np.exp(-self.dt/.25)
        c.context_root_velocity+=alpha*(rv-c.context_root_velocity)
        c.context_box_velocity+=alpha*(vel-c.context_box_velocity)
        for i,r in enumerate(e.robots):
            for h,b in enumerate(r.hands):
                if contact[i,h]:
                    if t-c.last_hand_contact[i,h]>.25:
                        point=e.data.xpos[b]+e.data.xmat[b].reshape(3,3)@HAND_OFFSETS[h]
                        c.grasp_offsets[i,h]=R.T@(point-box)
                        c.grasp_rotations[i,h]=R.T@e.data.xmat[b].reshape(3,3)
                    c.last_hand_contact[i,h]=t
        if min(roots[:,2])<.28 or min(float(e.data.xmat[r.base].reshape(3,3)[2,2]) for r in e.robots)<.45:
            c.failure_reason='robot_posture_limit';c._change('failed',t)
        if c.stage=='settle' and t>=1.:c._change('approach',t)
        distance=np.linalg.norm(roots[:,:2]-box[:2],axis=1)
        if c.stage=='approach':
            for i in range(2):
                if distance[i]<=self.standoff[i]+.04 or contact[i].any():self.modes[i]='acquire'
            if all(m=='acquire' for m in self.modes):c._change('acquire',t)
            elif t-c.stage_start>20.:c.failure_reason='approach_timeout';c._change('failed',t)
        if c.stage=='acquire':
            if self.contact_stable>=.2:
                c.pickup_root_heights=roots[:,2].copy();c.pickup_joints=np.array([e.data.qpos[r.qpos]-e.defaults for r in e.robots])
                c.grasp_active=True;c.height=float(box[2]);c._change('lift',t)
                c.events[-1].update(measured_side_pressure_N=pressure.tolist(),stable_contact_s=self.contact_stable)
            elif t-c.stage_start>30.:c.failure_reason='four_box_face_contacts_not_established';c._change('failed',t)
        if c.stage=='lift':
            self.lost_contact=self.lost_contact+self.dt if not four else 0.
            if self.lost_contact>.4 and c.allow_grounded_reacquire():
                c._change('acquire',t);self.initial_height=float(box[2]);self.lost_contact=0.
                c.events[-1]['reason']='reacquire_after_actual_contact_loss'
            else:
                c.height=min(e.config['carry_height_m'],box[2]+.06,c.height+.08*self.dt) if four else float(box[2])
                ready=four and floor<1. and up>np.cos(np.deg2rad(15)) and box[2]>=e.config['carry_height_m']-.08 and np.linalg.norm(vel)<.25
                self.lift_stable=self.lift_stable+self.dt if ready else 0.
                if self.lift_stable>=.5:
                    c.formation_offsets=roots-box;c.formation_offsets[:,2]=0
                    c._change('transport',t)
                    c.events[-1].update(stable_loaded_contact_s=self.lift_stable,floor_support_N=float(floor))
                elif t-c.stage_start>35.:c.failure_reason='lift_timeout';c._change('failed',t)
        if c.stage=='transport':return None
        if c.stage in ('settle','failed'):
            c.last_reward={'stage':c.stage,'height_target':float(box[2]),'rewards':[],'official_pickup':{'reach_plan':self.plan}}
            return {'latents':c.standing_latent,'object_targets_m':np.repeat(box[None],2,axis=0)}
        if c.stage!='lift':c.height=float(box[2])
        z=[];diagnostics=[];targets=[];yaw_errors=[]
        for i,r in enumerate(e.robots):
            rot=e.data.xmat[r.base].reshape(3,3);yaw=np.arctan2(rot[1,0],rot[0,0]);sign=-1 if i==0 else 1
            axis=R[:,0].copy();axis[2]=0;axis/=max(np.linalg.norm(axis),1e-8)
            point=box.copy()+sign*self.standoff[i]*axis
            desired_yaw=np.arctan2(-sign*axis[1],-sign*axis[0])
            yaw_error=np.arctan2(np.sin(desired_yaw-yaw),np.cos(desired_yaw-yaw))
            c.desired_yaws[i]=desired_yaw;yaw_errors.append(yaw_error)
            mode='lift' if c.stage=='lift' else self.modes[i]
            velocity=np.zeros(3);velocity[:2]=np.clip(1.2*(point[:2]-roots[i,:2])+.10*(rv[1-i,:2]-rv[i,:2]),-.20,.20)
            if mode=='approach':
                bearing=np.arctan2((rot.T@(box-roots[i]))[1],(rot.T@(box-roots[i]))[0])
                a=min(abs(bearing)/np.deg2rad(60),1.)*.90;direction=1 if bearing>=0 else -1
                base=self.p.model.project_z((1-a)*self.approach+a*self.turn[direction]);band='approach'
            else:
                if self.height_profile_enabled:
                    base,band=self.banded(mode,float(box[2]) if mode=='lift' else self.initial_height)
                else:
                    base,band=self.base_lift,'official_ground_fallback'
                if mode=='acquire' and not contact[i].any() and t-c.stage_start>4:
                    # Small inward target progression only through ct reward and policy.
                    self.standoff[i]=max(self.plan['minimum_root_standoff_m'],self.standoff[i]-.005*self.dt)
            anchor=R@e.object_anchors[i]
            palm=[]
            world_targets=[]
            for h in range(2):
                sy=(1 if h==0 else -1)*(1 if i==0 else -1)
                offset=np.array([sign*self.plan['grip_x_m'],sy*(e.config['box_size_m'][1]/2-.003),0.])
                p=box+R@offset
                p[2]=self.plan['palm_height_world_m']+(c.height-c.ground_height)
                world_targets.append(p.tolist())
                palm.append(rot.T@(p-box-anchor))
            root_height=self.plan['root_height_m'] if mode=='acquire' else .76
            relative=rot.T@(box+anchor-np.r_[point[:2],root_height])
            correction,diag=self.reward_latent(i,ct,mode,base,rot.T@velocity,relative,np.array(palm),c.height,root_height,yaw_error)
            mix=e.config.get('pickup_ct_mix',.12)
            if mode=='approach':mix=min(mix,.03)
            result=self.p.model.project_z((1-mix)*base+mix*correction)
            # Official z selection remains dominant, with a real context-dependent correction.
            z.append(result);targets.append(np.r_[box[:2],c.height])
            diag.update(palm_targets_world_m=world_targets,robot=i,mode=mode,height_band=band,ct_mix=mix,standoff_m=float(self.standoff[i]),distance_m=float(distance[i]),
                        official_reward_cosine=float(torch.nn.functional.cosine_similarity(base,correction)),
                        measured_hand_contacts=contact[i].tolist(),measured_side_pressure_N=pressure[i].tolist())
            diagnostics.append(diag)
        z=torch.cat(z);c.last_z_change=(1-torch.nn.functional.cosine_similarity(z,c.last_z)).detach().cpu().tolist();c.last_z=z
        c.heading_errors=np.array(yaw_errors)
        c.last_reward={'stage':c.stage,'height_target':c.height,'rewards':diagnostics,'z_cosine_change':c.last_z_change,
                       'heading_errors_deg':np.degrees(yaw_errors).tolist(),'actor_object_targets_m':[x.tolist() for x in targets],
                       'shared_box_velocity_target_world_mps':[0,0,float(np.clip(c.height-box[2],-.05,.08))],
                       'official_pickup':{'reach_plan':self.plan,'contact_stable_s':self.contact_stable,'floor_support_N':float(floor)}}
        return {'latents':z,'object_targets_m':targets}
