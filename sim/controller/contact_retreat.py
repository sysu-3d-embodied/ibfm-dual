"""Measured non-hand contact -> bounded, hysteretic outward motion command."""
import numpy as np


BODY_PARTS=('hip','knee','ankle','pelvis','thigh','shin','foot','torso','waist',
            'shoulder','elbow','upper_arm','forearm')


def measured_body_contact(pair):
    name=(pair['other_geom'] or '').lower()
    return (pair['robot_index'] in (0,1) and pair['hand_index'] is None and
            any(token in name for token in BODY_PARTS) and pair['normal_load_N']>.5 and
            np.linalg.norm(pair['force_on_box_N'])>.5)


class ContactRetreat:
    def __init__(self, speed=.08, max_distance=.16, measured_only=False):
        self.speed=speed;self.max_distance=max_distance
        self.measured_only=measured_only
        self.until=np.full(2,-1.);self.active=np.zeros(2,dtype=bool)
        self.offset=np.zeros((2,2));self.direction=np.zeros((2,2))
        self.origin=np.zeros((2,2));self.initialized=np.zeros(2,dtype=bool)
        self.origin_relative=np.zeros((2,2))
        self.force=np.zeros(2);self.names=[[],[]];self.limited=np.zeros(2,dtype=bool)
        self.clearance=np.full(2,np.inf);self.trigger_sources=['none','none']

    def update(self, ct, enabled, dt):
        t=ct['time_s'];roots=np.array([r['position_m'][:2] for r in ct['robots']])
        box=np.array(ct['object']['position_m'][:2]);self.force[:]=0.;self.names=[[],[]]
        for p in ct['contacts']['pairs']:
            i=p['robot_index'];name=(p['other_geom'] or '').lower()
            if i not in (0,1) or p['hand_index'] is not None:continue
            if self.measured_only:
                if not measured_body_contact(p):continue
            elif not any(s in name for s in ('hip','knee','ankle','pelvis','thigh','shin','foot','torso','waist')):continue
            f=float(np.linalg.norm(p['force_on_box_N']))
            if f>.5:
                self.force[i]+=f;self.names[i].append(p['other_geom'])
        old=self.active.copy()
        clearance=None if self.measured_only else ct['contacts'].get('body_box_clearance')
        paired=not self.measured_only and ct['contacts'].get('paired_clearance_retreat',False)
        common_trigger=paired and (bool((self.force>.5).any()) or bool(clearance and min(x['distance_m'] for x in clearance)<.025))
        for i in range(2):
            # Geometric precontact trigger is explicit in diagnostics; it must
            # never be described as an already measured collision force.
            near=bool(clearance and clearance[i]['distance_m']<.025)
            self.clearance[i]=clearance[i]['distance_m'] if clearance else np.inf
            self.trigger_sources[i]='measured_contact' if self.force[i]>.5 else 'precontact_clearance' if near else 'partner_clearance' if common_trigger else 'hysteresis' if t<self.until[i] else 'none'
            if self.measured_only and enabled and self.force[i]>.5 and t>=self.until[i]:
                self.initialized[i]=False
                self.offset[i]=0.
            if enabled and (self.force[i]>.5 or near or common_trigger):self.until[i]=t+.4
            self.active[i]=enabled and t<self.until[i]
            if self.active[i] and not self.initialized[i]:
                d=roots[i]-box
                self.direction[i]=d/max(float(np.linalg.norm(d)),1e-6)
                self.origin[i]=roots[i];self.initialized[i]=True
                self.origin_relative[i]=roots[i]-box
            # Whole-scene translation is not escape from a shared moving box.
            self.limited[i]=self.initialized[i] and float((roots[i]-box-self.origin_relative[i])@self.direction[i])>=self.max_distance
            if self.active[i] and not self.limited[i]:
                self.offset[i]+=self.speed*dt*self.direction[i]
                length=float(np.linalg.norm(self.offset[i]))
                if length>self.max_distance:self.offset[i]*=self.max_distance/length
        return self.active & ~old

    def diagnostics(self):
        return {'active':self.active.tolist(),'force_N':self.force.tolist(),
                'geometries':self.names,'offset_world_m':self.offset.tolist(),
                'clearance_m':[float(x) if np.isfinite(x) else None for x in self.clearance],
                'trigger_sources':self.trigger_sources,
                'origin_relative_to_box_m':self.origin_relative.tolist(),
                'distance_limit_reached':self.limited.tolist()}
