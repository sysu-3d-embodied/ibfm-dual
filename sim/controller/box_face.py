"""Measured box-face contact, distinct from a planned hand target or a handle."""
import settled_frame
import numpy as np


def diagnostics(env, contacts):
    R=settled_frame.rotation(env)
    origin=env.data.geom_xpos[env.box_geom]
    half=env.model.geom_size[env.box_geom]
    pressure=np.zeros((2,2));palm=np.zeros((2,2));support=np.zeros((2,2))
    for p in contacts['pairs']:
        i,h=p['robot_index'],p['hand_index']
        if i is None or h is None or p['box_geom']!='shared_box_geom':continue
        axis=0 if env.config.get('palm_face')=='end' else 1
        sy=(-1 if i==0 else 1) if axis==0 else (1 if h==0 else -1)*(1 if i==0 else -1)
        local=R.T@(np.asarray(p['position_m'])-origin)
        inward=-sy*R[:,axis]
        # Require a solved, compressive contact on the intended side face.
        n=float(np.dot(p['normal_force_on_box_N'],inward))
        if n<=0 or abs(local[axis]-sy*half[axis])>.02:continue
        pressure[i,h]+=n;support[i,h]+=p['force_on_box_N'][2]
        if 'hand_base_link_collision' in p['other_geom']:palm[i,h]+=n
    angles=np.zeros((2,2))
    for i,r in enumerate(env.robots):
        for h,b in enumerate(r.hands):
            axis=0 if env.config.get('palm_face')=='end' else 1
            sy=(-1 if i==0 else 1) if axis==0 else (1 if h==0 else -1)*(1 if i==0 else -1)
            inward=-sy*R[:,axis]
            palm_normal=env.data.xmat[b].reshape(3,3)[:,1]*(-1 if h==0 else 1)
            angles[i,h]=np.degrees(np.arccos(np.clip(palm_normal@inward,-1,1)))
    return dict(side_pressure_N=pressure.tolist(),palm_pressure_N=palm.tolist(),
                palm_normal_error_deg=angles.tolist(),
                upward_support_N=support.tolist(),
                four_side_contacts=bool((pressure>1.).all()),
                four_palm_contacts=bool(((palm>1.)&(angles<15.)).all()))
