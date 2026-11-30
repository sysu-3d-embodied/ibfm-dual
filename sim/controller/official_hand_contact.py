"""Official I-BFM rigid capsule hand contact, with Revo2 visuals/inertia retained.
No weld, adhesion or applied box force. Articulated finger collision is disabled
in this explicitly selected ablation; it is NOT a fine-finger grasp simulation.
"""
import mujoco

def configure(spec):
    for side,sign in [('left',-1),('right',1)]:
        for geom in spec.geoms:
            if any(token in geom.name for token in (side+'_hand_base',side+'_thumb_',side+'_index_',side+'_middle_',side+'_ring_',side+'_pinky_')):
                geom.contype=0;geom.conaffinity=0
        body=spec.body(side+'_wrist_yaw_link')
        body.add_geom(name=side+'_official_hand_collision',type=mujoco.mjtGeom.mjGEOM_CAPSULE,
            fromto=[.07,0,0,.15,sign*.02,0],size=[.035,0,0],mass=0,
            friction=[1.,.005,.0001],condim=3,contype=1,conaffinity=1,
            group=3,rgba=[.2,.6,.2,.3])
