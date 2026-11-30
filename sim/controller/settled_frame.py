"""Grasp reference for the equivalent top and bottom faces of the unmarked cuboid."""
import numpy as np

def rotation(env):
    physical=env.data.geom_xmat[env.box_geom].reshape(3,3)
    axes=getattr(env,"settled_grasp_axes",None)
    return physical if axes is None else physical@axes

def latch(env,ct):
    raw=env.data.geom_xmat[env.box_geom].reshape(3,3)
    # Only opposite faces of identical dimensions are interchangeable for this box.
    # On an unequal side face retain the original frame convention.
    if np.argmax(np.abs(raw[2,:]))!=2:
        env.settled_grasp_axes=None
        return {"equivalent_face":False}
    up=1 if raw[2,2]>=0 else -1
    span=np.subtract(ct["robots"][1]["position_m"],ct["robots"][0]["position_m"])[:2]
    x=1 if raw[:2,0]@span>=0 else -1
    env.settled_grasp_axes=np.diag([x,x*up,up])
    basis=rotation(env)
    assert np.linalg.det(basis)>.9999 and basis[2,2]>0
    return dict(equivalent_face=True,physical_top="+Z" if up==1 else "-Z",axis_signs=[x,x*up,up],up_z=float(basis[2,2]))

def body_observation_quat(env,original):
    if getattr(env,"settled_grasp_axes",None) is None:return original
    import mujoco
    fixed=np.asarray(env.model.geom_quat[env.box_geom])
    geom=np.zeros(4);body=np.zeros(4)
    mujoco.mju_mat2Quat(geom,np.ascontiguousarray(rotation(env)).ravel())
    mujoco.mju_mulQuat(body,geom,fixed*np.array([1,-1,-1,-1]))
    return body