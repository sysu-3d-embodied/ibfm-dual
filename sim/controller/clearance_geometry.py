"""Measured collision geometry, and offline state-bank geometry annotation.

Distances refer to the real box shape and actual leg/hip/torso collision
geometries. No collision masks or physical state are changed by runtime reads.
"""
import settled_frame
import numpy as np
import mujoco

TOKENS=('hip','knee','ankle','pelvis','thigh','shin','foot','torso','waist')

def body_geometries(env,index):
    prefix=env.robots[index].prefix
    return [g for g in range(env.model.ngeom)
            if env.model.geom(g).name.startswith(prefix)
            and env.model.geom_contype[g]
            and any(t in env.model.geom(g).name.lower() for t in TOKENS)]

def measure(env,index,distmax=.25):
    if not hasattr(env,'_clearance_geometries'):
        env._clearance_geometries=[body_geometries(env,k) for k in range(2)]
    result={'distance_m':distmax,'geometry':None,'box_point_m':None,'body_point_m':None}
    line=np.zeros(6)
    for g in env._clearance_geometries[index]:
        d=float(mujoco.mj_geomDistance(env.model,env.data,env.box_geom,g,distmax,line))
        fallback=False
        # Some native mesh-box GJK queries return zero with separated witness
        # points. Do not turn that solver failure into a fabricated collision.
        witness=float(np.linalg.norm(line[3:]-line[:3]))
        if abs(d)<1e-12 and witness>1e-6:
            d=obb_separation(env,g);fallback=True
        if d<result['distance_m']:
            result={'distance_m':d,'geometry':env.model.geom(g).name,
                    'box_point_m':None if fallback else line[:3].tolist(),'body_point_m':None if fallback else line[3:].tolist(),
                    'conservative_obb_fallback':fallback}
    return result

def obb_separation(env,g):
    """Conservative separating-axis distance for a mesh's local bounding box."""
    if not hasattr(env,'_mesh_bounds'):env._mesh_bounds={}
    if g not in env._mesh_bounds:
        mesh=int(env.model.geom_dataid[g]);start=env.model.mesh_vertadr[mesh];n=env.model.mesh_vertnum[mesh]
        vertices=env.model.mesh_vert[start:start+n]
        lo,hi=vertices.min(0),vertices.max(0)
        env._mesh_bounds[g]=((hi+lo)/2,(hi-lo)/2)
    mid,half=env._mesh_bounds[g]
    A=settled_frame.rotation(env);B=env.data.geom_xmat[g].reshape(3,3)
    delta=env.data.geom_xpos[g]+B@mid-env.data.geom_xpos[env.box_geom]
    axes=np.concatenate((A.T,B.T,np.cross(A.T[:,None,:],B.T[None,:,:]).reshape(-1,3)))
    norms=np.linalg.norm(axes,axis=1);axes=axes[norms>1e-7]/norms[norms>1e-7,None]
    boxhalf=env.model.geom_size[env.box_geom]
    gaps=np.abs(axes@delta)-np.abs(axes@A)@boxhalf-np.abs(axes@B)@half
    return float(gaps.max())

def rotation_from_tangent(x,z):
    x=np.asarray(x,dtype=float);z=np.asarray(z,dtype=float)
    x=x/max(np.linalg.norm(x),1e-12)
    z=z-x*np.dot(z,x);z=z/max(np.linalg.norm(z),1e-12)
    return np.stack((x,np.cross(z,x),z),axis=1)

def annotate(env,state,privileged,anchor=0.):
    """Offline only: reconstruct a library pose in a scratch MjData.

    The first privileged rotation is the root rotation with heading removed.
    State joint offsets and relative object pose retain their official meaning.
    """
    r=env.robots[0];output=[]
    # The second robot is not part of each single-agent library observation.
    env.data.qpos[env.robots[1].root_qpos]=20.
    for s,p in zip(np.asarray(state),np.asarray(privileged)):
        R=rotation_from_tangent(p[91:94],p[94:97])
        q=np.zeros(4);mujoco.mju_mat2Quat(q,R.ravel())
        env.data.qpos[r.root_qpos:r.root_qpos+7]=np.r_[0.,0.,p[0],q]
        env.data.qpos[r.qpos]=env.defaults+s[:29]
        relR=rotation_from_tangent(s[67:70],s[70:73]);objR=R@relR
        oq=np.zeros(4);mujoco.mju_mat2Quat(oq,objR.ravel())
        # Policy 1 reference is at (-anchor,0,0) in physical box geometry.
        gq=np.asarray(env.config['box_geom_quaternion_wxyz']);gm=np.zeros(9)
        mujoco.mju_quat2Mat(gm,gq/np.linalg.norm(gq))
        boxR=objR@gm.reshape(3,3)
        boxpos=np.array([0.,0.,p[0]])+R@s[64:67]+boxR@np.array([anchor,0.,0.])
        env.data.qpos[env.box_qpos:env.box_qpos+7]=np.r_[boxpos,oq]
        mujoco.mj_kinematics(env.model,env.data)
        output.append(measure(env,0)['distance_m'])
    return np.asarray(output,dtype=np.float32)
