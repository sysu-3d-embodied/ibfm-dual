"""Render saved MuJoCo states, without rerunning or editing the dynamics."""
from pathlib import Path
import argparse,json,math
import numpy as np
import mujoco as mj
import imageio.v2 as imageio

def render(output,fps=25,width=1280,height=720):
    output=Path(output);result=json.loads((output/'result.json').read_text());goal=np.asarray(result['target_m'])
    model=mj.MjModel.from_binary_path(str(output/'model.mjb'))
    with np.load(output/'model_overrides.npz') as overrides:
        for key in overrides:getattr(model,key)[:]=overrides[key]
    data=mj.MjData(model);trace=np.load(output/'trajectory.npz');q=trace['qpos'];times=trace['time']
    for i in range(model.ngeom):
        name=model.body(model.geom_bodyid[i]).name or ''
        if name.startswith(('r1/','r2/')) and model.geom_group[i]==2:
            model.geom_matid[i]=-1;model.geom_rgba[i]=[.20,.55,.85,1] if name.startswith('r1/') else [.95,.49,.23,1]
            if any(s in name for s in ('hand','palm','finger','thumb')):model.geom_rgba[i]=[.85,.86,.82,1]
    model.vis.global_.offwidth=width;model.vis.global_.offheight=height
    camera=mj.MjvCamera();camera.azimuth=103;camera.elevation=-24
    options=mj.MjvOption();options.geomgroup[3]=0;options.geomgroup[5]=0
    bodies=[model.body(n).id for n in ('r1/pelvis','r2/pelvis','shared_box')]
    indices=np.searchsorted(times,np.arange(0,times[-1]+1e-8,1/fps)).clip(0,len(times)-1)
    video=output/'carry.mp4'
    with mj.Renderer(model,height=height,width=width) as renderer, imageio.get_writer(video,fps=fps,codec='libx264',quality=8,macro_block_size=2) as writer:
        for count,i in enumerate(indices):
            data.qpos[:]=q[i];mj.mj_forward(model,data)
            points=data.xpos[bodies];mid=(points[:,:2].min(0)+points[:,:2].max(0))/2
            camera.lookat[:]=[*mid,.55];camera.distance=max(3.35,2.05+2.12*np.linalg.norm(points[:,:2]-mid,axis=1).max())
            renderer.update_scene(data,camera=camera,scene_option=options)
            renderer.scene.flags[mj.mjtRndFlag.mjRND_SHADOW]=0
            scene=renderer.scene
            for j in range(48):
                geom=scene.geoms[scene.ngeom];scene.ngeom+=1
                mj.mjv_initGeom(geom,mj.mjtGeom.mjGEOM_CAPSULE,np.zeros(3),np.zeros(3),np.eye(3).ravel(),np.array([.14,.90,.42,1],dtype=np.float32))
                point=lambda k:np.array([goal[0]+.2*math.cos(k*math.pi/24),goal[1]+.2*math.sin(k*math.pi/24),.008])
                mj.mjv_connector(geom,mj.mjtGeom.mjGEOM_CAPSULE,.009,point(j),point(j+1))
            writer.append_data(renderer.render())
            if count%250==0:print('RENDER',count,'/',len(indices),flush=True)
    print('VIDEO',video,flush=True)
    return video
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('output');p.add_argument('--fps',type=int,default=25);a=p.parse_args();render(a.output,a.fps)
