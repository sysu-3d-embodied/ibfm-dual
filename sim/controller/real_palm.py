"""Revo2 mesh contacts and cached FK reward features. No arm controller."""
from pathlib import Path
import hashlib
import json
import settled_frame
import numpy as np
import mujoco

NORMALS = np.array([[0., -1., 0.], [0., 1., 0.]])
# Points on the supplied Revo2 palmar cover, expressed in wrist-yaw coordinates.
CENTERS = np.array([[.08224, -.02137, .01337], [.08183, .02154, .01408]])

def configure(spec):
    for side in ('left', 'right'):
        for g in spec.geoms:
            if g.name.startswith(side + '_') and 'collision' in g.name and any(
                n in g.name for n in ('hand_base', 'thumb_', 'index_', 'middle_', 'ring_', 'pinky_')):
                g.contype = 1; g.conaffinity = 1; g.friction = [1., .005, .0001]; g.condim = 3
        body = spec.body(side + '_hand_base_link')
        body.add_geom(name=side + '_palm_cover_collision', type=mujoco.mjtGeom.mjGEOM_MESH,
            meshname=side + '_hand_base_link_visual_1_' + side + '_base_visual_link',
            contype=1, conaffinity=1, group=3, mass=0, friction=[1., .005, .0001], condim=3,
            rgba=[.1, .8, .3, .35])
        # The convex palmar cover encloses the thumb hinge recess. Exclude only
        # this mechanically adjacent pair, preserving thumb/object collisions.
        spec.add_exclude(bodyname1=side+'_hand_base_link', bodyname2=side+'_thumb_proximal_link')

def lock_open_fingers(spec):
    """User-requested rigid open fingers; only finger joints, never the box."""
    for joint in list(spec.joints):
        if any(token in joint.name for token in ('thumb_', 'index_', 'middle_', 'ring_', 'pinky_')):
            spec.add_equality(name=joint.name+'_open_lock',type=mujoco.mjtEq.mjEQ_JOINT,
                objtype=mujoco.mjtObj.mjOBJ_JOINT,name1=joint.name,
                data=[0.]*11,solref=[.01,1.],solimp=[.9999,.9999,.001,.5,2.])

def measure(env, contacts):
    R = settled_frame.rotation(env)
    center = env.data.xpos[env.box_body]
    angles = np.zeros((2, 2)); loads = np.zeros((2, 2)); forces = np.zeros((2, 2, 3))
    flags = np.zeros((2, 2), bool); wrist = np.zeros((2, 2)); fingers = np.zeros((2, 2))
    end_face=env.config.get('real_palm_face','side')=='end';axis=0 if end_face else 1
    for i, robot in enumerate(env.robots):
        for h, b in enumerate(robot.hands):
            side = (-1 if i==0 else 1) if end_face else (1 if h == 0 else -1) * (1 if i == 0 else -1)
            normal = env.data.xmat[b].reshape(3, 3) @ NORMALS[h]
            angles[i, h] = np.degrees(np.arccos(np.clip(normal @ (-side * R[:, axis]), -1, 1)))
    for p in contacts['pairs']:
        i, h = p['robot_index'], p['hand_index']
        if i is None: continue
        name = p['other_geom']
        if h is None and '_wrist_' in name:
            h = 0 if '/left_' in name else 1
        if h is None: continue
        palm = 'hand_base_link_collision' in name or 'palm_cover_collision' in name
        if palm:
            loads[i, h] += p['normal_load_N']; forces[i, h] += p['force_on_box_N']
            side = (-1 if i==0 else 1) if end_face else (1 if h == 0 else -1) * (1 if i == 0 else -1)
            local = R.T @ (np.array(p['position_m']) - center)
            on_face = abs(local[axis] - side * env.config['box_size_m'][axis] / 2) < .012
            alignment = np.dot(p['normal_force_on_box_N'], -side * R[:, axis])
            flags[i, h] |= on_face and angles[i, h] < 20 and alignment > .5
            p['contact_role'] = 'palm_mesh'
        elif '_wrist_' in name:
            wrist[i, h] += p['normal_load_N']; p['contact_role'] = 'wrist'
        else:
            fingers[i, h] += p['normal_load_N']; p['contact_role'] = 'finger'
    contacts['all_hand_contact'] = contacts['hand_contact']
    # Preserve the original actor/force-controller semantics: all actual hand
    # contacts, including fingers. Palm-only quality is a separate audit, not
    # a replacement for the physical contact observation or force feedback.
    contacts['real_palm'] = dict(normal_error_deg=angles.tolist(), qualified_contact=flags.tolist(),
        normal_load_N=loads.tolist(), force_on_box_N=forces.tolist(), wrist_load_N=wrist.tolist(),
        finger_load_N=fingers.tolist(), geometry='Revo2 palm/base/finger meshes; MuJoCo convex mesh collision')
    contacts['box_face']['four_palm_contacts'] = bool(flags.all())
    return contacts

def load_bank_normals(env, state, bank_path):
    import torch
    path = Path(__file__).with_name('palm_bank_normals.npz')
    data = np.load(path)
    assert data['normals_root'].shape == (len(state), 2, 3)
    assert str(data['bank_sha256']) == hashlib.sha256(Path(bank_path).read_bytes()).hexdigest()
    return torch.as_tensor(data['normals_root'], device=state.device, dtype=state.dtype)

