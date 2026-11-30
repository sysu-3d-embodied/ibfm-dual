"""Measured mesh-hand calibration, without altering the frozen policy schema.

All runtime corrections use existing arm/finger motors. No pose resets, welds,
or object/root external forces. The fixed-wrist bench is a separate test.
"""
import json
from pathlib import Path
import mujoco
import settled_frame
import numpy as np

TOKENS = ('palm', 'thumb', 'index', 'middle', 'ring', 'pinky')


class CalibratedGrasp:
    def __init__(self, env, path):
        self.env = env
        self.document = json.loads(Path(path).read_text())
        self.hands = [self.document['hands'][s] for s in ('left', 'right')]
        self.centers = np.array([h['grip_center_wrist_m'] for h in self.hands])
        self.acquisition_centers=np.array([h.get('geometry_fit_center_wrist_m',h['grip_center_wrist_m']) for h in self.hands])
        self.secured=np.zeros((2,2),dtype=bool)
        self.errors = np.zeros((2, 2, 2))
        self.torque_blend = float(env.config.get('calibrated_arm_blend', .8))
        self.engaged = np.zeros((2, 2), dtype=bool)

    def frame(self, robot, hand):
        env = self.env
        R = settled_frame.rotation(env)
        sy = (1 if hand == 0 else -1)*(1 if robot == 0 else -1)
        offset = np.array([(-1 if robot == 0 else 1)*env.config['grip_x_m'],
            sy*(env.config['box_size_m'][1]/2+env.config['grip_standoff_m']),
            env.config.get('handle_height_m', 0.)])
        rotation = R @ (np.eye(3) if robot == 0 else np.diag([-1., -1., 1.]))
        if self.secured[robot,hand]:rotation=rotation @ np.array(self.hands[hand]['wrist_rotation_in_box_for_robot1'])
        return env.data.xpos[env.box_body]+R@offset, rotation

    def center(self,robot,hand):
        return self.centers[hand] if self.secured[robot,hand] else self.acquisition_centers[hand]

    def point(self, robot, hand):
        env = self.env; body = env.robots[robot].hands[hand]
        return env.data.xpos[body]+env.data.xmat[body].reshape(3, 3)@self.center(robot,hand)

    def virtual_target(self, robot, hand, official_offset):
        target, rotation = self.frame(robot, hand)
        return target+rotation@(official_offset-self.center(robot,hand))

    def closure_commands(self, stage):
        env = self.env
        active = stage in ('acquire', 'lift', 'transport', 'lower')
        actual=np.array(env.contacts()['calibrated_grasp']['power_grasp'])
        self.secured|=actual & (env.grip_closure>.95)
        if not active:self.secured[:]=False
        for i, robot in enumerate(env.robots):
            for h, body in enumerate(robot.hands):
                target, wanted = self.frame(i, h)
                R = env.data.xmat[body].reshape(3, 3)
                distance = float(np.linalg.norm(target-self.point(i, h)))
                angle = float(np.arccos(np.clip((np.trace(R.T@wanted)-1)/2, -1, 1)))
                self.errors[i, h] = [distance, angle]
                if distance < .030 and angle < .40: self.engaged[i, h] = True
                if distance > .09 or not active: self.engaged[i, h] = False
                env.grip_commands[i, h] = float(active and self.engaged[i, h])

    def diagnostics(self, contacts):
        loads = np.zeros((2, 2, 6)); normals = np.zeros((2, 2, 6, 3))
        for pair in contacts['pairs']:
            i, h = pair['robot_index'], pair['hand_index']
            if i is None or h is None or not pair['box_geom'].startswith('grip_'): continue
            token = next((t for t in TOKENS[1:] if t in pair['other_geom']), 'palm')
            k = TOKENS.index(token)
            loads[i, h, k] += pair['normal_load_N']
            normals[i, h, k] += pair['normal_force_on_box_N']
        thumb = normals[:, :, 1]; others = normals[:, :, 2:].sum(axis=2)
        cosine = np.sum(thumb*others, axis=-1)/(np.linalg.norm(thumb, axis=-1)*np.linalg.norm(others, axis=-1)+1e-9)
        support=normals[:,:,0]+thumb
        wrap_cosine=np.sum(support*others,axis=-1)/(np.linalg.norm(support,axis=-1)*np.linalg.norm(others,axis=-1)+1e-9)
        power = (loads[:, :, 1]>.2)&((loads[:, :, 2:]>.2).sum(axis=-1)>=2)&(wrap_cosine<-.2)
        pinch = (loads[:, :, 1]>.2)&((loads[:, :, 2:]>.2).sum(axis=-1)>=2)&(cosine<-.2)
        return dict(handle_loads_N=loads.tolist(), groups=list(TOKENS),
            thumb_finger_normal_cosine=cosine.tolist(), support_finger_normal_cosine=wrap_cosine.tolist(), power_grasp=power.tolist(),
            opposed_pinch=pinch.tolist(), grip_pose_error_m_rad=self.errors.tolist())

    def motor_feedback(self, coordinator, index, torque):
        env = self.env
        if coordinator.stage == 'release':
            return coordinator.release_compliance(env, index, torque)
        if coordinator.stage not in ('acquire', 'lift', 'transport', 'lower'): return torque
        robot = env.robots[index]; out = torque.copy()
        for h, body in enumerate(robot.hands):
            target, wanted = self.frame(index, h)
            # Small lift/descent lead; the learned whole-body controller performs
            # the squat and standing motion. Handle alignment is not box forcing.
            if coordinator.stage in ('lift','transport','lower'):
                target[2] += np.clip(coordinator.height-env.data.xpos[env.box_body, 2], -.025, .025)
            point = self.point(index, h)
            J = np.zeros((3, env.model.nv)); Jr = np.zeros_like(J)
            mujoco.mj_jac(env.model, env.data, J, Jr, point, body)
            force = 400*(target-point)-16*(J@env.data.qvel-coordinator.context_box_velocity)
            if self.engaged[index, h]: force[2] += coordinator.vertical_force_targets[index, h]
            force = np.clip(force, -35., 35.)
            R = env.data.xmat[body].reshape(3, 3)
            error = .5*sum(np.cross(R[:, k], wanted[:, k]) for k in range(3))
            moment = np.clip(6*error-.25*(Jr@env.data.qvel), -3., 3.)
            arm = np.arange(15+7*h, 22+7*h); dof = robot.dof[arm]
            servo = env.data.qfrc_bias[dof]+J[:, dof].T@force+Jr[:, dof].T@moment-.1*env.data.qvel[dof]
            out[arm] += self.torque_blend*(servo-out[arm])  # final hardware effort limits applied by env.step
        return out
