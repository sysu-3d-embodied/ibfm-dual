"""A 200 Hz, observation-only detector for a previously airborne cuboid landing."""
from collections import deque
from itertools import combinations

import numpy as np


def support_triangle_fraction(env, contacts, up):
    # Three loaded contacts spread over a face rule out support on a single edge.
    floor_points = [p["position_m"] for p in contacts["pairs"]
                    if p["other_geom"] == "floor" and p["force_on_box_N"][2] > .01]
    if len(floor_points) < 3:
        return 0.
    axes = np.arange(3) != np.argmax(up)
    rotation = env.data.geom_xmat[env.box_geom].reshape(3, 3)
    local = (np.asarray(floor_points) - env.data.geom_xpos[env.box_geom]) @ rotation
    xy = local[:, axes] / (2 * env.model.geom_size[env.box_geom, axes])
    area = 0.
    for p, q, r in combinations(xy, 3):
        x, y = q - p
        u, v = r - p
        area = max(area, .5 * abs(x * v - y * u))
    return float(area)


class SettledBox:
    def __init__(self, env, dwell_s, active_stages=("lift","transport")):
        self.active_stages = frozenset(active_stages)
        self.floor_id = env.model.geom("floor").id
        self.dwell_s = dwell_s
        self.weight = env.config["box_mass_kg"] * 9.81
        self.last_step = -1
        self.reset()

    def reset(self):
        self.air_start = None
        self.was_airborne = False
        self.samples = deque()
        self.proof = None

    def observe(self, env, stage):
        if env.physics_steps == self.last_step:
            return
        self.last_step = env.physics_steps
        self.proof = None
        if stage not in self.active_stages:
            self.reset()
            return
        t = float(env.data.time)
        contacts = env.contacts()
        floor = sum(c["force_on_box_N"][2] for c in contacts["pairs"] if c["other_geom"] == "floor")
        up = np.abs(env.data.geom_xmat[env.box_geom].reshape(3, 3)[2])
        corner = env.model.geom_size[env.box_geom] * up
        center = env.data.geom_xpos[env.box_geom, 2] - env.data.geom_xpos[self.floor_id, 2]
        bottom = float(center - corner.sum())
        highest_on_face = float(center + corner.sum() - 2 * corner[np.argmax(up)])
        if bottom > .025 and floor < .1 * self.weight:
            if self.air_start is None:
                self.air_start = t
            if t - self.air_start >= .08 - 1e-8:
                self.was_airborne = True
        else:
            self.air_start = None

        if not self.was_airborne or floor < .1 * self.weight or highest_on_face > .012 or bottom < -.012:
            self.samples.clear()
            return
        obj = env._body_state(env.box_body)
        speed = float(np.linalg.norm(obj["linear_velocity_mps"]))
        spin = float(np.linalg.norm(obj["angular_velocity_radps"]))
        if speed > .12 or spin > .45:
            self.samples.clear()
            return
        robot_up = np.maximum(np.asarray(contacts["robot_force_on_box_N"])[:, 2], 0.).sum()
        if floor < .90 * self.weight or robot_up > .12 * self.weight:
            self.samples.clear()
            return
        area_fraction = support_triangle_fraction(env, contacts, up)
        if area_fraction < .30:
            self.samples.clear()
            return
        self.samples.append((t, floor, robot_up, highest_on_face, speed, spin, area_fraction))
        while len(self.samples) > 1 and self.samples[1][0] <= t - self.dwell_s + 1e-8:
            self.samples.popleft()
        duration = t - self.samples[0][0]
        if duration < self.dwell_s - 1e-8:
            return
        window = np.asarray(self.samples)
        floor_mean, robot_mean = window[:, 1:3].mean(axis=0)
        if floor_mean >= .90 * self.weight and robot_mean <= .12 * self.weight:
            self.proof = dict(stable_s=duration, observed_s=t, floor_mean_N=float(floor_mean),
                              robot_up_mean_N=float(robot_mean), floor_min_N=float(window[:, 1].min()),
                              robot_up_max_N=float(window[:, 2].max()), face_max_clearance_m=float(window[:, 3].max()),
                              min_floor_contact_triangle_fraction=float(window[:, 6].min()), max_speed_mps=float(window[:, 4].max()), max_angular_speed_radps=float(window[:, 5].max()))