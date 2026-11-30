"""Recovery extension for the exact 202/300 shared-context controller."""
import json
from pathlib import Path

import numpy as np
from settled_box import SettledBox
from staged_coordinator import Coordinator as Baseline
from transport_recovery import Coordinator as RecoveryTools


class Coordinator(RecoveryTools):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        config = json.loads(Path(__file__).with_name("recovery.json").read_text())
        self.landing = SettledBox(self.env, config["dwell_s"])
        self.placement_landing = (SettledBox(self.env,.4,("transport","lower"))
            if config.get("close_grounded_placement",False) else None)
        self.staging_radius = config["staging_radius_m"]
        self.precise_staging = config.get("precise_staging", False)
        self.trim_stance = config.get("trim_stance",False)
        self.capture_stance = config.get("capture_stance",False)
        self.restart_transport_frame = config.get("restart_transport_frame",False)
        self.recovered_formation_weight = config.get("recovered_formation_weight",0.)
        self.settle_after_alignment = config.get("settle_after_alignment",False)
        self.aligned_since = None
        self.wait_on_failed_support = config.get("wait_on_failed_support",False)
        self.under_supported_s = 0.
        self.pause_until_supported = False
        self.hold_for_floor = False

    def cooperative_feedback(self, env, index, torque):
        if index == 0:
            self.landing.observe(env, self.stage)
            if self.placement_landing is not None and self.recovery_count:
                self.placement_landing.observe(env,self.stage)
        if self.hold_for_floor:
            return torque
        return super().cooperative_feedback(env, index, torque)

    def _change(self, stage, t):
        if stage=="transport" and self.stage=="lift" and self.recovery_count and self.restart_transport_frame:
            # Reinitialize the baseline steering memory at the instant the new grip can carry.
            bases=[self.env.data.xmat[r.base].reshape(3,3)[:2,0] for r in self.env.robots]
            forward=bases[0]-bases[1]
            if np.linalg.norm(forward)>.5:
                if self.recovered_formation_weight:
                    p0,p1=[self.env.data.xpos[r.base,:2] for r in self.env.robots]
                    formation=p1-p0
                    if np.linalg.norm(formation)>.3 and forward@formation>0:
                        w=self.recovered_formation_weight
                        forward=(1-w)*forward/np.linalg.norm(forward)+w*formation/np.linalg.norm(formation)
                self.travel_yaw=float(np.arctan2(forward[1],forward[0]))
            self.desired_yaws[:]=[self.travel_yaw,self.travel_yaw+np.pi]
            self.terminal_yaw=None
            self.actor_lookahead_memory=None
            self.capture_outside_seconds=0.
        if stage=="failed" and self.stage in ("lift","transport") and self.failure_reason in (
                "robot_posture_limit","lost_grasp_box_grounded") and self.landing.was_airborne:
            self.hold_for_floor=True
            self.failure_reason=None
            return
        return super()._change(stage,t)

    def allow_grounded_reacquire(self):
        return self.landing.proof is not None and self.stage == "lift"

    def __call__(self, ct):
        t = float(ct["time_s"])
        box = np.asarray(ct["object"]["position_m"])
        self.landing.observe(self.env, self.stage)
        if self.stage in ("lift","transport") and self.landing.proof is not None:
            self._note("fully_grounded_box", ct, **self.landing.proof)
            from settled_frame import latch
            frame=latch(self.env,ct)
            self.env._contact_cache=None
            self.env._observation_cache=None
            ct=self.env.context()
            self._note("settled_grasp_frame",ct,**frame)
            self._start_recovery(ct, "fully_grounded_box")
            self.pause_until_supported=False
            self.under_supported_s=0.
            self.hold_for_floor = False
            self.landing.reset()

        if self.stage in ("lift","transport","recover","reapproach"):
            z = np.array([r["position_m"][2] for r in ct["robots"]])
            upright = np.array([self.env.data.xmat[r.base].reshape(3,3)[2,2] for r in self.env.robots])
        if self.stage in ("lift","transport"):
            if self.wait_on_failed_support and self.recovery_count and self.landing.was_airborne:
                hands=np.asarray(ct["contacts"]["hand_contact"],dtype=bool)
                floor=sum(p["force_on_box_N"][2] for p in ct["contacts"]["pairs"] if p["other_geom"]=="floor")
                lost_end=not hands.any(axis=1).all()
                floor_hit=floor>.15*self.landing.weight
                self.under_supported_s=self.under_supported_s+1/self.env.config["coordination_hz"] if lost_end and floor_hit else 0.
                if self.under_supported_s>=.2-1e-8 and not self.pause_until_supported:
                    self.pause_until_supported=True
                    self._note("wait_for_floor_support",ct,floor_N=float(floor),hand_contact=hands.tolist(),phase_held=self.stage)
                if hands.all() and floor<.05*self.landing.weight:
                    self.pause_until_supported=False
            self.hold_for_floor = self.pause_until_supported or bool((min(z)<.28 or min(upright)<.45)
                                       and (self.stage=="transport" or self.landing.was_airborne))
            if self.hold_for_floor:
                # The original baseline switches to standing on loss of balance. Keep
                # that protective action, but only rewind the task after a settled landing.
                self.last_reward = {"stage":self.stage,"rewards":[],"waiting_for_floor":True}
                return {"latents":self.standing_latent,"object_targets_m":np.repeat(box[None],2,axis=0)}
        if self.stage=="recover":
            speed=max(np.linalg.norm(r["linear_velocity_mps"]) for r in ct["robots"])
            floor=sum(p["force_on_box_N"][2] for p in ct["contacts"]["pairs"] if p["other_geom"]=="floor")
            safe=(min(z)>.60 and min(upright)>.85 and speed<.38 and floor>.65*self.landing.weight
                  and np.linalg.norm(ct["object"]["linear_velocity_mps"])<.14)
            self.standing_time=self.standing_time+1/self.env.config["coordination_hz"] if safe else 0.
            if self.standing_time<.4-1e-8:
                self.last_reward={"stage":"recover","rewards":[]}
                return {"latents":self.standing_latent,"object_targets_m":np.repeat(box[None],2,axis=0)}
            self.aligned_since=None
            if hasattr(self,"staging_bias"):self.staging_bias.fill(0.)
            self._restart_pickup(ct,box)
        if self.stage=="reapproach":
            if self.precise_staging:
                from post_landing_stance import align
                return align(self,ct,box,z,upright)
            return self._reapproach(ct,box,z,upright)
        if self.stage=="lower" and self.recovery_count and self.placement_landing is not None:
            self.placement_landing.observe(self.env,self.stage)
            proof=self.placement_landing.proof
            error=float(np.linalg.norm(box[:2]-self.destination[:2]))
            if self.placement.xy_paused and proof is not None and error<=self.placement.pause_radius:
                # The payload has physically finished descending within the original release radius.
                # Let the official release checks run, including their own continuous ground dwell.
                self.placement.xy_paused=False
                self.placement.resume_since=None
                self._note("recovered_box_resting_in_release_radius",ct,horizontal_error_m=error,**proof)
        update=Baseline.__call__(self,ct)
        if self.hold_for_floor:
            self.last_reward={"stage":self.stage,"rewards":[],"waiting_for_floor":True}
            return {"latents":self.standing_latent,"object_targets_m":np.repeat(box[None],2,axis=0)}
        return update