"""V3 simulator teacher with a clearance-checked way out of a stalled turn.

At a very sharp bend, the historical feedforward speed can fall below half the
waypoint spacing times the position gain. The position controller then settles
on the near side of the midpoint and its nearest-waypoint index never advances.
"""
import numpy as np

from drone_nav.attitude_sim import wrapped
from drone_nav.catalog_collection import CatalogTeacher
from drone_nav.scenes import segment_clear
from drone_nav.velocity_control import normalized_velocity_action, world_to_heading


class ProgressAwareTeacher(CatalogTeacher):
    contract = 'sim-v3-reviewed-route-stalled-corner-v1'

    def __init__(self, env, path, speed=.48):
        super().__init__(env, path, speed=speed)
        self.last_progress_m = 0.
        self.last_progress_step = env.steps
        self.assist_until_m = 0.
        self.assisted_steps = 0

    def action(self):
        usual = super().action()
        s = self.arc[self.progress]
        if s - self.last_progress_m >= .025:
            self.last_progress_m = s
            self.last_progress_step = self.env.steps
        if self.arc[-1] - s < .45:
            return usual
        # Temporarily track a point ahead along the approved and smoothed route
        # if the nearest-waypoint controller stalls for 1.5 simulated seconds.
        if self.env.steps - self.last_progress_step >= 30:
            self.assist_until_m = max(self.assist_until_m, s + .55)
        if s >= self.assist_until_m:
            return usual

        xy = self.env.raw[:2]
        yaw = self.env.raw[9]
        for preview in (.16, .10, .06):
            ahead = min(len(self.path)-1, int(np.searchsorted(self.arc, s+preview)))
            point = self.path[ahead]
            if not segment_clear(xy, point, self.env.scene, clearance=.31):
                continue
            error = point - xy
            desired = error * min(1.2, .18 / max(np.linalg.norm(error), 1e-8))
            yaw_rate = np.clip(2.2*wrapped(self.headings[ahead] - yaw), -.8, .8)
            self.assisted_steps += 1
            return normalized_velocity_action(np.r_[world_to_heading(desired, yaw), yaw_rate])
        return usual
