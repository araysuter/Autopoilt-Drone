"""Simulator-only map96 adapter; same RGB/depth camera and8 m sensor range."""
from .slam_env import SlamEnv as _Map32Env, depth_rays
from .slam96_observation import SimulatedSlam
from .slam96_model import MODEL_CONTRACT
from .velocity_control import VelocityEnv, world_to_heading


class SlamEnv(_Map32Env):
    def reset(self, seed=None, family=None):
        self._slam_ready = False
        self._slam_cached = None
        VelocityEnv.reset(self, seed=seed, family=family)
        goal_local = world_to_heading(self.goal[:2]-self.raw[:2], self.raw[9])
        self.slam = SimulatedSlam()
        self.slam.reset(goal_local, seed=int(seed or 0)+9100000,
            goal_altitude=float(self.goal[2]), initial_altitude=float(self.raw[2]),
            initial_yaw=float(self.raw[9]))
        self._slam_time = 0.
        self._slam_render = -1
        self._slam_ready = True
        return self._observation()

    def settings(self):
        return {**super().settings(), 'contract': MODEL_CONTRACT,
            'map_shape': [3,96,96], 'map_resolution_m': .25, 'map_extent_m': 24.,
            'observation_contract': self.slam.metadata()['observation_contract'] if self.slam else None,
            'map_memory': '256x256 launch-local grid; unknown cells remain zero'}
