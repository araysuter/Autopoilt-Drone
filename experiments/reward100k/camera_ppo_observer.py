"""Per-flight observations for a wide RGB policy with registered RGB-depth controls."""
from collections import Counter
from pathlib import Path

from drone_nav.catalog_collection import PolicyInertialState
from drone_nav.dense_stella import DENSE_CONFIG, make_profile_slam
from drone_nav.real_slam_model import policy_raster
from range_control import blend_residual


def load_depth_backend(cfg):
    import cv2
    from camera_depth_fusion import HFMetricDepth
    cv2.setNumThreads(1)
    return HFMetricDepth(cfg.depth_weights, device=cfg.device)


class CameraPPOObserver:
    def __init__(self, env, cfg, depth_backend):
        from camera_depth_fusion import CameraProfile, WideCenterDepth
        from camera_map_prior import CameraMapPrior
        self.env = env
        self.profile = CameraProfile.simulator_90deg()
        self.interval = cfg.depth_interval
        self.depth = WideCenterDepth(self.profile, depth_backend, interval_steps=self.interval)
        self.imu = PolicyInertialState(env)
        self.prior = CameraMapPrior(self.profile, self.imu.mission_target)
        self.slam = make_profile_slam(env, bridge=Path(cfg.bridge), vocabulary=Path(cfg.vocabulary),
                                      mapper_config=DENSE_CONFIG)
        self.stats = Counter()
        self.step = 0

    def __enter__(self):
        self.slam.__enter__()
        return self

    def __exit__(self, *args):
        return self.slam.__exit__(*args)

    def observe(self, obs):
        stamp = float(obs['timestamp'])
        rgb = self.env.slam_frame
        mapped = self.slam.update(rgb, stamp)
        if self.step % self.interval == 0:
            frame = self.depth.update(rgb, self.step)
            self.prior.update(rgb, mapped, frame, stamp)
            self.stats['depth_frames'] += 1
            self.stats['pose_valid_depth_frames'] += int(self.prior.valid)
            self.stats[str(self.prior.status)] += 1
        self.step += 1
        state = self.prior.policy_state(self.imu.update(obs), stamp)
        return obs['frame'], state, policy_raster(mapped.raster, 96), mapped.status, self.residual_allowed, self.prior.status

    @property
    def residual_allowed(self):
        return getattr(self.prior, 'residual_allowed', self.prior.valid)

    def apply(self, action, scale):
        if not self.residual_allowed:
            return self.prior.command.copy()
        return blend_residual(self.prior.command, action, scale)
