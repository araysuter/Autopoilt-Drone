"""Simulator-only causal goal coordinates from mission, synchronized IMU and Stella."""
from __future__ import annotations

import ctypes as ct
import hashlib
from functools import lru_cache
import os
from pathlib import Path
import subprocess
import sys
import threading
import weakref

import numpy as np

CONTRACT = 'stella-inertial-current-heading-goal-m-v1'
GROUND_CONTRACT = 'catalog-ground-aided-stella-current-heading-goal-m-v1'
GROUND_CALIBRATION = {
    'goal_altitude_m': 1.0,
    'rendered_floor_altitude_m': 0.003,
    'body_altitude_interval_m': [0.5, 1.5],
    'camera_body_offset_m': [0.06, 0., 0.025],
    'camera_pitch_deg': -20.,
    'texture': 'seeded-multiscale-interior-and-exterior-v2',
}
GOAL_FIELDS = ('remaining_forward_m', 'remaining_left_m', 'remaining_up_m', 'goal_estimate_valid')
_F64 = ct.POINTER(ct.c_double)


@lru_cache(maxsize=1)
def _library():
    override = os.environ.get('GOAL_ESTIMATOR_LIBRARY')
    if override:
        path = Path(override).resolve(strict=True)
    else:
        crate = Path(__file__).resolve().parents[1] / 'native' / 'goal_estimator'
        target = crate.parents[1] / '.runtime' / 'goal-estimator-target'
        subprocess.run(['cargo', 'build', '--locked', '--release', '--manifest-path',
                        str(crate / 'Cargo.toml'), '--target-dir', str(target)], check=True)
        suffix = 'dylib' if sys.platform == 'darwin' else 'so'
        path = target / 'release' / f'libgoal_estimator.{suffix}'
    lib = ct.CDLL(str(path))
    lib.goal_new.argtypes = [_F64, ct.c_double, _F64]
    lib.goal_new.restype = ct.c_void_p
    lib.goal_free.argtypes = [ct.c_void_p]
    lib.goal_free.restype = None
    lib.goal_update.argtypes = [ct.c_void_p, ct.c_double, _F64, _F64, ct.c_int64, _F64]
    lib.goal_update.restype = None
    lib.goal_from_metric_pose.argtypes = [_F64, _F64, ct.c_double, ct.c_bool, _F64]
    lib.goal_from_metric_pose.restype = None
    lib.hybrid_new.argtypes = [_F64, ct.c_double, _F64]
    lib.hybrid_new.restype = ct.c_void_p
    lib.hybrid_free.argtypes = [ct.c_void_p]
    lib.hybrid_free.restype = None
    lib.hybrid_update.argtypes = [ct.c_void_p, ct.c_double, _F64, _F64, _F64, ct.c_int64, _F64]
    lib.hybrid_update.restype = ct.c_int
    return lib


def _vector(value, shape):
    x = np.ascontiguousarray(value, dtype=np.float64)
    if x.shape != shape or not np.isfinite(x).all():
        raise ValueError(f'Expected finite input with shape {shape}')
    return x


def _ptr(x):
    return x.ctypes.data_as(_F64)


def metric_goal(launch_goal_xyz_m, launch_position_xyz_m, yaw_since_launch_rad, valid):
    """Transform a sensor-estimated vehicle pose in metric launch FLU axes to a goal."""
    goal = _vector(launch_goal_xyz_m, (3,))
    if valid:
        position = _vector(launch_position_xyz_m, (3,))
        yaw = float(yaw_since_launch_rad)
        if not np.isfinite(yaw):
            raise ValueError('Expected finite yaw relative to launch')
    else:
        position = None
        yaw = 0.
    out = np.empty(4, np.float64)
    _library().goal_from_metric_pose(_ptr(goal), _ptr(position) if valid else None, yaw,
                                     bool(valid), _ptr(out))
    return out.astype(np.float32)


def state_with_goal(state13, goal):
    """Encode relative metric goal, observability bit and Euclidean range for the policy."""
    state = np.array(_vector(state13, (13,)), dtype=np.float32, copy=True)
    state[:3] = goal[:3]
    state[8] = goal[3]
    state[12] = np.linalg.norm(goal[:3])
    return state


def library_sha256():
    return hashlib.sha256(Path(_library()._name).read_bytes()).hexdigest()


def _stella_pose(slam_frame):
    if slam_frame is None or slam_frame.position is None:
        return None, 0
    position = _vector(slam_frame.position, (3,))
    rotation = _vector(slam_frame.rotation, (3, 3))
    if (not np.allclose(rotation.T @ rotation, np.eye(3), atol=.003)
            or np.linalg.det(rotation) < .99):
        raise ValueError('Expected camera-to-map rotation')
    lineage = int(slam_frame.map_lineage)
    if lineage < 0:
        raise ValueError('Missing lineage of tracked Stella frame')
    return np.r_[position, rotation.ravel()], lineage


class GoalEstimator:
    """Start a fresh instance per episode and supply every aligned 20 Hz sample.

    Unavailable coordinates are zeroed together with the validity flag. A one
    marks launch or a recent calibrated, launch-anchored visual fix.
    """

    def __init__(self, launch_goal_xyz_m, *, camera_pitch_deg=-20.,
                 camera_offset_body_m=(.06, 0., .025)):
        goal = _vector(launch_goal_xyz_m, (3,))
        lever = _vector(camera_offset_body_m, (3,))
        if not np.isfinite(camera_pitch_deg) or abs(camera_pitch_deg) >= 90:
            raise ValueError('Invalid calibrated camera pitch')
        self._lib = _library()
        self._handle = self._lib.goal_new(_ptr(goal), camera_pitch_deg, _ptr(lever))
        self._finalizer = weakref.finalize(self, self._lib.goal_free, self._handle)
        self._last = None
        self._lock = threading.Lock()

    def update(self, timestamp_s, state13, slam_frame=None):
        # ctypes releases the GIL while Rust holds an exclusive state reference.
        with self._lock:
            return self._update(timestamp_s, state13, slam_frame)

    def _update(self, timestamp_s, state13, slam_frame):
        t = float(timestamp_s)
        if not np.isfinite(t) or self._last is not None and not 0 < t-self._last <= .15:
            raise ValueError('Supply consecutive increasing simulator sensor timestamps')
        state = _vector(state13, (13,))
        imu = np.ascontiguousarray(np.r_[state[3:8], state[9:12]])
        pose, lineage = _stella_pose(slam_frame)
        out = np.empty(4, np.float64)
        self._lib.goal_update(self._handle, t, _ptr(imu), _ptr(pose) if pose is not None else None,
                              lineage, _ptr(out))
        self._last = t
        return out.astype(np.float32)

    def update_state(self, timestamp_s, state13, slam_frame=None):
        goal = self.update(timestamp_s, state13, slam_frame)
        return state_with_goal(state13, goal)


def ground_launch_height(launch_goal_xyz_m):
    """Body clearance over the catalog floor from the launch mission and fixed scene calibration."""
    dz = _vector(launch_goal_xyz_m, (3,))[2]
    altitude = GROUND_CALIBRATION['goal_altitude_m'] - dz
    low, high = GROUND_CALIBRATION['body_altitude_interval_m']
    if not low <= altitude <= high:
        raise ValueError('Mission altitude falls outside the catalog simulator profile')
    return float(altitude - GROUND_CALIBRATION['rendered_floor_altitude_m'])


class GroundAidedRegistration:
    """Register actual camera-to-map Stella poses to observed metric floor odometry."""

    SOURCES = ('unavailable', 'ground-only', 'stella-metric')

    def __init__(self, launch_goal_xyz_m, camera_pitch_deg, camera_body_offset_m):
        goal = _vector(launch_goal_xyz_m, (3,))
        lever = _vector(camera_body_offset_m, (3,))
        self._lib = _library()
        self._handle = self._lib.hybrid_new(_ptr(goal), float(camera_pitch_deg), _ptr(lever))
        self._finalizer = weakref.finalize(self, self._lib.hybrid_free, self._handle)
        self._last = None
        self._lock = threading.Lock()
        self.source = 'unavailable'

    def update(self, timestamp_s, tilt_rad, metric_pose, slam_frame=None):
        with self._lock:
            stamp = float(timestamp_s)
            if not np.isfinite(stamp) or self._last is not None and stamp <= self._last:
                raise ValueError('Expected strictly increasing finite exposure times')
            tilt = _vector(tilt_rad, (2,))
            ground = None if metric_pose is None else _vector(metric_pose, (4,))
            stella, lineage = _stella_pose(slam_frame)
            out = np.empty(4, np.float64)
            source = self._lib.hybrid_update(
                self._handle, stamp, _ptr(tilt), _ptr(ground) if ground is not None else None,
                _ptr(stella) if stella is not None else None, lineage, _ptr(out))
            self._last = stamp
            self.source = self.SOURCES[source]
            return out.astype(np.float32)


class GroundGoalEstimator:
    """Experimental metric backend for simulator runs over a calibrated level floor."""

    def __init__(self, launch_goal_xyz_m, *, camera_metadata, launch_body_height_m):
        from .ground_odometry import GroundOdometry

        self._goal = _vector(launch_goal_xyz_m, (3,)).copy()
        if (camera_metadata.get('texture') != GROUND_CALIBRATION['texture']
                or camera_metadata['pitch_deg'] != GROUND_CALIBRATION['camera_pitch_deg']
                or not np.isclose(launch_body_height_m, ground_launch_height(self._goal), atol=1e-7)):
            raise ValueError('Ground odometry requires the calibrated catalog floor and mission profile')
        self._image_shape = (int(camera_metadata['height']), int(camera_metadata['width']), 3)
        self._odometry = GroundOdometry(
            _vector(camera_metadata['matrix'], (3, 3)), float(camera_metadata['pitch_deg']),
            GROUND_CALIBRATION['camera_body_offset_m'], launch_body_height_m,
        )

        self._registration = GroundAidedRegistration(
            self._goal, camera_metadata['pitch_deg'], GROUND_CALIBRATION['camera_body_offset_m'])

    @property
    def source(self):
        return self._registration.source

    def update_state(self, timestamp_s, state13, slam_frame=None, *, rgb):
        if rgb.dtype != np.uint8 or rgb.shape != self._image_shape:
            raise ValueError('Expected full-resolution calibrated uint8 RGB exposure')
        if not np.isfinite(timestamp_s):
            raise ValueError('Expected finite exposure timestamp')
        state = _vector(state13, (13,))
        tracked = self._odometry.update(rgb, float(timestamp_s), state[6:8])
        pose = np.r_[self._odometry.displacement, self._odometry.yaw] if tracked else None
        goal = self._registration.update(timestamp_s, state[6:8], pose, slam_frame)
        return state_with_goal(state, goal)
