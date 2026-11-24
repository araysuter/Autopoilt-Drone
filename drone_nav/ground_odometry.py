"""Causal simulator floor odometry. Requires measured launch clearance over a level textured plane."""
from __future__ import annotations

import cv2
import numpy as np


def rotation(roll, pitch, yaw):
    cr, cp, cy = np.cos([roll, pitch, yaw])
    sr, sp, sy = np.sin([roll, pitch, yaw])
    return np.array([[cy*cp, cy*sp*sr-sy*cr, cy*sp*cr+sy*sr],
                     [sy*cp, sy*sp*sr+cy*cr, sy*sp*cr-cy*sr],
                     [-sp, cp*sr, cp*cr]])


class GroundOdometry:
    """Experimental coarse launch-frame displacement. Tracking alone cannot certify a stop."""

    terminal_precision_qualified = False

    def __init__(self, camera_matrix, pitch_deg, lever_body_m, launch_body_height_m):
        if not np.isfinite(launch_body_height_m) or launch_body_height_m <= 0:
            raise ValueError('A measured positive launch clearance is required')
        matrix = np.asarray(camera_matrix, dtype=float)
        lever_body_m = np.asarray(lever_body_m, dtype=float)
        if (matrix.shape != (3, 3) or not np.isfinite(matrix).all()
                or matrix[0, 0] <= 0 or matrix[1, 1] <= 0
                or not np.allclose(matrix[2], [0., 0., 1.])
                or lever_body_m.shape != (3,) or not np.isfinite(lever_body_m).all()
                or not np.isfinite(pitch_deg) or abs(pitch_deg) >= 90):
            raise ValueError('Invalid camera calibration')
        pitch = np.deg2rad(pitch_deg)
        self.optical = np.array([[0., np.sin(pitch), np.cos(pitch)],
                                 [-1., 0., 0.], [0., -np.cos(pitch), np.sin(pitch)]])
        self.inverse_k = np.linalg.inv(matrix)
        self.lever = np.asarray(lever_body_m)
        self.launch_height = launch_body_height_m
        self.anchor = None
        self.started = False
        self.valid = False
        self.yaw = 0.
        self.displacement = np.zeros(3)
        self.last_stamp = None

    def _rays(self, points, tilt):
        rays = np.column_stack((points, np.ones(len(points)))) @ self.inverse_k.T
        rays = rays @ (rotation(*tilt, 0.) @ self.optical).T
        return rays[:, :2] / -rays[:, 2:3]

    def update(self, rgb, stamp, tilt):
        """Return tracking success. Displacement and yaw are relative to launch heading."""
        if (rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8
                or np.shape(tilt) != (2,) or not np.isfinite(tilt).all()):
            raise ValueError('Expected calibrated RGB exposure and finite roll/pitch')
        if not np.isfinite(stamp) or (self.last_stamp is not None and stamp <= self.last_stamp):
            raise ValueError('Exposures must be ordered')
        self.last_stamp = stamp
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        lever = rotation(*tilt, 0.) @ self.lever
        if self.anchor is None:
            if self.started:
                return False
            self.started = True
            camera = lever.copy()
            camera[2] += self.launch_height
        else:
            ref, corners, ground, ref_stamp, ref_yaw = self.anchor
            current, status, _ = cv2.calcOpticalFlowPyrLK(ref, gray, corners, None)
            back, back_status, _ = cv2.calcOpticalFlowPyrLK(gray, ref, current, None)
            keep = ((status.ravel() == 1) & (back_status.ravel() == 1)
                    & (np.linalg.norm((corners-back)[:, 0], axis=1) < .8)
                    & (current[:, 0, 1] > gray.shape[0]*.59))
            self.valid = False
            if keep.sum() < 12:
                return False
            rays = self._rays(current[keep, 0], tilt)
            transform, inliers = cv2.estimateAffinePartial2D(
                rays, ground[keep], method=cv2.RANSAC, ransacReprojThreshold=.017)
            if transform is None or inliers.sum() < max(12, .55*len(rays)):
                return False
            if not np.isfinite(transform).all():
                return False
            self.yaw = np.arctan2(transform[1, 0], transform[0, 0])
            camera = np.r_[transform[:, 2], np.linalg.norm(transform[:, 0])]
            self.displacement = camera - rotation(0., 0., self.yaw) @ lever - [0., 0., self.launch_height]
            self.valid = True
            if stamp-ref_stamp < .45 and abs(np.angle(np.exp(1j*(self.yaw-ref_yaw)))) < .22:
                return True

        mask = np.zeros_like(gray)
        mask[int(.70*len(gray)):, :] = 255
        corners = cv2.goodFeaturesToTrack(gray, 160, .012, 7., mask=mask)
        if corners is None or len(corners) < 12:
            return self.valid
        rays = self._rays(corners[:, 0], tilt)
        ground = camera[:2] + camera[2]*rays @ rotation(0., 0., self.yaw)[:2, :2].T
        self.anchor = gray, corners, ground, stamp, self.yaw
        self.valid = True
        return True
