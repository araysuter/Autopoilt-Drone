"""Causal launch-frame anchoring for gravity-aligned metric simulator VIO."""

import numpy as np

from .goal_estimator import metric_goal, state_with_goal

CONTRACT = 'openvins-metric-floor-bootstrap-current-heading-goal-m-v1'


def heading(rotation):
    return np.arctan2(rotation[1, 0], rotation[0, 0])


def yaw_rotation(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])


class MetricVioGoal:
    """One instance per episode. Observer poses refer to the body origin at exposure time."""

    def __init__(self, mission_goal, T_body_camera):
        self.mission_goal = np.asarray(mission_goal, dtype=float)
        extrinsic = np.asarray(T_body_camera, dtype=float)
        if (self.mission_goal.shape != (3,) or not np.isfinite(self.mission_goal).all()
                or extrinsic.shape != (4, 4) or not np.isfinite(extrinsic).all()
                or not np.allclose(extrinsic[3], [0, 0, 0, 1])
                or not np.allclose(extrinsic[:3, :3].T @ extrinsic[:3, :3], np.eye(3))
                or not np.isclose(np.linalg.det(extrinsic[:3, :3]), 1)):
            raise ValueError('Invalid mission or camera calibration')
        self.T_camera_body = np.linalg.inv(extrinsic)
        self.lineage = None
        self.anchor = None
        self.ever_tracked = False
        self.last_stamp = None
        self.position = None
        self.yaw = None
        self.source = 'invalid'

    def update(self, timestamp_s, T_map_camera, lineage, observer_position=None, observer_yaw=None):
        if (not np.isfinite(timestamp_s)
                or self.last_stamp is not None and timestamp_s <= self.last_stamp):
            raise ValueError('Expected consecutive, increasing exposure times')
        self.last_stamp = timestamp_s
        self.position, self.yaw, self.source = None, None, 'invalid'
        if observer_position is not None:
            observer_position = np.asarray(observer_position, dtype=float)
            if (observer_position.shape != (3,) or not np.isfinite(observer_position).all()
                    or observer_yaw is None or not np.isfinite(observer_yaw)):
                raise ValueError('Invalid bootstrap body pose')
        if lineage < 0:
            self.anchor, self.lineage = None, None
            if not self.ever_tracked and observer_position is not None:
                self.position, self.yaw, self.source = observer_position, observer_yaw, 'ground'
        else:
            pose = np.asarray(T_map_camera, dtype=float)
            if pose.shape != (4, 4) or not np.isfinite(pose).all():
                raise ValueError('Invalid metric VIO pose')
            body = pose @ self.T_camera_body
            yaw = heading(body[:3, :3])
            if self.lineage != lineage:
                self.anchor = None
                self.lineage = lineage
            if self.anchor is None and observer_position is not None:
                # Both frames are level. The observer provides the otherwise unknown
                # global translation and yaw; no scale fitting or attitude oracle.
                rotation = yaw_rotation(observer_yaw - yaw)
                self.anchor = rotation, observer_position - rotation @ body[:3, 3]
            if self.anchor is not None:
                rotation, shift = self.anchor
                self.position = rotation @ body[:3, 3] + shift
                self.yaw = heading(rotation @ body[:3, :3])
                self.source, self.ever_tracked = 'vio', True
        return metric_goal(self.mission_goal, self.position, self.yaw, self.position is not None)

    def update_state(self, timestamp_s, state13, **measurements):
        return state_with_goal(state13, self.update(timestamp_s, **measurements))
