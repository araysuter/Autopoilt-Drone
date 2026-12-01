"""Simulator local planner using RGB, estimated metric depth, Stella and a launch goal.

Poses map optical (right/down/forward) into launch (forward/left/up). Both
visual estimators share a camera and can share biases. Their agreement is a
consistency check, not independent proof of metric accuracy.
"""
from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt

from drone_nav import simulator_goal_velocity, simulator_gps
from drone_nav.velocity_control import normalized_velocity_action
from experiments.reward100k.camera_depth_fusion import project_scan
from experiments.reward100k.range_control import DIRECTIONS, GRID, HALF, RANGE, RESOLUTION, waypoint_from_cost


CONTRACT = 'sim-wide-center-rgbd-stella-localmap-launch-goal-v1'


def heading_rotation(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])


@dataclass
class Pose:
    center: np.ndarray
    rotation: np.ndarray


def metric_scale(mapped, depth, profile):
    """Robust optical-Z ratio for landmarks reprojected into this same exposure."""
    points = mapped.tracked_camera_points
    if mapped.status != 'tracked' or points is None:
        return None
    points = points[np.isfinite(points).all(axis=1) & (points[:, 2] > 1e-4)]
    if len(points) < 12:
        return None
    uv = points[:, :2] / points[:, 2:] * [profile.fx, profile.fy] + [profile.cx, profile.cy]
    uv = np.rint(uv).astype(np.int64)
    keep = ((uv >= 0) & (uv < [profile.width, profile.height])).all(axis=1)
    u, v = uv[keep].T
    z = depth.optical_z_m[v, u]
    usable = depth.observed[v, u] & (depth.confidence[v, u] >= .2) & (z >= .3) & (z <= 8.)
    ratios = z[usable] / points[keep, 2][usable]
    if len(ratios) < 12:
        return None
    median = np.median(ratios)
    if not .02 <= median <= 100 or np.median(np.abs(ratios - median)) > .35 * median:
        return None
    return float(median)


def pnp_delta(ref_gray, gray, old_depth, K):
    """Current optical pose in the reference optical frame, in predicted metres."""
    depth = old_depth.optical_z_m
    usable = old_depth.observed & (old_depth.confidence >= .2) & (depth >= .25) & (depth <= 8.)
    corners = cv2.goodFeaturesToTrack(ref_gray, 220, .012, 7, mask=usable.astype(np.uint8))
    if corners is None or len(corners) < 12:
        return None
    nxt, status, _ = cv2.calcOpticalFlowPyrLK(ref_gray, gray, corners, None)
    back, reverse, _ = cv2.calcOpticalFlowPyrLK(gray, ref_gray, nxt, None)
    valid = status.ravel().astype(bool) & reverse.ravel().astype(bool)
    valid &= np.linalg.norm(corners[:, 0] - back[:, 0], axis=1) < 1.5
    uv, now = corners[valid, 0], nxt[valid, 0]
    if len(uv) < 12:
        return None
    u, v = np.rint(uv).astype(int).T
    z = depth[v, u]
    xyz = np.column_stack(((uv - K[:2, 2]) / K.diagonal()[:2], np.ones(len(uv)))) * z[:, None]
    success, rvec, tvec, inliers = cv2.solvePnPRansac(
        xyz, now, K, None, iterationsCount=64, reprojectionError=2., confidence=.99,
        flags=cv2.SOLVEPNP_EPNP)
    if not success or inliers is None or len(inliers) < max(10, .55 * len(uv)):
        return None
    # Reject fits supported by a tiny cluster of pixels.
    ids = inliers.ravel()
    if np.any(np.ptp(uv[ids], axis=0) < np.asarray(gray.shape[::-1]) * .12):
        return None
    rvec, tvec = cv2.solvePnPRefineLM(xyz[ids], now[ids], K, None, rvec, tvec)
    rotation = cv2.Rodrigues(rvec)[0].T
    return Pose(-rotation @ tvec.ravel(), rotation)


def motion_plausible(delta, dt):
    angle = np.arccos(np.clip((np.trace(delta.rotation) - 1) * .5, -1, 1))
    return np.linalg.norm(delta.center) < .08 + 1.8 * dt and angle < .12 + 2.5 * dt


class RecentCells:
    """Time-stamped free and occupied observations in a rolling launch-frame grid."""
    def __init__(self):
        self.size = 151
        shape = (self.size, self.size)
        self.keys = np.full((*shape, 2), np.iinfo(np.int32).min, dtype=np.int64)
        self.seen_at = np.full(shape, -np.inf)
        self.occupied = np.zeros(shape, dtype=bool)

    def record(self, coordinates, occupied, stamp):
        if len(coordinates):
            cells = np.rint(coordinates / RESOLUTION).astype(np.int64)
            i, j = (cells % self.size).T
            self.keys[i, j] = cells
            self.seen_at[i, j] = stamp
            self.occupied[i, j] = occupied

    def update(self, scan, free_scan, position, yaw, stamp):
        rotation = heading_rotation(yaw)[:2, :2]
        visible = np.isfinite(free_scan) & (free_scan > 0.)
        rays = DIRECTIONS[visible] @ rotation.T
        distances = np.fmin(scan, free_scan)[visible]
        steps = np.arange(0., RANGE, RESOLUTION * .8)
        clear = steps[None, :] < np.minimum(RANGE, distances)[:, None] - .12
        samples = position + rays[:, None, :] * steps[None, :, None]
        self.record(samples[clear], False, stamp)
        hit = (scan > 0.) & (scan < RANGE)
        self.record(position + (DIRECTIONS[hit] @ rotation.T) * scan[hit, None], True, stamp)
        cells = np.rint((GRID @ heading_rotation(yaw)[:2, :2].T + position) / RESOLUTION).astype(np.int64)
        i, j = np.moveaxis(cells % self.size, -1, 0)
        known = np.all(self.keys[i, j] == cells, axis=-1) & (stamp - self.seen_at[i, j] <= 18.)
        return known, known & self.occupied[i, j]


def free_ranges(depth, profile, body_to_level):
    """Only a visible horizontal ray with accepted depth can clear map cells."""
    rays = np.column_stack((DIRECTIONS, np.zeros(len(DIRECTIONS))))
    optical = rays @ body_to_level @ np.asarray(profile.optical_to_body)
    z = optical[:, 2]
    uv = optical[:, :2] / np.maximum(z[:, None], 1e-5)
    uv = np.rint(uv * [profile.fx, profile.fy] + [profile.cx, profile.cy]).astype(int)
    visible = (z > .001) & np.all((uv >= 0) & (uv < [profile.width, profile.height]), axis=1)
    u, v = uv[visible].T
    measured = depth.optical_z_m[v, u]
    confident = depth.observed[v, u] & (depth.confidence[v, u] >= .2) & (measured > 0.)
    free = np.full(len(z), np.nan)
    # Keep a short margin for the offset between the body and optical centre.
    free[visible] = np.where(confident, measured / z[visible] - np.linalg.norm(profile.camera_in_body_m), np.nan)
    return free


class CameraMapPrior:
    """Create once per episode and update from synchronized, rectified camera exposures."""
    def __init__(self, profile, launch_goal_xyz_m):
        self.profile = profile
        self.goal = np.asarray(launch_goal_xyz_m, dtype=float)
        if self.goal.shape != (3,) or not np.isfinite(self.goal).all():
            raise ValueError('Mission goal must contain three finite launch-frame coordinates')
        self.K = np.array([[profile.fx, 0., profile.cx], [0., profile.fy, profile.cy], [0., 0., 1.]])
        self.mount = np.asarray(profile.optical_to_body)
        self.lever = np.asarray(profile.camera_in_body_m)
        self.pose = Pose(self.lever.copy(), self.mount.copy())
        self.last_body = np.zeros(3)
        self.heading_velocity = np.zeros(3)
        self.velocity = np.zeros(3)
        self.heading_goal = self.goal.copy()
        self.cells = RecentCells()
        self.scales = deque(maxlen=11)
        self.navigation_history = deque(maxlen=6)
        self.stella_ref = None
        self.rgb_ref = None
        self.stamp = None
        self.fix_stamp = None
        self.lineage = None
        self.yaw = 0.
        self.turn = 0.
        self.scanned = False
        self.valid = False
        self.residual_allowed = False
        self.status = 'uninitialized'
        self.command = np.zeros(3, dtype=np.float32)

    def _track(self, gray, depth, mapped, stamp):
        if mapped.map_lineage != self.lineage:
            self.scales.clear()
            self.stella_ref = None
            self.lineage = mapped.map_lineage
        scale = metric_scale(mapped, depth, self.profile)
        if scale is not None:
            self.scales.append(scale)
        if self.rgb_ref is None:
            self.status = 'launch'
            return self.pose
        ref_gray, ref_depth, ref_pose, ref_stamp = self.rgb_ref
        dt = stamp - ref_stamp
        delta = pnp_delta(ref_gray, gray, ref_depth, self.K) if dt <= 1.5 else None
        rgb_pose = None
        if delta is not None and motion_plausible(delta, dt):
            rgb_pose = Pose(ref_pose.center + ref_pose.rotation @ delta.center, ref_pose.rotation @ delta.rotation)
        stella_pose = None
        if mapped.status == 'tracked' and self.stella_ref is not None and self.scales:
            ref, base, base_stamp = self.stella_ref
            delta_rot = ref.rotation.T @ mapped.rotation
            delta_m = ref.rotation.T @ (mapped.position - ref.position) * float(np.median(self.scales))
            delta = Pose(delta_m, delta_rot)
            if motion_plausible(delta, min(1.5, stamp - base_stamp)):
                stella_pose = Pose(base.center + base.rotation @ delta_m, base.rotation @ delta_rot)
        if stella_pose is not None and rgb_pose is not None:
            diff = stella_pose.rotation.T @ rgb_pose.rotation
            orientation_error = np.arccos(np.clip((np.trace(diff) - 1) * .5, -1, 1))
            if orientation_error < .12 and np.linalg.norm(stella_pose.center - rgb_pose.center) < .12 + .35 * dt:
                self.status = 'depth-and-stella'
                return Pose(.5 * (rgb_pose.center + stella_pose.center), stella_pose.rotation)
            self.status = 'rgb-depth-disagreement'
            return rgb_pose
        if stella_pose is not None:
            self.status = 'scaled-stella'
            return stella_pose
        self.status = 'rgb-depth-odometry' if rgb_pose is not None else 'unlocalized'
        return rgb_pose

    def update(self, rgb, slam_frame, depth_frame, timestamp):
        stamp = float(timestamp)
        if not np.isfinite(stamp) or (self.stamp is not None and stamp <= self.stamp):
            raise ValueError('Expected strictly increasing exposure timestamps')
        if rgb.shape != (self.profile.height, self.profile.width, 3) or rgb.dtype != np.uint8:
            raise ValueError('RGB must match the rectified camera profile')
        if depth_frame.optical_z_m.shape != rgb.shape[:2] or depth_frame.observed.shape != rgb.shape[:2] or depth_frame.confidence.shape != rgb.shape[:2]:
            raise ValueError('Depth and RGB must be registered')
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        pose = self._track(gray, depth_frame, slam_frame, stamp)
        self.stamp = stamp
        self.valid = pose is not None
        self.residual_allowed = False
        self.command = np.zeros(3, dtype=np.float32)
        if not self.valid:
            self.navigation_history.clear()
            return self.command.copy()
        dt = None if self.fix_stamp is None else stamp - self.fix_stamp
        self.fix_stamp = stamp
        self.pose = pose
        self.rgb_ref = gray, depth_frame, pose, stamp
        if slam_frame.status == 'tracked':
            self.stella_ref = slam_frame, pose, stamp
        body_rotation = pose.rotation @ self.mount.T
        body_position = pose.center - body_rotation @ self.lever
        yaw = np.arctan2(body_rotation[1, 0], body_rotation[0, 0])
        delta_yaw = np.arctan2(np.sin(yaw-self.yaw), np.cos(yaw-self.yaw))
        self.turn += delta_yaw
        self.yaw = yaw
        level = heading_rotation(yaw)
        if dt is not None:
            self.velocity = .5 * self.velocity + .5 * (body_position - self.last_body) / dt
        self.last_body = body_position
        self.heading_velocity = level.T @ self.velocity
        self.heading_goal = level.T @ (self.goal - body_position)
        body_to_level = level.T @ body_rotation
        scan = project_scan(depth_frame, self.profile, body_to_level=body_to_level, min_confidence=.09)
        free_scan = free_ranges(depth_frame, self.profile, body_to_level)
        known, occupied = self.cells.update(scan, free_scan, body_position[:2], yaw, stamp)
        if self.turn >= 2 * np.pi - .35:
            self.scanned = True
        if not self.scanned:
            self.command[2] = .65
            return self.command.copy()
        if np.count_nonzero(np.isfinite(scan)) < 8:
            self.status += '-no-scan'
            return self.command.copy()
        clearance = distance_transform_edt(~occupied) * RESOLUTION if occupied.any() else np.full(known.shape, RANGE)
        margin = np.clip(clearance[HALF, HALF] - .04, .15, .40)
        cost = 1. + 2. * np.exp(-np.maximum(clearance-.40, 0.)/.25) + 3. * (~known)
        cost[clearance < margin] = np.inf
        waypoint = waypoint_from_cost(cost, self.heading_goal[:2])
        if np.linalg.norm(self.heading_goal[:2]) < .5:
            waypoint = self.heading_goal[:2].copy()
        cell = np.rint(waypoint / RESOLUTION).astype(int) + HALF
        if np.linalg.norm(waypoint) > .08:
            self.command[2] = np.clip(np.arctan2(waypoint[1], waypoint[0]), -.8, .8)
        if not known[tuple(cell)] or clearance[tuple(cell)] < margin:
            return self.command.copy()
        velocity = 1.35 * waypoint - .48 * self.heading_velocity[:2]
        velocity *= min(1., .55/max(np.linalg.norm(velocity), 1e-6))
        self.command[:2] = normalized_velocity_action([*velocity, 0.])[:2]
        self.residual_allowed = True
        return self.command.copy()

    def policy_state(self, imu_state13, timestamp):
        """Replace all 11 navigation values, retaining only the eight inertial slots."""
        stamp = float(timestamp)
        if self.stamp is None or not np.isfinite(stamp) or stamp < self.stamp:
            raise ValueError('Policy state must follow the camera exposure')
        fresh = self.valid and stamp - self.stamp <= .45
        gps = np.zeros(5, dtype=np.float32)
        vel = np.zeros(2, dtype=np.float32)
        rates = np.zeros(4, dtype=np.float32)
        if fresh:
            gps[:3] = self.heading_goal
            gps[3] = np.linalg.norm(self.heading_velocity[:2])
            gps[4] = np.linalg.norm(self.heading_goal)
            vel = simulator_goal_velocity.from_gps(gps, np.asarray(0.), self.heading_velocity)
            sample = gps[[0, 1, 3, 4]]
            if self.navigation_history and stamp <= self.navigation_history[-1][0]:
                raise ValueError('Control exposures must increase strictly')
            self.navigation_history.append((stamp, sample))
            last_time, last_sample = self.navigation_history[0]
            if stamp > last_time:
                rates = (sample - last_sample) / (stamp - last_time)
        else:
            self.residual_allowed = False
            self.command.fill(0.)
            self.navigation_history.clear()
        return np.r_[simulator_gps.policy_state(imu_state13, gps), vel, rates].astype(np.float32)
