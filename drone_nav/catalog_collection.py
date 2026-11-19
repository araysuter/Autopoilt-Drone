"""Collect simulator teacher flights from the complete reviewed route export."""
from __future__ import annotations

import argparse
from dataclasses import replace
import fcntl
import hashlib
from io import BytesIO
import json
from pathlib import Path
import re
import shutil
import tempfile
import time

import numpy as np

from .attitude_collection import atomic_json, file_hash
from .attitude_sim import wrapped
from .scene_suite import CORRECTIVE_PERTURBATION, generate_suite_scene
from .scenes import segment_clear
from .velocity_control import VelocityEnv, normalized_velocity_action, world_to_heading


SCHEMA = 'catalog-stella-velocity-v1'
SLAM_IMAGE_SIZE = 448
CAMERA_RENDER_SIZE = 640
CAMERA_PITCH_DEG = -20.
CAMERA_TEXTURE_VERSION = 'seeded-multiscale-interior-and-exterior-v2'
INITIALIZATION_ANCHOR_SECONDS = 2.
SPLITS = ('train', 'validation', 'development')
TRACKING_GATE = {'min_tracked_frames': 8, 'min_tracked_fraction': .35,
                 'max_consecutive_loss_s_after_initialization': 2.,
                 'short_cold_start': {'scenarios': ['cross-track-late-correction', 'near-goal-overshoot'],
                                      'max_path_length_m': 1.15, 'max_controls': 80}}


def camera_metadata(slam_size=SLAM_IMAGE_SIZE):
    focal, center = slam_size/2, (slam_size-1)/2
    return {'matrix': [[focal, 0., center], [0., focal, center], [0., 0., 1.]],
            'width': slam_size, 'height': slam_size, 'policy_width': 224, 'policy_height': 224,
            'render_width': CAMERA_RENDER_SIZE, 'render_height': CAMERA_RENDER_SIZE,
            'pitch_deg': CAMERA_PITCH_DEG, 'fps': 20, 'texture': CAMERA_TEXTURE_VERSION,
            'initialization_anchor_seconds': INITIALIZATION_ANCHOR_SECONDS}


CAMERA_MATRIX = np.asarray(camera_metadata()['matrix'])


def load_catalog(path):
    raw = Path(path).read_bytes()
    payload = json.loads(raw)
    if str(payload.get('schema_version')) != '1' or payload['counts']['complete'] is not True:
        raise ValueError('Expected a complete version 1 review export')
    routes = payload['routes']
    counts = payload['counts']
    if not routes or any(counts[k] != len(routes) for k in ('total', 'reviewed', 'approved')) or counts['remaining'] != 0:
        raise ValueError('Review export counts disagree')
    ids = set()
    seed_splits = {}
    for route in routes:
        route_id, split, seed = route['id'], route['split'], route['seed']
        review = route['review']
        if (not isinstance(route_id, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*', route_id)
                or route_id in ids or split not in SPLITS or type(seed) is not int):
            raise ValueError(f'Invalid or duplicate route identity: {route_id!r}')
        if seed_splits.setdefault(seed, split) != split:
            raise ValueError(f'Scene seed appears across splits: {seed}')
        if (review['status'] != 'approved' or type(review['revision']) is not int or review['revision'] < 1
                or route['approved_path'] != review['points']
                or route['review_provenance']['revision'] != review['revision']):
            raise ValueError(f'Review path or approval provenance differs: {route_id}')
        if type(route['trainingEligible']) is not bool or (split != 'train' and route['trainingEligible']):
            raise ValueError(f'Invalid training eligibility: {route_id}')
        ids.add(route_id)
    return hashlib.sha256(raw).hexdigest(), routes


def plan_record(route):
    return {'route_id': route['id'], 'seed': route['seed'], 'family': route['family'],
            'split': route['split'], 'scenario': route.get('scenario', 'baseline'),
            'training_eligible': route['split'] == 'train',
            'original_training_eligible': route['trainingEligible'], 'review_revision': route['review']['revision']}


def reviewed_geometry(route):
    """Require matching seeded world geometry, preserving obstacle kind and height."""
    seed, family = route['seed'], route['family']
    boxes = np.asarray(route['obstacles'], dtype=float).reshape(-1, 4)
    goal = np.asarray(route['goal'], dtype=float)
    start = np.asarray(route['start'], dtype=float)
    if goal.shape != (2,) or start.shape != (2,) or not np.isfinite([*start, *goal]).all():
        raise ValueError('Route endpoints are malformed')
    for perturbation in (None, CORRECTIVE_PERTURBATION):
        scene = generate_suite_scene(seed, family, perturbation=perturbation)
        generated = np.asarray([(o.x-o.half_x, o.x+o.half_x, o.y-o.half_y, o.y+o.half_y)
                                for o in scene.obstacles], dtype=float).reshape(-1, 4)
        if (generated.shape == boxes.shape and np.allclose(generated, boxes, atol=1e-8, rtol=0)
                and np.allclose(scene.bounds, route['bounds'], atol=1e-8, rtol=0)
                and np.allclose(scene.goal, goal, atol=1e-8, rtol=0)):
            return replace(scene, start=tuple(start))
    raise ValueError('Catalog bounds, goal, or obstacle footprints differ from the registered simulator scene')


def launch_conditions(route):
    initial = route.get('initialScenario') or {}
    keys = ('position_world_xyz', 'velocity_world_xyz', 'angular_velocity_world_xyz', 'yaw')
    present = [key in initial for key in keys]
    if any(present):
        if not all(present):
            raise ValueError('Incomplete recorded recovery launch state')
        position, velocity, angular = (np.asarray(initial[key], dtype=float) for key in keys[:3])
        yaw = float(initial['yaw'])
    else:
        position, velocity, angular, yaw = np.r_[route['start'], 1.], np.zeros(3), np.zeros(3), 0.
    if (any(v.shape != (3,) for v in (position, velocity, angular))
            or not np.isfinite(np.r_[position, velocity, angular, yaw]).all()
            or not np.allclose(position[:2], route['start'], atol=1e-8, rtol=0)):
        raise ValueError('Recovery launch state disagrees with the reviewed route')
    return position, velocity, angular, yaw


def _surface_texture(image_module, seed, size, base, ground=False):
    from PIL import ImageDraw

    rng = np.random.default_rng(seed)
    pixels = np.clip(np.asarray(base) + rng.normal(0, 5, (size, size, 1)), 0, 255)
    image = image_module.fromarray(pixels.astype(np.uint8), 'RGB')
    draw = ImageDraw.Draw(image)
    # Trackable world-locked detail at several scales, with an irregular pattern.
    for _ in range(9500 if ground else 220):
        x, y = rng.integers(0, size, 2)
        radius = int(rng.choice([2, 3, 5, 8, 13, 21], p=[.2, .22, .23, .20, .1, .05]))
        if not ground:
            radius = max(1, radius // 2)
        color = tuple(map(int, np.clip(np.asarray(base) + rng.choice([-55, -35, 35, 65]), 5, 245)))
        draw.polygon([(x-radius, y), (x, y-radius), (x+radius, y-radius//2),
                      (x+radius//3, y+radius)], fill=color)
    return image


class CatalogVelocityEnv(VelocityEnv):
    """Registered physical scene with a textured, synchronized RGB camera."""

    def __init__(self, *, slam_size=SLAM_IMAGE_SIZE, **kwargs):
        if type(slam_size) is not int or not 224 <= slam_size <= 640:
            raise ValueError('Stella image size must be an integer from 224 through 640')
        kwargs.setdefault('max_steps', 1800)
        super().__init__(initial_position_jitter=0., initial_yaw_jitter=0., **kwargs)
        self.slam_size = slam_size
        self._catalog_route = None
        self._record_physics = False

    def reset_route(self, route):
        self._catalog_route = route
        return self.reset(seed=route['seed'], family=route['family'])

    def _reset_suite(self, seed, family):
        route = self._catalog_route
        if route is None or route['seed'] != seed or route['family'] != family:
            raise ValueError('Use reset_route with an exported route')
        scene = reviewed_geometry(route)
        position, self._launch_velocity, self._launch_angular, yaw = launch_conditions(route)
        self._load_suite_scene(seed, scene, position, yaw)

    def _prepare_suite_camera(self):
        p = self.p
        drone = int(self.aviary.DRONE_IDS[0])
        p.resetBaseVelocity(drone, linearVelocity=self._launch_velocity,
                            angularVelocity=self._launch_angular, physicsClientId=self.client)
        self.aviary._updateAndStoreKinematicInformation()
        self.raw = np.asarray(self.aviary._getDroneStateVector(0), dtype=np.float64)
        xmin, xmax, ymin, ymax = self.scene.bounds
        # Features continue beyond the arena for frames facing outward near
        # launch/goal; scenery is visual-only and outside the flight envelope.
        extent = 9.
        floor = [[xmin-extent, ymin-extent, .003], [xmax+extent, ymin-extent, .003],
                 [xmax+extent, ymax+extent, .003], [xmin-extent, ymax+extent, .003]]
        ground = p.createVisualShape(p.GEOM_MESH,
            vertices=floor,
            indices=[0, 1, 2, 0, 2, 3], uvs=[[0, 0], [1, 0], [1, 1], [0, 1]],
            normals=[[0, 0, 1]] * 4, rgbaColor=[1, 1, 1, 1], physicsClientId=self.client)
        ground_body = p.createMultiBody(baseMass=0, baseCollisionShapeIndex=-1,
                                        baseVisualShapeIndex=ground, physicsClientId=self.client)
        with tempfile.TemporaryDirectory(prefix='catalog-visual-') as tmp:
            texture_file = Path(tmp) / 'ground.png'
            _surface_texture(self.Image, self.scene.seed, 1536, [110, 116, 89], ground=True).save(texture_file)
            texture = p.loadTexture(str(texture_file), physicsClientId=self.client)
            p.changeVisualShape(ground_body, -1, textureUniqueId=texture, physicsClientId=self.client)
            textures = []
            for index, base in enumerate(((129, 110, 88), (114, 123, 131), (103, 125, 86), (148, 128, 100))):
                texture_file = Path(tmp) / f'obstacle-{index}.png'
                _surface_texture(self.Image, self.scene.seed + index + 1, 128, base).save(texture_file)
                textures.append(p.loadTexture(str(texture_file), physicsClientId=self.client))
            rng = np.random.default_rng(np.random.SeedSequence([self.scene.seed, 93107]))
            scenery = []
            for along_x, edge, sign in ((True, xmin, -1), (True, xmax, 1),
                                       (False, ymin, -1), (False, ymax, 1)):
                lo, hi = (ymin, ymax) if along_x else (xmin, xmax)
                for distance in (1.6, 4.1, 7.5):
                    for offset in np.arange(lo+.6, hi, 3.):
                        span = float(offset+rng.uniform(-.55, .55))
                        deep = float(edge+sign*(distance+rng.uniform(-.2, .2)))
                        xy = [deep, span] if along_x else [span, deep]
                        dims = rng.uniform([.22, .22, .45], [.77, .77, 1.65])
                        scenery.append(self._box([*xy, dims[2]], dims.tolist(), [1, 1, 1, 1], collision=False))
            for index, obstacle in enumerate(self.obstacle_ids+scenery):
                p.changeVisualShape(obstacle, -1, textureUniqueId=textures[index % len(textures)],
                                    rgbaColor=[1, 1, 1, 1], physicsClientId=self.client)
        p.performCollisionDetection(physicsClientId=self.client)
        if p.getContactPoints(bodyA=drone, physicsClientId=self.client):
            raise ValueError('Recorded launch has a physical contact')

    def _camera(self):
        # One calibrated exposure feeds both Stella and the resized policy RGB.
        p, size = self.p, CAMERA_RENDER_SIZE
        rotation = np.asarray(p.getMatrixFromQuaternion(self.raw[3:7])).reshape(3, 3)
        eye = self.raw[:3] + rotation @ np.array([.06, 0., .025])
        pitch = np.deg2rad(CAMERA_PITCH_DEG)
        forward = rotation @ np.array([np.cos(pitch), 0., np.sin(pitch)])
        up = rotation @ np.array([-np.sin(pitch), 0., np.cos(pitch)])
        view = p.computeViewMatrix(eye, eye+forward, up)
        projection = p.computeProjectionMatrixFOV(90, 1., .03, 25.)
        rgba = p.getCameraImage(size, size, viewMatrix=view, projectionMatrix=projection,
                                renderer=p.ER_TINY_RENDERER, physicsClientId=self.client)[2]
        rgb = np.asarray(rgba, dtype=np.uint8).reshape(size, size, 4)[..., :3]
        buffer = BytesIO()
        image = self.Image.fromarray(rgb).resize((self.slam_size, self.slam_size), self.Image.Resampling.LANCZOS)
        image.save(buffer, format='JPEG', quality=self.jpeg_quality)
        self.slam_frame_jpeg = buffer.getvalue()
        buffer.seek(0)
        with self.Image.open(buffer) as encoded:
            decoded = encoded.convert('RGB')
            self.slam_frame = np.asarray(decoded, dtype=np.uint8)
            self._frame = np.asarray(decoded.resize((224, 224), self.Image.Resampling.LANCZOS), dtype=np.uint8)
        self._frame_timestamp = self._ticks * self.dt
        self.camera_renders += 1
        return self._frame

    def step_physics_trace(self, action):
        self._physics_trace = []
        self._record_physics = True
        try:
            result = self.step(action)
            return result, np.vstack([self._physics_trace, self.raw.copy()])
        finally:
            self._record_physics = False

    def _velocity_attitude(self, desired_world_xy, yaw_rate):
        if self._record_physics:
            self._physics_trace.append(self.raw.copy())
        return super()._velocity_attitude(desired_world_xy, yaw_rate)


STATE_FIELDS = (
    'launch_frame_mission_target_xyz_m', 'body_accel_specific_force_xyz_m_s2',
    'estimated_roll_pitch_rad', 'unavailable_yaw_zero',
    'body_gyro_xyz_rad_s', 'unavailable_altitude_zero',
)


class PolicyInertialState:
    """Simulated IMU, causal attitude estimate, and a fixed mission command."""

    def __init__(self, env):
        self.env = env
        # An external mission provides the fixed target in launch heading axes.
        self.mission_target = np.r_[world_to_heading(env.goal[:2]-env.raw[:2], env.raw[9]),
                                    env.goal[2]-env.raw[2]]
        seed = env.scene.seed
        self.rng = np.random.default_rng(np.random.SeedSequence([seed, 750061]))
        self.gyro_bias = self.rng.normal(0., .004, 3)
        self.accel_bias = self.rng.normal(0., .025, 3)
        self.timestamp = None
        self.previous_world_velocity = None
        self.tilt = np.zeros(2)

    def update(self, obs):
        env = self.env
        timestamp = float(obs['timestamp'])
        velocity = env.raw[10:13].copy()
        rotation = np.asarray(env.p.getMatrixFromQuaternion(env.raw[3:7])).reshape(3, 3)
        dt = 0. if self.timestamp is None else timestamp-self.timestamp
        if (not np.isfinite(timestamp) or not np.isfinite(velocity).all()
                or not np.isfinite(rotation).all() or (self.timestamp is not None and dt <= 0)):
            raise ValueError('Invalid timed simulator IMU sample')
        acceleration = np.zeros(3) if dt == 0 else (velocity-self.previous_world_velocity)/dt
        force = rotation.T @ (acceleration + np.array([0., 0., env.aviary.G]))
        force = np.round((force + self.accel_bias + self.rng.normal(0., .055, 3)) / .01) * .01
        gyro = rotation.T @ env.raw[13:16]
        gyro = np.round((gyro + self.gyro_bias + self.rng.normal(0., .007, 3)) / .001) * .001
        # Accelerometers measure apparent gravity, including body acceleration.
        # Use them only near 1g and let gyro integration dominate moving periods.
        roll, pitch = self.tilt
        p, q, r = gyro
        self.tilt += dt * np.array([p+np.tan(pitch)*(np.sin(roll)*q+np.cos(roll)*r),
                                    np.cos(roll)*q-np.sin(roll)*r])
        measured_tilt = np.array([np.arctan2(force[1], force[2]),
                                  np.arctan2(-force[0], np.linalg.norm(force[1:]))])
        if dt == 0:
            self.tilt = measured_tilt
        elif abs(np.linalg.norm(force)-env.aviary.G) < .35:
            self.tilt += min(1., .4*dt) * wrapped(measured_tilt-self.tilt)
        self.timestamp = timestamp
        self.previous_world_velocity = velocity
        return np.r_[self.mission_target, force, self.tilt, 0., gyro, 0.].astype(np.float32)


def make_slam(env, *, bridge=None, vocabulary=None):
    from .visual_slam import StellaVisualSlam

    camera = camera_metadata(env.slam_size)
    return StellaVisualSlam(camera['matrix'], bridge=bridge, vocabulary=vocabulary,
                           image_size=(camera['height'], camera['width']), fps=camera['fps'],
                           camera_pitch_deg=camera['pitch_deg'],
                           initialization_anchor_seconds=camera['initialization_anchor_seconds'])


def smooth_route(route, scene):
    """Tangent-continuous quadratic fillets validated against inflated boxes.

    Each sampled chord is checked with a bound on the curve's deviation from
    the chord, keeping the continuous quadratic inside the cleared region.
    """
    points = np.asarray(route['approved_path'], dtype=float)
    clearance = float(route['radius'])
    if (points.ndim != 2 or points.shape[1] != 2 or len(points) < 2
            or not np.isfinite(points).all() or not 0 < clearance < 2
            or not np.allclose(points[[0, -1]], [scene.start, scene.goal], atol=1e-6, rtol=0)):
        raise ValueError('Approved path or clearance is malformed')
    delta = np.diff(points, axis=0)
    lengths = np.linalg.norm(delta, axis=1)
    if np.any(lengths < 1e-6) or not all(segment_clear(a, b, scene, clearance) for a, b in zip(points, points[1:])):
        raise ValueError('Approved path contains duplicate points or fails its review clearance')
    tangents = delta / lengths[:, None]
    pieces = [points[:1]]
    for i, corner in enumerate(points[1:-1], start=1):
        before, after = tangents[i-1:i+1]
        if np.linalg.norm(before-after) < 1e-6:
            pieces.append(corner[None, :])
            continue
        if np.linalg.norm(before+after) < 1e-6:
            raise ValueError(f'Corner {i} doubles back')
        trim = min(.9, .45 * lengths[i-1], .45 * lengths[i])
        for _ in range(10):
            a, b = corner - trim * before, corner + trim * after
            subdivisions = max(4, int(np.ceil(2 * trim / .035)))
            t = np.linspace(0, 1, subdivisions+1)[:, None]
            curved = (1-t)**2 * a + 2*t*(1-t)*corner + t**2*b
            chord_error = np.linalg.norm(a-2*corner+b) / (4 * subdivisions**2)
            if all(segment_clear(x, y, scene, clearance + chord_error) for x, y in zip(curved, curved[1:])):
                pieces.append(curved)
                break
            trim *= .5
        else:
            raise ValueError(f'No clearance-checked curve fits corner {i}')
    pieces.append(points[-1:])
    path = np.concatenate(pieces)
    if not all(segment_clear(a, b, scene, clearance) for a, b in zip(path, path[1:])):
        raise ValueError('Smoothed route contains an unsafe approach or exit')
    samples = [path[0]]
    for a, b in zip(path, path[1:]):
        samples.extend(np.linspace(a, b, max(1, int(np.ceil(np.linalg.norm(b-a)/.045)))+1)[1:])
    return np.asarray(samples)


class CatalogTeacher:
    """Follow the approved curve through velocity commands and physical banks."""

    def __init__(self, env, path, speed=.48):
        self.env = env
        self.path = path
        self.speed = speed
        self.progress = 0
        self.arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
        direction = np.diff(path, axis=0)
        headings = np.unwrap(np.arctan2(direction[:, 1], direction[:, 0]))
        self.headings = np.r_[headings, headings[-1]]
        curvature = np.abs(np.diff(headings)) / np.maximum(np.diff(self.arc[1:]), 1e-8)
        self.curvature = np.r_[curvature, 0., 0.]

    def action(self):
        pos, yaw = self.env.raw[:2], self.env.raw[9]
        end = int(np.searchsorted(self.arc, self.arc[self.progress]+.65, side='right'))
        dist = np.linalg.norm(self.path[self.progress:end]-pos, axis=1)
        self.progress += int(np.argmin(dist))
        current = self.arc[self.progress]
        near = int(np.searchsorted(self.arc, current+.35, side='right'))
        bend = float(np.max(self.curvature[self.progress:near]))
        goal_distance = self.arc[-1]-current
        speed = min(self.speed, .55 / max(bend, 1e-8), max(.12, .9*goal_distance))
        # Feedforward tangent plus cross-track correction. Shorten steering
        # preview in tight curves so the vehicle does not take the inside chord.
        preview = min(.17, max(.035, .23*speed))
        ahead = min(len(self.path)-1, int(np.searchsorted(self.arc, current+preview)))
        goal_yaw = self.headings[ahead]
        tangent = np.array([np.cos(goal_yaw), np.sin(goal_yaw)])
        desired = speed * tangent + 2.1 * (self.path[self.progress]-pos)
        if goal_distance < .4:
            desired = 1.45 * (self.path[-1]-pos)
        desired *= min(1., self.speed / max(np.linalg.norm(desired), 1e-8))
        yaw_rate = np.clip(2.2*wrapped(goal_yaw-yaw), -.8, .8)
        return normalized_velocity_action(np.r_[world_to_heading(desired, yaw), yaw_rate])


def physical_clearance(trace, scene):
    """Conservative minimum XY clearance over consecutive physics-tick chords."""
    positions = trace[:, :2]
    lower = np.minimum(positions[:-1], positions[1:])
    upper = np.maximum(positions[:-1], positions[1:])
    a, delta = positions[:-1], np.diff(positions, axis=0)
    xmin, xmax, ymin, ymax = scene.bounds
    boundary = float(np.min(np.column_stack((positions[:, 0]-xmin, xmax-positions[:, 0],
                                             positions[:, 1]-ymin, ymax-positions[:, 1]))))
    obstacles = [(np.array([o.x-o.half_x, o.y-o.half_y]), np.array([o.x+o.half_x, o.y+o.half_y]))
                 for o in scene.obstacles]

    def exceeds(margin):
        for box_min, box_max in obstacles:
            lo, hi = box_min-margin, box_max+margin
            nearby = ((upper >= lo) & (lower <= hi)).all(axis=1)
            if not nearby.any():
                continue
            origin, direction = a[nearby], delta[nearby]
            moving = np.abs(direction) > 1e-12
            divisor = np.where(moving, direction, 1.)
            t1, t2 = (lo-origin)/divisor, (hi-origin)/divisor
            enter = np.maximum(0., np.where(moving, np.minimum(t1, t2), -np.inf).max(axis=1))
            leave = np.minimum(1., np.where(moving, np.maximum(t1, t2), np.inf).min(axis=1))
            if (enter <= leave).any():
                return False
        return True

    low, high = 0., max(0., boundary)
    for _ in range(14):
        mid = (low+high)/2
        if exceeds(mid):
            low = mid
        else:
            high = mid
    return low


class RouteDeadline(Exception):
    """Pause without classifying an unfinished route as a flight failure."""


def tracking_quality(status_rows, slam_metrics, path_length, scenario, n):
    tracked = sum(status == 'tracked' for status in status_rows)
    first_tracked = status_rows.index('tracked') if tracked else None
    lost_run = longest_loss = 0
    for status in status_rows[first_tracked:] if first_tracked is not None else []:
        lost_run = 0 if status == 'tracked' else lost_run+1
        longest_loss = max(longest_loss, lost_run)
    tracked_fraction = tracked/len(status_rows) if status_rows else None
    latency = np.percentile(np.asarray(slam_metrics)[:, 2], [50, 95]).tolist() if len(slam_metrics) else None
    qualified = (tracked >= TRACKING_GATE['min_tracked_frames']
                 and tracked_fraction >= TRACKING_GATE['min_tracked_fraction']
                 and longest_loss/20 <= TRACKING_GATE['max_consecutive_loss_s_after_initialization'])
    gate = TRACKING_GATE['short_cold_start']
    cold_start = (bool(status_rows) and not qualified and scenario in gate['scenarios']
                  and path_length <= gate['max_path_length_m'] and n <= gate['max_controls'])
    reason = None
    if status_rows and not (qualified or cold_start):
        reason = 'slam_tracking_below_gate' if tracked else 'slam_never_tracked'
    return dict(tracked_frames=tracked, tracked_fraction=tracked_fraction, first_tracked_frame=first_tracked,
                slam_qualified=qualified, cold_start_sample=cold_start,
                longest_consecutive_tracking_loss_s=longest_loss/20 if tracked else None,
                slam_latency_ms_p50_p95=latency), reason


def fly_route(env, route, bridge, vocabulary, *, physics_only, deadline, capture_only=False):
    scene = reviewed_geometry(route)
    path = smooth_route(route, scene)
    obs = env.reset_route(route)
    teacher = CatalogTeacher(env, path)
    sensor = PolicyInertialState(env)
    traces = [env.raw[None, :].copy()]
    actuator = []
    image_rows, raster_rows, status_rows, state_rows, actions, timestamps, slam_metrics = ([] for _ in range(7))
    jpeg_stream, jpeg_offsets = bytearray(), [0]
    slam_positions, slam_rotations = [], []
    slam = None if physics_only or capture_only else make_slam(env, bridge=bridge, vocabulary=vocabulary)
    try:
        while True:
            if time.monotonic() >= deadline:
                raise RouteDeadline()
            stamp = obs['timestamp']
            action = teacher.action()
            if not physics_only:
                if obs['frame_timestamp'] != stamp or not np.isclose(stamp, len(timestamps)/20, atol=1e-9):
                    raise ValueError('Camera/physics clocks differ')
                image_rows.append(obs['frame'].copy())
                jpeg_stream.extend(env.slam_frame_jpeg)
                jpeg_offsets.append(len(jpeg_stream))
                state_rows.append(sensor.update(obs))
                timestamps.append(stamp)
            if slam is not None:
                output = slam.update(env.slam_frame, stamp)
                raster_rows.append(output.raster.copy())
                status_rows.append(output.status)
                slam_metrics.append([output.inliers, output.landmarks, output.processing_ms])
                slam_positions.append(output.position if output.position is not None else np.full(3, np.nan))
                slam_rotations.append(output.rotation if output.rotation is not None else np.full((3, 3), np.nan))
            result, trace = env.step_physics_trace(action)
            obs, _, terminated, truncated, info = result
            actions.append(info['applied_action'])
            traces.append(trace[1:])
            actuator.extend(info['attitude_commands'])
            if terminated or truncated:
                break
    finally:
        if slam is not None:
            slam.close()

    trace = np.concatenate(traces)
    clearance = physical_clearance(trace, scene)
    min_alt, max_alt = float(trace[:, 2].min()), float(trace[:, 2].max())
    goal_radius = float(route['goalRadius'])
    if not np.isclose(goal_radius, .22, atol=1e-9):
        raise ValueError('Goal radius differs from the registered physics environment')
    reasons = []
    if not info['success'] or info['distance'] >= goal_radius:
        reasons.append('goal_not_reached')
    if info['collision']:
        reasons.append('physics_contact')
    if info['out_of_bounds'] or min_alt < .5 or max_alt > 1.5:
        reasons.append('outside_flight_envelope')
    if clearance < route['radius']:
        reasons.append('insufficient_physics_clearance')
    physics_qualified = not reasons
    path_length = float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())
    tracking, tracking_reason = tracking_quality(status_rows, slam_metrics, path_length,
                                                route.get('scenario'), len(actions))
    if capture_only and physics_qualified:
        tracking_reason = 'awaiting_slam_replay'
    if tracking_reason:
        reasons.append(tracking_reason)
    metrics = dict(n=len(actions), simulation_time_s=info['simulation_time'],
                   goal_distance_m=info['distance'], goal_radius_m=goal_radius, collision=info['collision'],
                   out_of_bounds=info['out_of_bounds'], truncated=bool(truncated),
                   physics_clearance_m=clearance, required_clearance_m=route['radius'],
                   altitude_range_m=[min_alt, max_alt], maximum_abs_roll_rad=float(np.abs(trace[:, 7]).max()),
                   maximum_abs_pitch_rad=float(np.abs(trace[:, 8]).max()), path_length_m=path_length,
                   physics_qualified=physics_qualified, tracking_failure=tracking_reason, **tracking)
    qa = {'physics_state': trace, 'smoothed_xy': path,
          'attitude_setpoints': np.asarray(actuator, dtype=np.float32), 'slam_metrics': np.asarray(slam_metrics),
          'slam_camera_position': np.asarray(slam_positions, dtype=np.float32).reshape(-1, 3),
          'slam_camera_rotation': np.asarray(slam_rotations, dtype=np.float32).reshape(-1, 3, 3),
          'timestamps': np.asarray(timestamps, dtype=np.float64)}
    data = {} if physics_only or not physics_qualified else {
        'frames': np.stack(image_rows), 'state': np.stack(state_rows),
        'timestamps': np.asarray(timestamps, dtype=np.float64),
        'actions': np.asarray(actions, dtype=np.float32),
        'slam_frame_jpeg_bytes': np.frombuffer(jpeg_stream, dtype=np.uint8),
        'slam_frame_jpeg_offsets': np.asarray(jpeg_offsets, dtype=np.int64),
    }
    if data and not capture_only:
        data.update(slam_raster=np.stack(raster_rows), slam_status=np.asarray(status_rows, dtype='U12'))
    return metrics, reasons, data, qa


def collect(catalog, output, split, *, bridge=None, vocabulary=None, physics_only=False, capture_only=False,
            max_routes=1, max_wall_seconds=300., max_steps=1800, resume=False, route_ids=None,
            slam_size=SLAM_IMAGE_SIZE):
    catalog_sha, routes = load_catalog(catalog)
    routes = [route for route in routes if route['split'] == split]
    if not routes or max_routes < 1 or not 0 < max_wall_seconds <= 3600 or not 0 < max_steps <= 3000:
        raise ValueError('Choose a nonempty split and bounded collection settings')
    if route_ids and not set(route_ids) <= {route['id'] for route in routes}:
        raise ValueError('Selected pending route IDs must belong to the chosen catalog split')
    output = Path(output).expanduser().resolve()
    if output.is_relative_to(Path('/Volumes')):
        from .training import mounted_nas
        ancestor = output
        while not ancestor.exists():
            ancestor = ancestor.parent
        mounted_nas(ancestor)
    if resume != output.exists():
        raise ValueError('Choose a fresh output or explicitly resume')
    if physics_only and capture_only:
        raise ValueError('Capture-only and physics-only are independent modes')
    if not physics_only and not capture_only:
        import os
        bridge = bridge or os.environ.get('STELLA_SLAM_BRIDGE')
        vocabulary = vocabulary or os.environ.get('STELLA_SLAM_VOCABULARY')
        if not bridge or not vocabulary or not os.access(bridge, os.X_OK) or not Path(vocabulary).is_file():
            raise ValueError('Set the Stella bridge executable and vocabulary before collection')
    config = {'schema': SCHEMA, 'catalog_sha256': catalog_sha, 'split': split,
              'physics_only': physics_only, 'capture_only': capture_only,
              'plan': [plan_record(route) for route in routes],
              'camera': camera_metadata(slam_size), 'tracking_gate': TRACKING_GATE,
              'source_hashes': {name: file_hash(Path(__file__).with_name(name)) for name in (
                  'catalog_collection.py', 'planner_sim.py', 'attitude_sim.py', 'velocity_control.py',
                  'sim.py', 'scene_suite.py', 'scenes.py', *(() if physics_only else ('visual_slam.py',)))},
              'max_steps': max_steps, 'state_fields': list(STATE_FIELDS)}
    if not physics_only and not capture_only:
        config['stella'] = {'bridge_sha256': file_hash(bridge), 'vocabulary_sha256': file_hash(vocabulary)}
    output.mkdir(parents=True, exist_ok=resume)
    manifest_path = output/'manifest.json'
    with (output/'.collection.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if resume:
            manifest = json.loads(manifest_path.read_text())
            if any(manifest.get(key) != value for key, value in config.items()):
                raise ValueError('Resume catalog, source, or collection settings changed')
            for record in manifest['episodes'] + manifest['failures']:
                if 'qa_sha256' in record:
                    if file_hash(output/record['directory']/'qa.npz') != record['qa_sha256']:
                        raise ValueError('Existing QA checksum differs')
                if 'sha256' in record:
                    if file_hash(output/record['directory']/'data.npz') != record['sha256']:
                        raise ValueError('Existing episode checksum differs')
        else:
            manifest = {**config, 'status': 'collecting', 'episodes': [], 'failures': []}
            atomic_json(manifest_path, manifest)

        done = {record['route_id'] for record in manifest['episodes'] + manifest['failures']}
        todo = [route for route in routes if route['id'] not in done
                and (not route_ids or route['id'] in route_ids)][:max_routes]
        deadline = time.monotonic()+max_wall_seconds
        with CatalogVelocityEnv(max_steps=max_steps, slam_size=slam_size) as env:
            for route in todo:
                if time.monotonic() >= deadline:
                    break
                record = plan_record(route)
                try:
                    metrics, reasons, data, qa = fly_route(env, route, bridge, vocabulary,
                                                           physics_only=physics_only, deadline=deadline,
                                                           capture_only=capture_only)
                except RouteDeadline:
                    break
                except (ValueError, RuntimeError) as exc:
                    manifest['failures'].append({**record, 'stage': 'collection', 'reason': str(exc)})
                    atomic_json(manifest_path, manifest)
                    print(f'{record["route_id"]}: {exc}', flush=True)
                    continue
                record.update(metrics)
                if reasons:
                    record.update(stage='quality_check', reason=','.join(reasons), reasons=reasons)
                # QA is a separate artifact, including for physically failed flights.
                directory = record['directory'] = record['route_id']
                with tempfile.TemporaryDirectory(prefix='.episode-', dir=output) as temp:
                    stage = Path(temp)/directory
                    stage.mkdir()
                    np.savez_compressed(stage/'qa.npz', **qa)
                    record['qa_sha256'] = file_hash(stage/'qa.npz')
                    if data:
                        np.savez_compressed(stage/'data.npz', **data)
                        record['sha256'] = file_hash(stage/'data.npz')
                    target = output/directory
                    if target.exists():
                        # This route was absent from the manifest after an interrupted save.
                        shutil.rmtree(target)
                    stage.rename(target)
                manifest['failures' if reasons else 'episodes'].append(record)
                atomic_json(manifest_path, manifest)
                print(f'{directory}: {record.get("reason", "accepted")} ({metrics["n"]} controls)', flush=True)
        manifest['status'] = ('complete' if len(manifest['episodes'])+len(manifest['failures']) == len(routes)
                              else 'collecting')
        atomic_json(manifest_path, manifest)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--catalog', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--split', choices=SPLITS, required=True)
    parser.add_argument('--bridge')
    parser.add_argument('--vocabulary')
    parser.add_argument('--physics-only', action='store_true')
    parser.add_argument('--capture-only', action='store_true',
                        help='Save physically qualified real camera flights pending offline SLAM replay')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--route-id', dest='route_ids', action='append',
                        help='Attempt only the selected pending catalog route, repeatable')
    parser.add_argument('--max-routes', type=int, default=1)
    parser.add_argument('--max-wall-seconds', type=float, default=300.)
    parser.add_argument('--max-steps', type=int, default=1800)
    parser.add_argument('--slam-size', type=int, default=SLAM_IMAGE_SIZE)
    values = vars(parser.parse_args())
    manifest = collect(**values)
    print(json.dumps({key: len(manifest[key]) for key in ('plan', 'episodes', 'failures')} |
                     {'status': manifest['status']}))


if __name__ == '__main__':
    main()
