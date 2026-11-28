"""Re-render original correction camera exposures from recorded pre-action physics."""
from contextlib import contextmanager
import hashlib
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryFile
import zipfile

import numpy as np
from PIL import Image

from .attitude_collection import file_hash
from .catalog_collection import CatalogVelocityEnv, PolicyInertialState, camera_metadata, launch_conditions, plan_record
from .prepare_gps_dataset import CORRECTION_MANIFESTS


@contextmanager
def _policy_frames(path, n):
    with zipfile.ZipFile(path) as source, source.open('frames.npy') as stream:
        if np.lib.format.read_magic(stream) != (1, 0):
            raise ValueError('Unexpected policy image array version')
        shape, fortran, dtype = np.lib.format.read_array_header_1_0(stream)
        if shape != (n, 224, 224, 3) or fortran or dtype != np.uint8:
            raise ValueError('Original policy image format differs')

        def images():
            for _ in range(n):
                yield np.frombuffer(stream.read(224 * 224 * 3), np.uint8).reshape(224, 224, 3)

        yield images()


def _verified_images(env, frames, states, stamps, physics, exposures):
    n = len(stamps)
    if (exposures.shape != (n, 32) or exposures.dtype != np.uint8
            or physics.shape[0] != n * env.substeps + 1 or states.shape != (n, 13)):
        raise ValueError('Correction camera archive dimensions differ')
    if physics.shape[1] != 20 or not np.array_equal(env.raw, physics[0]):
        raise ValueError('Original launch physics differs')
    imu = PolicyInertialState(env)
    for i, stamp in enumerate(stamps):
        obs = env._observation()
        rgb = env.slam_frame
        if (rgb.dtype != np.uint8 or rgb.shape != (448, 448, 3)
                or obs['timestamp'] != stamp or obs['frame_timestamp'] != stamp
                or hashlib.sha256(rgb.tobytes()).digest() != exposures[i].tobytes()
                or not np.array_equal(obs['frame'], next(frames))
                or not np.array_equal(imu.update(obs), states[i])):
            raise ValueError(f'Original correction camera, timestamp or inertial state differs at control {i}')
        yield rgb
        # CtrlAviary archives its executed RPMs in each post-tick state.
        # Driving Bullet with them preserves its internal orientation and
        # renderer state, including the last control's terminal physics.
        for tick in range(i * env.substeps + 1, (i + 1) * env.substeps + 1):
            expected = physics[tick]
            raw, *_ = env.aviary.step(expected[16:20].reshape(1, 4))
            env.raw = np.asarray(raw[0], dtype=np.float64)
            if not np.array_equal(env.raw, expected):
                raise ValueError(f'Original correction motor replay differs at physics tick {tick}')
            env._ticks += 1
        if i + 1 < n:
            env._camera()



def _spooled_images(spool, sizes, hashes):
    for i, size in enumerate(sizes):
        encoded = spool.read(size)
        if len(encoded) != size:
            raise ValueError(f'Truncated correction camera spool at control {i}')
        with Image.open(BytesIO(encoded)) as image:
            if image.format != 'JPEG' or image.size != (448, 448):
                raise ValueError('Unexpected camera encoding in correction spool')
            rgb = np.asarray(image.convert('RGB'), dtype=np.uint8)
        if hashlib.sha256(rgb.tobytes()).digest() != hashes[i].tobytes():
            raise ValueError(f'Spooled correction exposure differs at control {i}')
        yield rgb


@contextmanager
def correction_exposures(manifest_path, row, route):
    """Yield decoded RGB exposures, in original control order, after exact checks."""
    manifest_path = Path(manifest_path)
    manifest = json.loads(manifest_path.read_text())
    plan = plan_record(route)
    if (file_hash(manifest_path) != CORRECTION_MANIFESTS.get(row['kind'])
            or manifest['schema'] != 'catalog-stella-policy-correction-v1' or manifest['camera'] != camera_metadata()
            or manifest['split'] != 'train' or not manifest['simulator_only']
            or plan not in manifest['plan']
            or any(row.get(k) != v for k, v in plan.items())
            or row['directory'] != route['id']):
        raise ValueError('Correction route or original simulator camera identity differs')
    archived = [r for r in manifest['episodes'] if r['route_id'] == route['id']]
    if len(archived) != 1 or any(row.get(k) != v for k, v in archived[0].items()):
        raise ValueError('Correction row differs from the qualified archive')
    directory = manifest_path.parent / row['directory']
    data_path, qa_path = directory / 'data.npz', directory / 'qa.npz'
    if file_hash(data_path) != row['sha256'] or file_hash(qa_path) != row['qa_sha256']:
        raise ValueError('Correction archive digest differs')
    with np.load(data_path, allow_pickle=False) as data, np.load(qa_path, allow_pickle=False) as qa:
        physics, stamps = qa['physics_state'], data['timestamps']
        if (not row['physics_qualified'] or not np.array_equal(stamps, qa['timestamps'])
                or not np.array_equal(data['actions'], qa['executed_actions'])
                or not np.array_equal(data['expert_mask'], np.arange(row['n']) >= row['takeover_step'])):
            raise ValueError('Qualified correction timestamps, actions or mask differ')
        launch = route
        if row['launch'] == 'jitter':
            # Original Full60 jitter schedule, kept independent of the policy
            # module so CPU replay workers need no training runtime.
            position, velocity, angular, yaw = launch_conditions(route)
            rng = np.random.default_rng(route['seed'])
            delta = rng.uniform(-.12, .12, 3)
            delta[2] = np.clip(delta[2], -.1, .1)
            position = position + delta
            launch = dict(route, start=position[:2].tolist(), initialScenario={
                **(route.get('initialScenario') or {}), 'position_world_xyz': position.tolist(),
                'velocity_world_xyz': velocity.tolist(), 'angular_velocity_world_xyz': angular.tolist(),
                'yaw': yaw + float(rng.uniform(-.2, .2))})
        # HoldEnv uses this exact parent camera and reset path. Its hold logic
        # is only needed when integrating actions, and imports the policy stack.
        hashes = qa['exposures']
        sizes = []
        # Prepare one anonymous file before the mapper starts. Copy the
        # renderer's original compressed output; never re-encode verified RGB.
        with TemporaryFile() as spool:
            with CatalogVelocityEnv(slam_size=448, max_steps=row['n'] + 1) as env, _policy_frames(data_path, row['n']) as frames:
                env.reset_route(launch)
                for _ in _verified_images(env, frames, data['state'], stamps, physics, hashes):
                    encoded = env.slam_frame_jpeg
                    sizes.append(spool.write(encoded))
            spool.seek(0)
            yield _spooled_images(spool, sizes, hashes)
