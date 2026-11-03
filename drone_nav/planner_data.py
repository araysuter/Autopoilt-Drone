"""Bounded-RAM, episode-sharded 10 Hz visual planner demonstrations.

Each RGB frame is written exactly once to a .npy memory map. Episodes reserve
their maximum rows and declare ``n`` observed preterminal rows. Explicit v3
collections retain observations with invalid expert labels and mark them in
``expert_valid``; training must mask those rows. Reserved rows never enter a
dataset. Items are numpy arrays so callers own tensor conversion and batching.
"""
from __future__ import annotations

import argparse
from collections import OrderedDict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import math
import multiprocessing
import os
from pathlib import Path
import subprocess
import shutil
import sys
import time
import zlib
import numpy as np

from .environments import OUTDOOR_FAMILIES, environment_family
from .collection_plan import (COLLECTION_VERSION, normalize_plan, scene_identity,
                              validate_expert_status)
from .planner_sim import (CONTRACT, IMAGE_SIZE, PLANNER_SETTINGS, PLAN_INTERVAL,
                          TRACKER_HZ, PlannerEnv, WaypointTracker, expert_waypoints)

SCHEMA_VERSION = 'planner-dataset-v1'
CONTRACT_HASH = hashlib.sha256(json.dumps(PLANNER_SETTINGS, sort_keys=True,
                                        separators=(',', ':')).encode()).hexdigest()


def _suite_settings(suite):
    if suite == 'outdoor-v1':
        return PLANNER_SETTINGS
    from .planner_sim import planner_settings
    return planner_settings(suite)


def _suite_families(suite):
    if suite == 'outdoor-v1':
        return OUTDOOR_FAMILIES
    from .scene_suite import scene_families
    return scene_families(suite)


def _settings_hash(settings):
    return hashlib.sha256(json.dumps(settings, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _manifest_path(path):
    path = Path(path)
    return path/'manifest.json' if path.is_dir() else path


def _safe_array_path(root, name):
    result = (root/name).resolve()
    if not result.is_relative_to(root.resolve()):
        raise ValueError('dataset array path leaves manifest directory')
    return result


def validate_manifest(manifest_path, check_hashes=True):
    path = _manifest_path(manifest_path)
    manifest = json.loads(path.read_text())
    if manifest.get('schema_version') != SCHEMA_VERSION or manifest.get('contract') != CONTRACT:
        raise ValueError('incompatible planner dataset schema or contract')
    suite = manifest.get('suite', 'outdoor-v1')
    settings = _suite_settings(suite)
    if suite != 'outdoor-v1' and manifest.get('status') != 'complete':
        raise ValueError('dataset collection is not complete')
    if manifest.get('environment_metadata') != settings:
        raise ValueError('incompatible planner renderer/dynamics metadata')
    if manifest.get('contract_hash') != _settings_hash(settings):
        raise ValueError('incompatible planner contract hash')
    if manifest.get('split') not in ('train', 'validation', 'test'):
        raise ValueError('invalid dataset split')
    episodes = manifest.get('episodes', [])
    if not episodes:
        raise ValueError('dataset has no episodes')
    if suite != 'outdoor-v1':
        collection = manifest.get('collection', {})
        config_payload = {key: value for key, value in collection.items() if key != 'config_hash'}
        if (_settings_hash(config_payload) != collection.get('config_hash') or
                manifest.get('collection_config_hash') != collection.get('config_hash')):
            raise ValueError('invalid collection provenance hash')
        if (manifest.get('requested_episodes') != len(episodes) or
                collection.get('episodes') != len(episodes) or
                collection.get('suite') != suite or collection.get('split') != manifest['split'] or
                collection.get('environment_metadata') != settings):
            raise ValueError('incomplete or inconsistent collection plan')
        if 'correction_actor_settings' in collection:
            actor = collection['correction_actor_settings']
            device = collection.get('correction_device')
            if collection.get('correction_checkpoint_sha256'):
                required = {'version': 'planner-correction-actor-v1', 'device': device,
                            'torch_intraop_threads': 2, 'torch_seed': 0,
                            'deterministic_algorithms': True, 'mps_fallback': False}
                if (device not in ('cpu', 'mps') or not isinstance(actor, dict) or
                        any(actor.get(key) != value for key, value in required.items()) or
                        not isinstance(actor.get('torch_version'), str)):
                    raise ValueError('invalid corrective actor provenance')
            elif device is not None or actor is not None:
                raise ValueError('actor provenance supplied without a corrective checkpoint')
            for episode in episodes:
                corrective = episode['collection_mode'] == 'corrective'
                if (episode.get('corrective_actor_device') != (device if corrective else None) or
                        episode.get('corrective_actor_settings') != (actor if corrective else None)):
                    raise ValueError('episode corrective actor provenance differs')
        if collection.get('version') == COLLECTION_VERSION:
            plan = normalize_plan(collection['flight_plan'], manifest['split'], _suite_families(suite))
            if len(plan['episodes']) != len(episodes):
                raise ValueError('episodes differ from explicit collection plan')
            for episode, item in zip(episodes, plan['episodes']):
                if (episode['seed'] != item['seed'] or episode['family'] != item['family'] or
                        episode['scene_id'] != scene_identity(item) or episode['collection_mode'] != item['mode'] or
                        episode.get('flight_plan_item') != item or
                        episode.get('collection_config_hash') != collection['config_hash']):
                    raise ValueError('episodes differ from explicit collection plan')
        else:
            seeds = list(range(collection['start_seed'], collection['start_seed'] + len(episodes)))
            if [episode['seed'] for episode in episodes] != seeds:
                raise ValueError('episodes differ from deterministic collection plan')
    seen = set()
    total = 0
    for episode in episodes:
        identity = scene_identity(episode.get('flight_plan_item', episode))
        if episode['family'] not in _suite_families(suite) or episode.get('scene_id') != identity or identity in seen:
            raise ValueError('invalid or duplicate dataset scene identity')
        seen.add(identity)
        n = episode.get('n')
        if not isinstance(n, int) or n < 1:
            raise ValueError('episode must contain positive observed row count')
        expected = {'frames': (np.uint8, (IMAGE_SIZE, IMAGE_SIZE, 3)),
                    'states': (np.float32, (13,)), 'targets': (np.float32, (3, 3)),
                    'timestamps': (np.float64, ())}
        if 'expert_valid' in episode or 'expert_status' in episode:
            expected.update(expert_valid=(np.bool_, ()), expert_status=(np.uint8, ()))
        elif manifest.get('collection', {}).get('version') == COLLECTION_VERSION:
            raise ValueError('explicit collection lacks expert validity arrays')
        allocated = None
        for key, (dtype, tail) in expected.items():
            array_path = _safe_array_path(path.parent, episode[key])
            values = np.load(array_path, mmap_mode='r', allow_pickle=False)
            if values.dtype != dtype or values.shape[1:] != tail or len(values) < n:
                raise ValueError(f'invalid {key} shape or dtype in {identity}')
            if allocated is not None and allocated != len(values):
                raise ValueError('episode arrays have different allocated lengths')
            allocated = len(values)
            if check_hashes and file_hash(array_path) != episode['hashes'][key]:
                raise ValueError(f'checksum mismatch for {identity}/{key}')
            if key != 'frames' and not np.isfinite(values[:n]).all():
                raise ValueError(f'nonfinite {key}')
            if key == 'timestamps':
                np.testing.assert_allclose(values[:n], np.arange(n)/10., atol=1e-8,
                                           err_msg='planner samples must be timestamp-aligned at 10 Hz')
            if key == 'targets' and (np.abs(values[:n]) > np.array([2., 2., .5])+1e-6).any():
                raise ValueError('waypoint labels exceed contract limits')
        if 'expert_valid' in episode:
            valid = np.load(_safe_array_path(path.parent, episode['expert_valid']), mmap_mode='r')[:n]
            status = np.load(_safe_array_path(path.parent, episode['expert_status']), mmap_mode='r')[:n]
            legend = episode.get('expert_status_legend', {})
            validity = episode.get('expert_status_validity', {})
            if (episode.get('valid_expert_samples') != int(valid.sum()) or
                    episode.get('invalid_expert_samples') != n-int(valid.sum()) or
                    any(str(int(code)) not in legend or type(validity.get(str(int(code)))) is not bool
                        for code in np.unique(status))):
                raise ValueError('invalid expert status provenance')
            expected_valid = np.array([validity[str(int(code))] for code in status], dtype=np.bool_)
            if not np.array_equal(valid, expected_valid):
                raise ValueError('expert validity mask differs from status')
            counts = {legend[str(int(code))]: int((status == code).sum()) for code in np.unique(status)}
            if counts != episode.get('expert_status_counts'):
                raise ValueError('expert status counts differ')
        total += n
    if manifest.get('n') != total:
        raise ValueError('manifest row count mismatch')
    if manifest.get('collection', {}).get('version') == COLLECTION_VERSION:
        for key in ('valid_expert_samples', 'invalid_expert_samples'):
            if manifest.get(key) != sum(episode[key] for episode in episodes):
                raise ValueError('manifest expert validity totals differ')
        if manifest.get('corrective_parent_checkpoint_sha256') != manifest['collection'].get('correction_checkpoint_sha256'):
            raise ValueError('corrective checkpoint lineage differs')
        if 'correction_actor_settings' in manifest['collection']:
            if (manifest.get('corrective_actor_device') != manifest['collection']['correction_device'] or
                    manifest.get('corrective_actor_settings') != manifest['collection']['correction_actor_settings']):
                raise ValueError('manifest corrective actor provenance differs')
    return manifest


class PlannerDataset:
    """Lazy bounded mmap cache; mapped arrays are never copied into RAM in full."""
    def __init__(self, manifest_path, split=None, check_hashes=False, max_cached_shards=32):
        if not isinstance(max_cached_shards, int) or max_cached_shards < 1:
            raise ValueError('max_cached_shards must be positive')
        self.max_cached_shards = max_cached_shards
        self.path = _manifest_path(manifest_path)
        self.manifest = validate_manifest(self.path, check_hashes=check_hashes)
        if split is not None and self.manifest['split'] != split:
            raise ValueError(f"expected split {split!r}, got {self.manifest['split']!r}")
        self.manifest_hash = file_hash(self.path)
        self.scene_ids = {episode['scene_id'] for episode in self.manifest['episodes']}
        self._ends = np.cumsum([episode['n'] for episode in self.manifest['episodes']])
        self._cache = OrderedDict()

    def __len__(self):
        return int(self._ends[-1])

    def __getitem__(self, index):
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        episode_index = int(np.searchsorted(self._ends, index, side='right'))
        row = index - (int(self._ends[episode_index-1]) if episode_index else 0)
        if episode_index not in self._cache:
            episode = self.manifest['episodes'][episode_index]
            self._cache[episode_index] = tuple(np.load(_safe_array_path(self.path.parent, episode[key]),
                mmap_mode='r', allow_pickle=False) for key in ('frames', 'states', 'targets'))
            while len(self._cache) > self.max_cached_shards:
                self._cache.popitem(last=False)
        self._cache.move_to_end(episode_index)
        # Copy only this sample: torch can safely transform it without writing to
        # a read-only memory map or retaining references to closed episode maps.
        return tuple(np.array(values[row], copy=True) for values in self._cache[episode_index])

    def __getstate__(self):
        state = self.__dict__.copy()
        state['_cache'] = OrderedDict()
        return state

    def batch(self, indices):
        indices = np.asarray(list(indices), dtype=np.int64)
        if indices.ndim != 1 or not len(indices):
            raise ValueError('batch requires nonempty one-dimensional indices')
        return tuple(np.stack(values) for values in zip(*(self[int(index)] for index in indices)))


def estimate_resident_bytes(manifest_or_path):
    """Exact payload bytes for valid rows only; no timestamps or float RGB copy."""
    manifest = manifest_or_path if isinstance(manifest_or_path, dict) else validate_manifest(manifest_or_path, check_hashes=False)
    return sum(int(episode['n']) for episode in manifest['episodes']) * (IMAGE_SIZE * IMAGE_SIZE * 3 + 13 * 4 + 9 * 4)


class ResidentPlannerDataset(PlannerDataset):
    """Single compact allocation per column; only selected batches are copied.

    Callers loading multiple splits must guard the sum of their estimates before
    constructing any split. ``max_ram_bytes`` guards this individual allocation.
    """
    def __init__(self, manifest_path, split=None, check_hashes=False, max_ram_bytes=None,
                 progress_callback=None):
        super().__init__(manifest_path, split=split, check_hashes=check_hashes)
        self.resident_bytes = estimate_resident_bytes(self.manifest)
        if max_ram_bytes is not None and self.resident_bytes > max_ram_bytes:
            raise MemoryError(f'dataset needs {self.resident_bytes} bytes; budget is {max_ram_bytes}')
        specifications = (('frames', np.uint8, (IMAGE_SIZE, IMAGE_SIZE, 3)),
                          ('states', np.float32, (13,)), ('targets', np.float32, (3, 3)))
        self._resident = tuple(np.empty((len(self), *shape), dtype=dtype) for _, dtype, shape in specifications)
        offset = 0
        for episode in self.manifest['episodes']:
            end = offset + episode['n']
            for destination, (key, _, _) in zip(self._resident, specifications):
                source = np.load(_safe_array_path(self.path.parent, episode[key]), mmap_mode='r', allow_pickle=False)
                destination[offset:end] = source[:episode['n']]
                del source
            offset = end
            if progress_callback:
                progress_callback({'loaded_rows': offset, 'total_rows': len(self),
                                   'resident_bytes': self.resident_bytes})

    def __getitem__(self, index):
        if not -len(self) <= index < len(self):
            raise IndexError(index)
        return tuple(np.array(values[index], copy=True) for values in self._resident)

    def batch(self, indices):
        indices = np.asarray(list(indices), dtype=np.int64)
        if indices.ndim != 1 or not len(indices) or (indices < 0).any() or (indices >= len(self)).any():
            raise IndexError('batch indices outside dataset')
        return tuple(values[indices] for values in self._resident)


class CompressedResidentPlannerDataset(PlannerDataset):
    """Lossless zlib RGB held entirely in RAM, decoded only for selected batches.

    Unlike raw residency, the exact footprint is known only as frames compress.
    The incremental guard counts Python bytes/list overhead as well as payloads.
    No image is recompressed lossily and no float image dataset is constructed.
    """
    def __init__(self, manifest_path, split=None, check_hashes=False, max_ram_bytes=None,
                 progress_callback=None):
        super().__init__(manifest_path, split=split, check_hashes=check_hashes)
        baseline = sys.getsizeof([]) + len(self) * (np.dtype(np.intp).itemsize + 13 * 4 + 9 * 4)
        if max_ram_bytes is not None and baseline > max_ram_bytes:
            raise MemoryError(f'compressed metadata alone needs {baseline} bytes; budget is {max_ram_bytes}')
        self._blobs = [None] * len(self)
        self._states = np.empty((len(self), 13), dtype=np.float32)
        self._targets = np.empty((len(self), 3, 3), dtype=np.float32)
        self.resident_bytes = sys.getsizeof(self._blobs) + self._states.nbytes + self._targets.nbytes
        def guard():
            if max_ram_bytes is not None and self.resident_bytes > max_ram_bytes:
                raise MemoryError(f'compressed dataset exceeds budget {max_ram_bytes}: {self.resident_bytes}')
        guard()
        offset, last_report = 0, time.monotonic()
        for episode in self.manifest['episodes']:
            n = episode['n']
            for key, destination in (('states', self._states), ('targets', self._targets)):
                source = np.load(_safe_array_path(self.path.parent, episode[key]), mmap_mode='r', allow_pickle=False)
                destination[offset:offset+n] = source[:n]
                del source
            source = np.load(_safe_array_path(self.path.parent, episode['frames']), mmap_mode='r', allow_pickle=False)
            for row in range(n):
                blob = zlib.compress(source[row].tobytes(), level=1)
                self.resident_bytes += sys.getsizeof(blob)
                guard()
                self._blobs[offset+row] = blob
                if progress_callback and time.monotonic()-last_report >= 1:
                    progress_callback({'loaded_rows': offset+row+1, 'total_rows': len(self),
                                       'resident_bytes': self.resident_bytes})
                    last_report = time.monotonic()
            del source
            offset += n
            if progress_callback:
                progress_callback({'loaded_rows': offset, 'total_rows': len(self),
                                   'resident_bytes': self.resident_bytes})

    def __getitem__(self, index):
        if not -len(self) <= index < len(self):
            raise IndexError(index)
        frame = np.frombuffer(zlib.decompress(self._blobs[index]), dtype=np.uint8).reshape(IMAGE_SIZE, IMAGE_SIZE, 3).copy()
        return frame, self._states[index].copy(), self._targets[index].copy()

    def batch(self, indices):
        indices = np.asarray(list(indices), dtype=np.int64)
        if indices.ndim != 1 or not len(indices) or (indices < 0).any() or (indices >= len(self)).any():
            raise IndexError('batch indices outside dataset')
        frames = np.empty((len(indices), IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.uint8)
        for row, index in enumerate(indices):
            frames[row] = np.frombuffer(zlib.decompress(self._blobs[int(index)]), dtype=np.uint8).reshape(IMAGE_SIZE, IMAGE_SIZE, 3)
        return frames, self._states[indices], self._targets[indices]


def _source_git():
    result = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=Path(__file__).parent,
                            capture_output=True, text=True, check=False)
    return result.stdout.strip() if result.returncode == 0 else None


def _collect_legacy(output, split='train', start_seed=0, episodes=18,
                    max_steps=4800, max_seconds=60., environment='mixed',
                    control_noise=.025):
    """Collect physical expert rollouts; failures remain explicit in manifest.

    Noise perturbs applied velocities, not expert labels. This supplies modest
    corrective states without allowing privileged geometry into the tracker.
    ``max_seconds`` is a simulated episode limit, never a training duration.
    """
    output = Path(output)
    if output.exists():
        raise FileExistsError(f'Choose a new dataset directory: {output}')
    if split not in ('train', 'validation', 'test') or episodes < 1 or max_steps < 1:
        raise ValueError('invalid split, episode count, or step count')
    if not math.isfinite(max_seconds) or max_seconds <= 0 or not 0 <= control_noise <= .08:
        raise ValueError('positive finite max_seconds and noise in 0..08 required')
    environment_family(environment, start_seed)
    if environment == 'wall':
        raise ValueError('planner contract supports outdoor scenes only')
    limit = min(max_steps, max(1, int(max_seconds*TRACKER_HZ)))
    allocated = (limit-1)//PLAN_INTERVAL+1
    output.mkdir(parents=True)
    manifest = {'schema_version': SCHEMA_VERSION, 'contract': CONTRACT, 'split': split,
                'source_git': _source_git(), 'created_utc': datetime.now(timezone.utc).isoformat(),
                'contract_hash': CONTRACT_HASH,
                'source_hashes': {name: file_hash(Path(__file__).parent/name) for name in
                                  ('planner_sim.py', 'planner_data.py', 'scenes.py', 'outdoor_env.py', 'sim.py')},
                'environment_metadata': PLANNER_SETTINGS, 'environment': environment,
                'control_noise_mps_std': control_noise, 'max_steps': limit,
                'label_source': 'privileged segment-checked route; mathematical tracker; real PyBullet/PID',
                'episodes': [], 'n': 0}
    path = output/'manifest.json'
    for seed in range(start_seed, start_seed+episodes):
        family = environment_family(environment, seed)
        directory = output/f'{family}-{seed}'
        directory.mkdir()
        maps = {'frames': np.lib.format.open_memmap(directory/'frames.npy', mode='w+', dtype=np.uint8,
                    shape=(allocated, IMAGE_SIZE, IMAGE_SIZE, 3)),
                'states': np.lib.format.open_memmap(directory/'states.npy', mode='w+', dtype=np.float32,
                    shape=(allocated, 13)),
                'targets': np.lib.format.open_memmap(directory/'targets.npy', mode='w+', dtype=np.float32,
                    shape=(allocated, 3, 3)),
                'timestamps': np.lib.format.open_memmap(directory/'timestamps.npy', mode='w+', dtype=np.float64,
                    shape=(allocated,))}
        n, brake_samples, tracker, rng = 0, 0, WaypointTracker(), np.random.default_rng(seed+73091)
        with PlannerEnv(family=family, max_steps=limit) as env:
            obs = env.reset(seed)
            while True:
                if obs['planner_due']:
                    labels = expert_waypoints(env)
                    brake_samples += int(np.max(np.abs(labels[:, :2])) < 1e-8)
                    maps['frames'][n], maps['states'][n] = obs['frame'], obs['state']
                    maps['targets'][n], maps['timestamps'][n] = labels, obs['timestamp']
                    n += 1
                    tracker.set_plan(labels, obs['state'])
                action = tracker.action(obs['state'])
                if control_noise:
                    action[:3] += rng.normal(0., control_noise, 3)
                obs, _, terminated, truncated, info = env.step(action)
                if terminated or truncated:
                    break
        for values in maps.values():
            values.flush()
        episode = {'seed': seed, 'family': family, 'scene_id': f'{family}:{seed}', 'n': n,
                   'teacher_brake_samples': brake_samples,
                   **{key: str((directory/f'{key}.npy').relative_to(output)) for key in maps},
                   'hashes': {key: file_hash(directory/f'{key}.npy') for key in maps},
                   'outcome': info}
        manifest['episodes'].append(episode)
        manifest['n'] += n
        temporary = path.with_suffix('.json.tmp')
        temporary.write_text(json.dumps(manifest, indent=2)+'\n')
        temporary.replace(path)
        print(json.dumps({'dataset': str(output), 'seed': seed, 'family': family, 'samples': n, **info}), flush=True)
        del maps
    return path


def _atomic_json(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('w') as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def _collection_sources():
    names = ('planner_sim.py', 'planner_data.py', 'collection_plan.py', 'scene_suite.py', 'scenes.py',
             'outdoor_env.py', 'sim.py', 'planner_model.py')
    return {name: file_hash(Path(__file__).parent/name) for name in names
            if (Path(__file__).parent/name).exists()}


_CORRECTION_MODEL = None
_CORRECTION_PATH = None


def _validate_correction_device(device):
    if device not in ('cpu', 'mps'):
        raise ValueError('correction_device must be cpu or mps')
    if device == 'mps':
        if os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK') == '1':
            raise ValueError('Disable PYTORCH_ENABLE_MPS_FALLBACK for MPS corrective collection')
        import torch
        if not torch.backends.mps.is_available():
            raise RuntimeError('MPS corrective actor requested but unavailable; no device fallback is allowed')


def _correction_actor_settings(device):
    """Match planner_evaluate's batch-one inference setup explicitly."""
    _validate_correction_device(device)
    import torch
    return {'version': 'planner-correction-actor-v1', 'device': device,
            'torch_intraop_threads': 2, 'torch_seed': 0,
            'deterministic_algorithms': True, 'mps_fallback': False,
            'torch_version': str(torch.__version__)}


def _correction_predict(checkpoint, frame, state, expected_hash=None, device='cpu'):
    # Actor inference creates corrective simulator states; training is separate.
    global _CORRECTION_MODEL, _CORRECTION_PATH
    _validate_correction_device(device)
    import torch
    from .planner_model import MobileNetWaypointPlanner, load_planner_state
    cache_key = (checkpoint, expected_hash, device)
    if _CORRECTION_PATH != cache_key:
        if expected_hash is not None and file_hash(checkpoint) != expected_hash:
            raise ValueError('correction checkpoint changed during collection')
        torch.set_num_threads(2)
        torch.manual_seed(0)
        torch.use_deterministic_algorithms(True)
        saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
        model = MobileNetWaypointPlanner(pretrained=False,
            fine_tune_blocks=saved.get('config', {}).get('fine_tune_blocks', 3)).to(device)
        load_planner_state(model, saved)
        model.eval()
        _CORRECTION_MODEL, _CORRECTION_PATH = model, cache_key
    with torch.inference_mode():
        result = _CORRECTION_MODEL(torch.from_numpy(frame.copy())[None].to(device),
                                   torch.from_numpy(state.copy())[None].to(device))[0].cpu().numpy()
    if result.shape != (3, 3) or not np.isfinite(result).all():
        raise ValueError('correction policy returned invalid waypoints')
    return result


def _collect_episode(job):
    """The episode lock survives parent death while its worker is still alive."""
    import fcntl
    output, config, item = Path(job['output']), job['config'], job['item']
    with (output/f".episode-{item['family']}-{item['seed']}.lock").open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        # A surviving worker from a killed coordinator may have committed this
        # episode while a new coordinator waited. Reuse only verified results.
        record = _resume_episode(output, config, item)
        if record is not None:
            return record
        if _collection_sources() != config['source_hashes']:
            raise ValueError('collection source changed after plan creation')
        return _collect_episode_unlocked(job)


def _collect_episode_unlocked(job):
    output, config, item = Path(job['output']), job['config'], job['item']
    seed, family = item['seed'], item['family']
    final = output/f'{family}-{seed}'
    partial = output/f'.{family}-{seed}.partial'
    if final.exists():
        raise FileExistsError(f'committed episode already exists: {final}')
    if partial.exists():
        shutil.rmtree(partial)
    partial.mkdir()
    limit = config['max_steps']
    allocated = (limit-1)//PLAN_INTERVAL+1
    specifications = {'frames': (np.uint8, (IMAGE_SIZE, IMAGE_SIZE, 3)),
                      'states': (np.float32, (13,)), 'targets': (np.float32, (3, 3)),
                      'timestamps': (np.float64, ())}
    maps = {key: np.lib.format.open_memmap(partial/f'{key}.npy', mode='w+', dtype=dtype,
            shape=(allocated, *shape)) for key, (dtype, shape) in specifications.items()}
    tracked_validity = config['version'] == COLLECTION_VERSION
    if tracked_validity:
        for key, dtype in (('expert_valid', np.bool_), ('expert_status', np.uint8)):
            specifications[key] = (dtype, ())
            maps[key] = np.lib.format.open_memmap(partial/f'{key}.npy', mode='w+', dtype=dtype, shape=(allocated,))
    status_codes, status_counts, status_validity, valid_samples = {}, {}, {}, 0
    n, brake_samples, student_samples = 0, 0, 0
    tracker, rng = WaypointTracker(), np.random.default_rng(seed+73091)
    env_options = {'family': family, 'max_steps': limit, 'suite': config['suite']}
    if item.get('scene_perturbation'):
        env_options['scene_perturbation'] = item['scene_perturbation']
    with PlannerEnv(**env_options) as env:
        obs = env.reset(seed)
        while True:
            if obs['planner_due']:
                if tracked_validity:
                    from .planner_sim import expert_waypoints_with_status
                    labels, status = expert_waypoints_with_status(env)
                    labels = validate_expert_status(labels, status)
                    reason = status['reason']
                    if reason not in status_codes:
                        if len(status_codes) >= 256:
                            raise ValueError('too many expert status reasons')
                        status_codes[reason] = len(status_codes)
                        status_validity[str(status_codes[reason])] = status['valid']
                    elif status_validity[str(status_codes[reason])] != status['valid']:
                        raise ValueError('expert reason has inconsistent validity')
                    maps['expert_valid'][n] = status['valid']
                    maps['expert_status'][n] = status_codes[reason]
                    status_counts[reason] = status_counts.get(reason, 0) + 1
                    valid_samples += int(status['valid'])
                else:
                    labels = expert_waypoints(env)
                brake_samples += int(np.max(np.abs(labels[:, :2])) < 1e-8)
                maps['frames'][n], maps['states'][n] = obs['frame'], obs['state']
                maps['targets'][n], maps['timestamps'][n] = labels, obs['timestamp']
                n += 1
                plan = labels
                # Draw behavior only after recording the current observation and
                # its teacher label. No post-action state enters that sample.
                if item['mode'] == 'corrective' and rng.random() >= item.get('teacher_probability', config['teacher_probability']):
                    plan = _correction_predict(config['correction_checkpoint'], obs['frame'], obs['state'],
                                               config['correction_checkpoint_sha256'],
                                               device=config.get('correction_device', 'cpu'))
                    student_samples += 1
                tracker.set_plan(plan, obs['state'])
            action = tracker.action(obs['state'])
            if config['control_noise_mps_std']:
                action[:3] += rng.normal(0., config['control_noise_mps_std'], 3)
            obs, _, terminated, truncated, info = env.step(action)
            if terminated or truncated:
                break
    for values in maps.values():
        values.flush()
    del values, maps
    # fsync data before publishing the episode completion record/directory.
    for key in specifications:
        with (partial/f'{key}.npy').open('rb') as stream:
            os.fsync(stream.fileno())
    episode = {'seed': seed, 'family': family, 'scene_id': scene_identity(item), 'n': n,
               'collection_mode': item['mode'], 'teacher_brake_samples': brake_samples,
               'student_plan_samples': student_samples, 'teacher_plan_samples': n-student_samples,
               'label_source': 'privileged_teacher_at_current_observation',
               'outcome': info,
               **{key: f'{final.name}/{key}.npy' for key in specifications},
               'hashes': {key: file_hash(partial/f'{key}.npy') for key in specifications},
               'collection_config_hash': config['config_hash']}
    if tracked_validity:
        episode.update(flight_plan_item=item, valid_expert_samples=valid_samples,
                       invalid_expert_samples=n-valid_samples,
                       expert_status_legend={str(code): reason for reason, code in status_codes.items()},
                       expert_status_validity=status_validity,
                       expert_status_counts=status_counts)
    if 'correction_actor_settings' in config:
        episode['corrective_actor_device'] = config['correction_device'] if item['mode'] == 'corrective' else None
        episode['corrective_actor_settings'] = config['correction_actor_settings'] if item['mode'] == 'corrective' else None
    _atomic_json(partial/'episode.json', episode)
    partial.rename(final)
    return episode


def _resume_episode(output, config, item):
    directory = output/f"{item['family']}-{item['seed']}"
    if not directory.exists():
        return None
    record = json.loads((directory/'episode.json').read_text())
    for key in ('seed', 'family'):
        if record.get(key) != item[key]:
            raise ValueError('resume episode identity differs')
    if record.get('collection_mode') != item['mode'] or record.get('collection_config_hash') != config['config_hash']:
        raise ValueError('resume episode provenance differs')
    if 'correction_actor_settings' in config:
        corrective = item['mode'] == 'corrective'
        if (record.get('corrective_actor_device') != (config['correction_device'] if corrective else None) or
                record.get('corrective_actor_settings') != (config['correction_actor_settings'] if corrective else None)):
            raise ValueError('resume actor provenance differs')
    if not isinstance(record.get('n'), int) or record['n'] < 1:
        raise ValueError('resume episode has invalid row count')
    keys = ['frames', 'states', 'targets', 'timestamps']
    if config.get('version') == COLLECTION_VERSION:
        if record.get('flight_plan_item') != item or record.get('scene_id') != scene_identity(item):
            raise ValueError('resume flight plan differs')
        keys += ['expert_valid', 'expert_status']
    for key in keys:
        if record[key] != f'{directory.name}/{key}.npy':
            raise ValueError('resume episode path differs')
        if file_hash(directory/f'{key}.npy') != record['hashes'][key]:
            raise ValueError('resume episode checksum mismatch')
    return record


def collect_dataset(output, split='train', start_seed=0, episodes=18,
                    max_steps=4800, max_seconds=60., environment='mixed',
                    control_noise=.025, suite='outdoor-v1', workers=1, resume=False,
                    corrective_episodes=0, correction_checkpoint=None, teacher_probability=.75,
                    flight_plan=None, disjoint_from=(), correction_device='cpu',
                    max_new_episodes=None):
    """Collect an immutable plan with per-episode commits and deterministic order.

    New-suite collection may resume completed episodes only when configuration,
    sources, checkpoint and hashes match. Incomplete episodes restart from their
    original seed. Failures remain labeled outcomes, never silently discarded.
    """
    if correction_device not in ('cpu', 'mps'):
        raise ValueError('correction_device must be cpu or mps')
    if max_new_episodes is not None and (type(max_new_episodes) is not int or max_new_episodes < 1):
        raise ValueError('max_new_episodes must be a positive integer')
    if correction_device != 'cpu' and not correction_checkpoint:
        raise ValueError('correction device requires a corrective checkpoint')
    if suite == 'outdoor-v1':
        if workers != 1 or resume or corrective_episodes or correction_checkpoint or flight_plan or max_new_episodes is not None:
            raise ValueError('parallel/resumable/corrective collection requires a new suite')
        return _collect_legacy(output, split, start_seed, episodes, max_steps,
                               max_seconds, environment, control_noise)
    from .scene_suite import scene_family
    settings, families = _suite_settings(suite), _suite_families(suite)
    if split not in ('train', 'validation', 'test') or episodes < 1 or max_steps < 1:
        raise ValueError('invalid split or episode limits')
    if not isinstance(workers, int) or not 1 <= workers <= 8:
        raise ValueError('workers must be an integer from 1 to 8')
    if not math.isfinite(max_seconds) or max_seconds <= 0 or not 0 <= control_noise <= .08:
        raise ValueError('invalid duration or control noise')
    if not 0 <= corrective_episodes <= episodes or not 0 <= teacher_probability <= 1:
        raise ValueError('invalid corrective count or teacher probability')
    explicit = normalize_plan(flight_plan, split, families) if flight_plan is not None else None
    if explicit is not None:
        episodes = len(explicit['episodes'])
        corrective_episodes = sum(item['mode'] == 'corrective' for item in explicit['episodes'])
    if corrective_episodes and (split != 'train' or not correction_checkpoint):
        raise ValueError('corrective rollouts require a training split and checkpoint')
    if correction_checkpoint and not corrective_episodes:
        raise ValueError('checkpoint supplied without corrective rollouts')
    lower = {'train': 100000, 'validation': 200000, 'test': 300000}[split]
    if explicit is None and (start_seed < lower or start_seed+episodes > lower+100000):
        raise ValueError(f'{split} seeds must stay in [{lower}, {lower+100000})')
    if explicit is None and environment == 'mixed' and (episodes % len(families) or corrective_episodes % len(families)):
        raise ValueError('mixed suite requires balanced whole rounds of families')
    limit = min(max_steps, max(1, int(max_seconds*TRACKER_HZ)))
    checkpoint = str(Path(correction_checkpoint).resolve()) if correction_checkpoint else None
    config = {'version': 'planner-collection-v2', 'suite': suite, 'split': split,
              'start_seed': start_seed, 'episodes': episodes, 'environment': environment,
              'max_steps': limit, 'control_noise_mps_std': control_noise,
              'corrective_episodes': corrective_episodes, 'teacher_probability': teacher_probability,
              'correction_checkpoint': checkpoint,
              'correction_checkpoint_sha256': file_hash(checkpoint) if checkpoint else None,
              'source_hashes': _collection_sources(), 'source_git': _source_git(),
              'environment_metadata': settings}
    config.update(correction_device=correction_device if checkpoint else None,
                  correction_actor_settings=_correction_actor_settings(correction_device) if checkpoint else None)
    if explicit is not None:
        from .scene_suite import scene_perturbation_settings
        config.update(version=COLLECTION_VERSION, flight_plan=explicit, start_seed=None,
                      environment='explicit_plan',
                      scene_perturbation_settings={name: scene_perturbation_settings(name)
                          for name in sorted({row['scene_perturbation'] for row in explicit['episodes']
                                              if row['scene_perturbation']})})
    plan = [{'seed': seed, 'family': scene_family(suite, environment, seed),
             'mode': 'expert' if index < episodes-corrective_episodes else 'corrective'}
            for index, seed in enumerate(range(start_seed, start_seed+episodes))]
    if explicit is not None:
        plan = explicit['episodes']
    reserved = []
    for source in disjoint_from:
        manifest_path = _manifest_path(source)
        reserved_manifest = validate_manifest(manifest_path, check_hashes=False)
        if {item['seed'] for item in plan} & {row['seed'] for row in reserved_manifest['episodes']}:
            raise ValueError('collection plan overlaps reserved dataset seeds')
        reserved.append({'manifest': str(manifest_path.resolve()), 'sha256': file_hash(manifest_path)})
    if reserved:
        config['disjoint_from'] = reserved
    config['config_hash'] = _settings_hash(config)
    output = Path(output)
    if output.exists() and not resume:
        raise FileExistsError(f'Choose a new dataset directory or explicit resume: {output}')
    if resume and not output.exists():
        raise FileNotFoundError('cannot resume missing dataset directory')
    output.mkdir(parents=True, exist_ok=True)
    # flock releases automatically on interruption; a second collector cannot
    # overwrite completed shards or partial work from the first collector.
    import fcntl
    with (output/'.collection.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        config_path = output/'collection.json'
        if resume:
            if json.loads(config_path.read_text()) != config:
                raise ValueError('resume collection configuration/source/checkpoint mismatch')
            if explicit is not None:
                plan_path = output/'flight-plan.json'
                if plan_path.exists() and json.loads(plan_path.read_text()) != explicit:
                    raise ValueError('resume flight plan file differs from collection configuration')
                if not plan_path.exists():
                    _atomic_json(plan_path, explicit)
        else:
            _atomic_json(config_path, config)
            if explicit is not None:
                _atomic_json(output/'flight-plan.json', explicit)
        completed = {}
        jobs = []
        for item in plan:
            record = _resume_episode(output, config, item)
            if record is None:
                jobs.append({'output': str(output), 'config': config, 'item': item})
            else:
                completed[item['seed']] = record
        # This is a coordinator work budget, never part of immutable dataset
        # identity. Verify every committed episode before limiting pending work.
        if max_new_episodes is not None:
            jobs = jobs[:max_new_episodes]
        def save_manifest():
            ordered = [completed[item['seed']] for item in plan if item['seed'] in completed]
            manifest = {'schema_version': SCHEMA_VERSION, 'contract': CONTRACT,
                'suite': suite, 'split': split, 'status': 'complete' if len(ordered) == episodes else 'collecting',
                'contract_hash': _settings_hash(settings), 'environment_metadata': settings,
                'source_git': config['source_git'], 'source_hashes': config['source_hashes'],
                'collection_config_hash': config['config_hash'], 'collection': config,
                'environment': config['environment'], 'requested_episodes': episodes, 'episodes': ordered,
                'n': sum(record['n'] for record in ordered),
                'failed_episodes': sum(not record['outcome'].get('success', False) for record in ordered)}
            if explicit is not None:
                manifest.update(corrective_parent_checkpoint_sha256=config['correction_checkpoint_sha256'],
                                corrective_actor_device=config['correction_device'],
                                corrective_actor_settings=config['correction_actor_settings'],
                                expert_validity_policy='mask_invalid_expert_rows_v1',
                                valid_expert_samples=sum(record['valid_expert_samples'] for record in ordered),
                                invalid_expert_samples=sum(record['invalid_expert_samples'] for record in ordered))
            _atomic_json(output/'manifest.json', manifest)
        save_manifest()
        if workers == 1:
            results = map(_collect_episode, jobs)
            for record in results:
                completed[record['seed']] = record
                save_manifest()
                print(json.dumps({'seed': record['seed'], 'family': record['family'], 'n': record['n'],
                                  'mode': record['collection_mode'], 'outcome': record['outcome']}), flush=True)
        else:
            with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn')) as pool:
                # map preserves deterministic plan order; workers publish durable
                # episode records independently even if an earlier worker fails.
                for record in pool.map(_collect_episode, jobs, chunksize=1):
                    completed[record['seed']] = record
                    save_manifest()
                    print(json.dumps({'seed': record['seed'], 'family': record['family'], 'n': record['n'],
                                      'mode': record['collection_mode'], 'outcome': record['outcome']}), flush=True)
        if len(completed) == episodes:
            validate_manifest(output/'manifest.json', check_hashes=False)
    return output/'manifest.json'


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--split', choices=('train', 'validation', 'test'), default='train')
    parser.add_argument('--start-seed', type=int, default=0)
    parser.add_argument('--episodes', type=int, default=18)
    parser.add_argument('--max-steps', type=int, default=4800)
    parser.add_argument('--max-seconds', type=float, default=60.)
    parser.add_argument('--environment', default='mixed')
    parser.add_argument('--control-noise', type=float, default=.025)
    parser.add_argument('--suite', default='outdoor-v1')
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--corrective-episodes', type=int, default=0)
    parser.add_argument('--correction-checkpoint', type=Path)
    parser.add_argument('--correction-device', choices=('cpu', 'mps'), default='cpu')
    parser.add_argument('--max-new-episodes', type=int,
                        help='Runtime-only cap on pending flights; resume preserves the full original plan')
    parser.add_argument('--teacher-probability', type=float, default=.75)
    parser.add_argument('--flight-plan', type=Path)
    parser.add_argument('--disjoint-from', type=Path, action='append', default=[])
    args = parser.parse_args(argv)
    path = collect_dataset(**vars(args))
    print(json.dumps({'manifest': str(path), 'sha256': file_hash(path)}))


if __name__ == '__main__':
    main()
