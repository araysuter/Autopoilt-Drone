"""Bounded-RAM, episode-sharded 10 Hz visual planner demonstrations.

Each RGB frame is written exactly once to a .npy memory map. Episodes reserve
their maximum rows and declare ``n`` valid rows; unused rows never enter training.
Dataset items are raw numpy arrays so callers own tensor conversion and batching.
"""
from __future__ import annotations

import argparse
from collections import OrderedDict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import subprocess
import numpy as np

from .environments import OUTDOOR_FAMILIES, environment_family
from .planner_sim import (CONTRACT, IMAGE_SIZE, PLANNER_SETTINGS, PLAN_INTERVAL,
                          TRACKER_HZ, PlannerEnv, WaypointTracker, expert_waypoints)

SCHEMA_VERSION = 'planner-dataset-v1'
CONTRACT_HASH = hashlib.sha256(json.dumps(PLANNER_SETTINGS, sort_keys=True,
                                        separators=(',', ':')).encode()).hexdigest()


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
    if manifest.get('environment_metadata') != PLANNER_SETTINGS:
        raise ValueError('incompatible planner renderer/dynamics metadata')
    if manifest.get('contract_hash') != CONTRACT_HASH:
        raise ValueError('incompatible planner contract hash')
    if manifest.get('split') not in ('train', 'validation', 'test'):
        raise ValueError('invalid dataset split')
    episodes = manifest.get('episodes', [])
    if not episodes:
        raise ValueError('dataset has no episodes')
    seen = set()
    total = 0
    for episode in episodes:
        identity = f"{episode['family']}:{episode['seed']}"
        if episode['family'] not in OUTDOOR_FAMILIES or episode.get('scene_id') != identity or identity in seen:
            raise ValueError('invalid or duplicate dataset scene identity')
        seen.add(identity)
        n = episode.get('n')
        if not isinstance(n, int) or n < 1:
            raise ValueError('episode must contain positive valid row count')
        expected = {'frames': (np.uint8, (IMAGE_SIZE, IMAGE_SIZE, 3)),
                    'states': (np.float32, (13,)), 'targets': (np.float32, (3, 3)),
                    'timestamps': (np.float64, ())}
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
        total += n
    if manifest.get('n') != total:
        raise ValueError('manifest row count mismatch')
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


def _source_git():
    result = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=Path(__file__).parent,
                            capture_output=True, text=True, check=False)
    return result.stdout.strip() if result.returncode == 0 else None


def collect_dataset(output, split='train', start_seed=0, episodes=18,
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


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--split', choices=('train', 'validation', 'test'), default='train')
    parser.add_argument('--start-seed', type=int, default=0)
    parser.add_argument('--episodes', type=int, default=18)
    parser.add_argument('--max-steps', type=int, default=4800)
    parser.add_argument('--max-seconds', type=float, default=60.)
    parser.add_argument('--environment', choices=(*OUTDOOR_FAMILIES, 'mixed'), default='mixed')
    parser.add_argument('--control-noise', type=float, default=.025)
    args = parser.parse_args(argv)
    path = collect_dataset(**vars(args))
    print(json.dumps({'manifest': str(path), 'sha256': file_hash(path)}))


if __name__ == '__main__':
    main()
