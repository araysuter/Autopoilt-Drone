"""Bounded CPU episode cache and ordered asynchronous batch prefetch.

Only the caller's already-validated train/validation records may enter. This
cache stores final policy tensors; decoding may transiently allocate additional
memory, and batches held by the consumer are outside the cache budget.
"""
from collections import OrderedDict, deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock

import numpy as np
import torch

from . import dense_stella, simulator_goal_history, simulator_goal_velocity


def episode_bytes(episode):
    return sum(v.nbytes if isinstance(v, np.ndarray) else v.numel() * v.element_size()
               for v in episode.values())


def _pack(episode):
    maps = episode['maps']
    packed = episode.copy()
    packed['maps'] = np.packbits(maps.numpy().reshape(-1), bitorder='little')
    return packed, tuple(maps.shape)


def _unpack(entry):
    packed, shape = entry
    episode = packed.copy()
    bits = np.unpackbits(packed['maps'], count=int(np.prod(shape)), bitorder='little')
    episode['maps'] = torch.from_numpy(bits.reshape(shape))
    return episode


def _inputs(record):
    from .real_slam_data import GROUND_GOAL_DATA_CONTRACT, LIVE_GOAL_DATA_CONTRACT

    if 'dense_maps_path' in record:
        if record.get('dataset_contract') not in (dense_stella.DATA_CONTRACT, dense_stella.HISTORY_DATA_CONTRACT):
            raise ValueError('Dense maps require their dedicated episode contract')
        return ((record['path'], record['signature']), (record['dense_maps_path'], record['dense_maps_signature']))
    if record.get('dataset_contract') in (LIVE_GOAL_DATA_CONTRACT, GROUND_GOAL_DATA_CONTRACT):
        return ((record['path'], record['signature']), (record['qa_path'], record['qa_signature']))
    return ((record['path'], record['signature']),)


def _identity(record):
    return (_inputs(record), record.get('dataset_contract'), record.get('camera_pitch_deg'),
            record.get('ground_camera_json'), record.get('_prepared_ground_goal_state'), record.get('gps_features'),
            record.get('velocity_features'))


class EpisodeCache:
    def __init__(self, records, *, map_size, budget_bytes, loader=None, signature=None):
        if map_size not in (96, 224) or type(budget_bytes) is not int or budget_bytes < 0:
            raise ValueError('Invalid map size or cache budget')
        if loader is None or signature is None:
            from .real_slam_data import load_episode, signature as file_signature
            loader = loader or load_episode
            signature = signature or file_signature
        self.loader, self.signature, self.map_size = loader, signature, map_size
        self.budget_bytes = budget_bytes
        self._records = {}
        self._admitted = set()
        reserved = 0
        for record in records:
            key = str(Path(record['path']).resolve())
            if key in self._records:
                raise ValueError('Duplicate cache record')
            self._records[key] = _identity(record)
            n = record['n']
            if type(n) is not int or n < 1:
                raise ValueError('Invalid flight length')
            width = 15 if record.get('dataset_contract') in (simulator_goal_velocity.DATA_CONTRACT, dense_stella.DATA_CONTRACT) else 13
            if record.get('dataset_contract') in (simulator_goal_history.DATA_CONTRACT, dense_stella.HISTORY_DATA_CONTRACT):
                width = 19
            estimate = n * (224 * 224 * 3 + width * 4 + 3 * 4) + (n * 3 * map_size * map_size + 7) // 8
            if reserved + estimate <= budget_bytes:
                self._admitted.add(key)
                reserved += estimate
        self._entries = OrderedDict()
        self._bytes = 0
        self._lock = Lock()

    @property
    def cached_bytes(self):
        with self._lock:
            return self._bytes

    def get(self, record):
        key = str(Path(record['path']).resolve())
        identity = _identity(record)
        if self._records.get(key) != identity:
            raise ValueError('Record is outside the validated cache set')
        for path, expected in identity[0]:
            if self.signature(path) != expected:
                raise ValueError(f'Flight input changed after validation: {path}')
        with self._lock:
            entry = self._entries.get(key)
            if entry is not None:
                self._entries.move_to_end(key)
        if entry is not None:
            return _unpack(entry[0])
        episode = self.loader(record, map_size=self.map_size)
        if key not in self._admitted:
            return episode
        packed = _pack(episode)
        size = episode_bytes(packed[0])
        with self._lock:
            existing = self._entries.get(key)
            if existing is not None:
                self._entries.move_to_end(key)
            elif key in self._admitted and size <= self.budget_bytes:
                if self._bytes + size <= self.budget_bytes:
                    self._entries[key] = (packed, size)
                    self._bytes += size
        return _unpack(existing[0]) if existing is not None else episode

    def iter_batches(self, batches, *, workers=2, max_pending=2):
        """Yield original batch order; at most max_pending batches are loading/ready.

        Budget covers retained cache only. Bound consumer batches, pending batch
        bytes, and one decode workspace per worker separately when choosing it.
        Caller must not mutate returned tensors in place.
        """
        if type(workers) is not int or type(max_pending) is not int or not 1 <= workers <= max_pending <= 8:
            raise ValueError('Require 1 <= workers <= max_pending <= 8')
        source = iter(batches)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            pending = deque()
            def submit():
                try:
                    batch = next(source)
                except StopIteration:
                    return False
                pending.append(pool.submit(lambda records: [self.get(record) for record in records], batch))
                return True
            while len(pending) < max_pending and submit():
                pass
            while pending:
                future = pending.popleft()
                episodes = future.result()
                yield episodes
                submit()
