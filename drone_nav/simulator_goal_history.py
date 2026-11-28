"""Causal backward differences from five control intervals of simulator GPS."""
from collections import deque
from hashlib import sha256
from pathlib import Path

import numpy as np

DATA_CONTRACT = 'catalog-stella-goalhold-sim-gps-goal-history-v7'
MODEL_CONTRACTS = {
    size: f'stella-rgb224-map3x{size}-gru512-sim-gps-goal-history-v7'
    for size in (96, 224)
}
FIELDS = ('remaining_forward_rate_m_s', 'remaining_left_rate_m_s',
          'horizontal_ground_speed_rate_m_s2', 'remaining_distance_rate_m_s')


class ExposureHistory:
    """One instance per flight, starting at its first pre-control camera exposure."""

    def __init__(self):
        self.samples = deque(maxlen=6)
        self.step = 0

    def update(self, stamp, gps):
        gps = np.asarray(gps, dtype=np.float32)
        if (gps.shape != (5,) or not np.isfinite(gps).all() or
                not np.isclose(stamp, self.step / 20, rtol=0, atol=1e-7)):
            raise ValueError('Invalid GPS history observation or exposure timestamp')
        sample = gps[[0, 1, 3, 4]].astype(np.float64)
        self.samples.append(sample)
        self.step += 1
        result = ((sample - self.samples[0]) * (20 / max(1, len(self.samples) - 1))).astype(np.float32)
        if not np.isfinite(result).all():
            raise ValueError('Nonfinite simulator GPS history rate')
        return result


def bind_history_records(records):
    from . import simulator_goal_velocity

    for row in records:
        if row.get('dataset_contract') != simulator_goal_velocity.DATA_CONTRACT:
            raise ValueError('GPS history requires bound signed velocity observations')
        row['dataset_contract'] = DATA_CONTRACT


def identity():
    return dict(contract=DATA_CONTRACT, fields=list(FIELDS), rate_hz=20, lag_controls=5,
                startup='use first exposure until five previous controls exist; first difference zero',
                source_sha256=sha256(Path(__file__).read_bytes()).hexdigest())
