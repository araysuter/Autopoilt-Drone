"""Signed horizontal goal-relative velocity at the simulated camera exposure."""
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np

from . import simulator_gps


DATA_CONTRACT = 'catalog-stella-goalhold-sim-gps-goal-velocity-v6'
MODEL_CONTRACTS = {
    size: f'stella-rgb224-map3x{size}-gru512-sim-gps-goal-velocity-v6'
    for size in (96, 224)
}
FIELDS = ('goal_closing_speed_m_s', 'goal_left_velocity_m_s')


def from_gps(gps, yaw, velocity):
    """Project measured velocity using the goal vector already computed for this exposure."""
    forward, left = gps[..., 0], gps[..., 1]
    distance = np.hypot(forward.astype(np.float64), left.astype(np.float64))
    denominator = np.maximum(distance, 1e-6)
    unit_f, unit_l = forward / denominator, left / denominator
    c, s = np.cos(yaw), np.sin(yaw)
    vx, vy = velocity[..., 0], velocity[..., 1]
    vf, vl = c * vx + s * vy, -s * vx + c * vy
    return np.stack((unit_f * vf + unit_l * vl, unit_f * vl - unit_l * vf), axis=-1).astype(np.float32)


def features(position, yaw, velocity, goal):
    gps = simulator_gps.gps_features(position, yaw, velocity, goal)
    return from_gps(gps, np.asarray(yaw, dtype=np.float64), np.asarray(velocity, dtype=np.float64))


def append_state(state13, velocity_features):
    state, extra = (np.asarray(v, dtype=np.float32) for v in (state13, velocity_features))
    if (state.shape[-1:] != (13,) or extra.shape != (*state.shape[:-1], 2)
            or not np.isfinite(extra).all()):
        raise ValueError('Invalid signed goal velocity or mismatched time dimensions')
    return np.concatenate((state, extra), axis=-1)


def identity():
    return dict(contract=DATA_CONTRACT, fields=list(FIELDS), rate_hz=20,
                source='v5 horizontal goal vector and synchronized pre-control simulator ground velocity',
                gps_sensor=simulator_gps.identity(), source_sha256=sha256(Path(__file__).read_bytes()).hexdigest())


def bind_velocity_records(records):
    """Bind once after v5 validation, keeping immutable observations for every exposure."""
    for row in records:
        if row.get('dataset_contract') != simulator_gps.DATA_CONTRACT:
            raise ValueError('Signed goal velocity requires bound v5 GPS observations')
        n = row['n']
        gps = np.frombuffer(row['gps_features'], dtype=np.float32).reshape(n, 5)
        raw = Path(row['qa_path']).read_bytes()
        if sha256(raw).hexdigest() != row['qa_sha256']:
            raise ValueError(f"QA archive identity differs: {row['qa_path']}")
        with np.load(BytesIO(raw), allow_pickle=False) as qa:
            physics, timestamps = qa['physics_state'], qa['timestamps']
        if (n < 1 or physics.shape != (12*n + 1, 20) or timestamps.shape != (n,)
                or not np.allclose(timestamps, np.arange(n)/20, rtol=0, atol=1e-7)):
            raise ValueError('QA physics timeline differs from bound GPS timeline')
        pre = physics[:-1:12]
        yaw = pre[:, 9].astype(np.float64)
        vel = pre[:, 10:13].astype(np.float64)
        if (not np.isfinite(yaw).all() or not np.isfinite(vel).all() or not np.isfinite(gps).all()
                or not np.allclose(np.hypot(vel[:, 0], vel[:, 1]), gps[:, 3], rtol=1e-6, atol=1e-7)):
            raise ValueError('Pre-action velocity differs from bound GPS observations')
        row.update(dataset_contract=DATA_CONTRACT, velocity_features=from_gps(gps, yaw, vel).tobytes())
