"""Validate completed original-launch simulator holds before unlocking hard training routes."""
import hashlib
import json
import math
from pathlib import Path

SCHEMA = 'camera-ppo-original20-gate-v1'
CONTRACT = 'camera-map-ppo-wide-rgb-dual-depth-stella-v1'
FULL_LIMIT = 3600


def file_digest(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def stopped_original_twenty(flights):
    if len(flights) != 20:
        return False
    for i, row in enumerate(flights):
        if (row.get('episode_id') != f'development-{i:02d}-baseline'
                or row.get('seed') != 1860000 + i
                or row.get('status') != 'success'
                or row.get('goal_hold_steps', 0) < 20):
            return False
        distance = row.get('terminal_goal_distance_m', math.inf)
        speed = row.get('terminal_horizontal_speed_m_s', math.inf)
        if not (0 <= distance < .22 and 0 <= speed < .08):
            return False
    return True


def gate_is_open(path, run_id, checkpoint_dir):
    """An absent, incomplete or mismatched receipt leaves the original curriculum active."""
    try:
        gate = json.loads(Path(path).read_text())
        cycle = gate['cycle']
        if (not isinstance(run_id, str) or not run_id or gate['experiment_id'] != run_id
                or gate['schema'] != SCHEMA or gate['contract'] != CONTRACT
                or gate['complete'] is not True or gate['all_held'] is not True
                or gate['full_limit_steps'] != FULL_LIMIT or gate['original_layouts'] != 20
                or not stopped_original_twenty(gate['flights'])
                or type(cycle) is not int or cycle < 0):
            return False
        checkpoint = Path(checkpoint_dir) / f'cycle-{cycle:04d}.pt'
        return (not checkpoint.is_symlink() and file_digest(checkpoint) == gate['checkpoint_sha256'])
    except (OSError, TypeError, KeyError, ValueError, AttributeError):
        return False
