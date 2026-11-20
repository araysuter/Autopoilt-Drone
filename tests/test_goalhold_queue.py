"""The v2 queue admits only complete stopped-goal replay manifests."""
import importlib.util
import json
from pathlib import Path

import pytest


path = Path(__file__).resolve().parents[1] / 'scripts/campaign/run-map-comparison-queue.py'
spec = importlib.util.spec_from_file_location('map_comparison_queue', path)
queue = importlib.util.module_from_spec(spec)
spec.loader.exec_module(queue)


def test_ready_checks_each_goalhold_split(tmp_path):
    assert not queue.ready(tmp_path, goalhold=True)
    for split, count in queue.COUNTS.items():
        folder = tmp_path / split
        folder.mkdir()
        rows = [dict(route_id=f'{split}-{i}', physics_qualified=True, goal_hold_steps=20,
                     terminal_hold_max_distance_m=.21, terminal_hold_max_speed_m_s=.079)
                for i in range(count)]
        manifest = dict(status='complete', schema=queue.HOLD_CONTRACT, split=split,
                        failures=[], capture_only=False, replay_realtime=True, episodes=rows)
        (folder / 'manifest.json').write_text(json.dumps(manifest))
    assert queue.ready(tmp_path, goalhold=True)
    path = tmp_path / 'train/manifest.json'
    manifest = json.loads(path.read_text())
    manifest['episodes'][0]['terminal_hold_max_speed_m_s'] = .08
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match='does not qualify'):
        queue.ready(tmp_path, goalhold=True)
    assert queue.ready(tmp_path)
