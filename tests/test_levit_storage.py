"""Storage safety checks with tiny payloads; real collector validation is separate."""
import importlib.util
import json
from pathlib import Path
import sys
import types

import pytest


def test_archive_resume_tamper_and_mount_guard(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location('levit_backup_test', Path(__file__).parents[1]/'scripts/backup-levit-dataset.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    collector = types.ModuleType('drone_nav.attitude_collection')
    collector.inspect_completed_dataset = lambda path: json.loads(path.read_text())
    monkeypatch.setitem(sys.modules, 'drone_nav.attitude_collection', collector)
    for split, seed in [('train', 1), ('validation', 2)]:
        directory = tmp_path/split/'episode-001'
        directory.mkdir(parents=True)
        payload = directory/'arrays.npz'
        payload.write_bytes(b'lossless fixture')
        episode = {'directory': directory.name, 'seed': seed, 'n': 1,
                   'files': {'arrays.npz': {'sha256': module.base.digest(payload), 'bytes': payload.stat().st_size}}}
        (directory/'episode.json').write_text(json.dumps(episode))
        (directory.parent/'manifest.json').write_text(json.dumps({
            'dataset_contract': 'fixture', 'status': 'complete', 'split': split, 'episodes': [episode]}))
    sources = module.inspect(tmp_path/'train', tmp_path/'validation')
    prefix, manifest = module.prepare(sources, tmp_path/'stage', 1_000_000)
    assert module.prepare(sources, tmp_path/'stage', 1_000_000) == (prefix, manifest)
    module.base.verify_prepared(tmp_path/'stage', prefix, manifest)
    with pytest.raises(ValueError, match='mounted volume'):
        module.base.publish_nas(tmp_path/'stage', tmp_path, prefix, manifest)
    (tmp_path/'train'/'episode-001'/'arrays.npz').write_bytes(b'tampered')
    with pytest.raises(ValueError):
        module.inspect(tmp_path/'train', tmp_path/'validation')
