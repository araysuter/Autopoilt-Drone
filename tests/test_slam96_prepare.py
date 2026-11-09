import importlib.util
from pathlib import Path
import pytest

spec=importlib.util.spec_from_file_location('prepare96',Path(__file__).parents[1]/'scripts/slam96-prepare.py')
runner=importlib.util.module_from_spec(spec);spec.loader.exec_module(runner)


def test_child_budget_respects_collector_maximum():
    assert runner.collection_budget(600)==300
    assert runner.collection_budget(3600)==3300
    assert runner.collection_budget(7200)==3600


def test_archive_failure_is_explicit_and_local_data_survive(tmp_path,monkeypatch):
    data=tmp_path/'dataset';data.mkdir();(data/'example').write_bytes(b'preserve')
    def fail(*a):raise OSError('NAS disconnected')
    monkeypatch.setattr(runner,'mirror_file',fail)
    state={};saved=[]
    with pytest.raises(OSError):runner.archive_dataset(tmp_path,tmp_path/'nas',state,lambda:saved.append(state.copy()))
    assert saved[-1]['phase']=='failed-nas-archive'
    assert not saved[-1]['nas_verified']
    assert 'NAS disconnected' in saved[-1]['error']
    assert (data/'example').read_bytes()==b'preserve'
