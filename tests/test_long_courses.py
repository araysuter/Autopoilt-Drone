import copy
import math
import sys
import types

import pytest

from experiments.reward100k.long_courses import ISLAND_SEEDS, SPLIT_SEEDS, audit, catalog, make_course, materialize_route
from drone_nav.scene_suite import scene_appearance


def test_entire_catalog_has_distinct_seeds_and_clear_smoothed_paths():
    result = audit()
    assert {name: details['count'] for name, details in result['splits'].items()} == {
        'train': 60, 'development': 16, 'reserved': 16}
    assert result['splits']['train']['min_route_m'] > 40
    assert len(set.union(*(set(x) for x in SPLIT_SEEDS.values()))) == 72
    assert len(set.union(*(set(x) for x in (*SPLIT_SEEDS.values(), *ISLAND_SEEDS.values())))) == 92
    assert all(r['trainingEligible'] for r in catalog('train')['routes'])
    assert not any(r['trainingEligible'] for s in ('development', 'reserved') for r in catalog(s)['routes'])
    assert {r['family'] for r in catalog('train')['routes']} == {'alternating_gates', 'central_islands'}


def test_generator_is_deterministic_and_rejects_modified_geometry():
    seed = SPLIT_SEEDS['train'].start
    scene, record = make_course('train', seed)
    assert make_course('train', seed) == (scene, record)
    assert scene_appearance(seed, scene.family)['obstacle_rgba']
    with pytest.raises(ValueError):
        make_course('development', seed)
    altered = copy.deepcopy(record)
    altered['obstacles'][0][0] += .1
    with pytest.raises(ValueError, match='obstacles'):
        materialize_route(altered)
    altered = copy.deepcopy(record)
    altered['start'] = [record['start'][0], record['start'][1]+.1]
    with pytest.raises(ValueError, match='reference'):
        materialize_route(altered)


def test_suffix_start_can_resume_on_generated_reference():
    _, record = make_course('train', SPLIT_SEEDS['train'].start)
    a, b = record['approved_path'][3:5]
    start = [(a[i]+b[i])/2 for i in range(2)]
    suffix = dict(record, start=start, initialScenario={})
    assert math.dist(materialize_route(suffix).start, start) < 1e-9


def test_adapter_dispatches_only_uncontracted_catalog_to_original(monkeypatch):
    from drone_nav.catalog_collection import CatalogVelocityEnv
    from experiments.reward100k.long_courses import environment_class

    class RecoveryStub:
        step = lambda self, action: None
        _goal_capture = lambda self: None

    monkeypatch.setitem(sys.modules, 'drone_nav.recovery96_env',
                        types.SimpleNamespace(RecoveryEnv=RecoveryStub))
    monkeypatch.setattr(CatalogVelocityEnv, '_reset_suite', lambda self, seed, family: 'original')
    env = object.__new__(environment_class())
    env._catalog_route = {'seed': 7, 'family': 'alternating_gates'}
    assert env._reset_suite(7, 'alternating_gates') == 'original'
    env._catalog_route['contract'] = 'unknown-v1'
    with pytest.raises(ValueError, match='Unknown route contract'):
        env._reset_suite(7, 'alternating_gates')
