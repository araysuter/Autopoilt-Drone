import pytest
from drone_nav.scenes import Scene, Obstacle, generate_scene, plan_route, segment_clear


def test_seeded_scene_and_routes():
    assert generate_scene(42) == generate_scene(42)
    assert generate_scene(42) != generate_scene(43)
    for seed in range(20):
        scene = generate_scene(seed)
        route = plan_route(scene)
        assert route[0] == scene.start and route[-1] == scene.goal
        assert all(segment_clear(a,b,scene,.4) for a,b in zip(route,route[1:]))


def test_inflated_obstacle_contact_and_corner_crossing():
    scene=Scene(0,(-5,5,-5,5),(-4,0),(4,0),(Obstacle('box',0,0,1,1,3),))
    assert not segment_clear((-4,1.4),(4,1.4),scene,.4)
    assert segment_clear((-4,1.41),(4,1.41),scene,.4)
    assert not segment_clear((-2,0),(0,2),scene,.4)
    route=plan_route(scene)
    assert len(route)>2


def test_blocked_route_and_invalid_parameters():
    scene=Scene(0,(-5,5,-5,5),(-4,0),(4,0),(Obstacle('box',0,0,1,5,3),))
    with pytest.raises(ValueError,match='No collision-clear'): plan_route(scene)
    with pytest.raises(ValueError): plan_route(scene,resolution=0)
    with pytest.raises(ValueError): plan_route(scene,clearance=-1)


def test_json_cli_metadata_and_no_overwrite(tmp_path):
    import json
    from drone_nav.scenes import main
    target=tmp_path/'scene.json'
    main(['--seed','42','--output',str(target)])
    data=json.loads(target.read_text())
    assert data['scene']['seed']==42
    assert data['clearance_m']==.4
    assert len(data['route_xy_m'])>2
    with pytest.raises(SystemExit): main(['--output',str(target)])


@pytest.mark.parametrize('family',['grove','yard','slalom'])
def test_distinct_families_and_seed_sets(family):
    for seed in (0,42,1000,1001):
        scene=generate_scene(seed,family)
        assert scene==generate_scene(seed,family)
        assert scene!=generate_scene(seed+10000,family)
        route=plan_route(scene)
        assert all(segment_clear(a,b,scene,.4) for a,b in zip(route,route[1:]))
    assert len({generate_scene(42,name).obstacles for name in ('grove','yard','slalom')})==3
