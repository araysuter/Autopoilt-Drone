import copy
import json
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pytest
from drone_nav import velocity_collection as base
from drone_nav import velocity_curriculum as curriculum
from tests.test_velocity_collection import Env, Expert


class SmallEnv(Env):
    def _observation(self):
        value=super()._observation()
        value['frame']=np.zeros((1,1,3),np.uint8)
        return value


def test_expansion_registry_is_train_only_and_four_layouts_per_family():
    plan=curriculum.flight_plan()
    assert len(plan)==128 and len({r['episode_id'] for r in plan})==128
    assert {r['seed'] for r in plan}==set(range(1740000,1740032))
    assert len({r['family'] for r in plan})==8
    for family in {r['family'] for r in plan}:
        assert len({r['seed'] for r in plan if r['family']==family})==4
    assert not {r['seed'] for r in plan}&set(range(1710000,1740000))


def test_expansion_reuses_causal_gates_and_rejects_incomplete_or_wrong_split(tmp_path):
    # Tiny frames isolate source/causal plan validation from RGB compression cost.
    with patch.dict(base.SHAPES,frames=(1,1,3)):
        output=tmp_path/'data'
        value=curriculum.collect(output,env_factory=SmallEnv,expert_factory=Expert)
        assert value['status']=='complete' and len(value['episodes'])==128
        curriculum.validate_manifest(output,expected_source_hashes=curriculum.source_identity())
        path=output/'manifest.json'
        for mutation in ('validation','seed','missing','causal'):
            bad=copy.deepcopy(value)
            if mutation=='validation':bad['split']='validation'
            elif mutation=='seed':bad['episodes'][0]['seed']=1720000
            elif mutation=='missing':bad['episodes'].pop()
            else:bad['episodes'][0]['outcome']['error']='invalid_expert_origin'
            path.write_text(json.dumps(bad))
            with pytest.raises(ValueError):curriculum.validate_manifest(output)
        path.write_text(json.dumps(value))
        partial=curriculum.collect(tmp_path/'partial',max_flights=1,env_factory=SmallEnv,expert_factory=Expert)
        assert partial['status']=='incomplete' and not partial['eligible_for_training']
        curriculum.validate_manifest(tmp_path/'partial',require_complete=False)
        with pytest.raises(ValueError):curriculum.validate_manifest(tmp_path/'partial')
