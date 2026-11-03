import copy
import importlib.util
from pathlib import Path
import pytest

spec = importlib.util.spec_from_file_location('verify_retired', Path(__file__).parents[1] / 'scripts/verify-retired-rollouts.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def fixtures():
    rows = [dict(seed=300000+i, family='diagonal_posts', success=False, collision=True,
                 out_of_bounds=False, altitude_violation=False, steps=200, simulation_time=2.5,
                 distance=7.) for i in range(17)]
    manifest = {'collection': {'correction_device': 'mps', 'correction_checkpoint_sha256': 'abc',
                               'control_noise_mps_std': 0}, 'episodes': []}
    for row in rows:
        manifest['episodes'].append(dict(seed=row['seed'], family=row['family'], n=25,
            student_plan_samples=25, teacher_plan_samples=0, outcome=copy.deepcopy(row),
            flight_plan_item={'scene_perturbation': None, 'teacher_probability': 0}))
    return {'checkpoint_sha256': 'abc', 'episodes': rows}, manifest


def test_gate_requires_all_original_outcomes():
    evaluation, manifest = fixtures()
    assert module.verify(evaluation, manifest)['status'] == 'passed'
    manifest['episodes'][0]['outcome']['steps'] += 1
    result = module.verify(evaluation, manifest)
    assert result['status'] == 'failed' and result['mismatches'][0]['fields'] == ['steps']
    manifest['episodes'].pop()
    with pytest.raises(ValueError, match='All 17'):
        module.verify(evaluation, manifest)


def test_gate_rejects_cpu_or_teacher_intervention():
    evaluation, manifest = fixtures()
    manifest['collection']['correction_device'] = 'cpu'
    with pytest.raises(ValueError, match='MPS device'):
        module.verify(evaluation, manifest)
    manifest['collection']['correction_device'] = 'mps'
    manifest['episodes'][0]['teacher_plan_samples'] = 1
    with pytest.raises(ValueError, match='behavior'):
        module.verify(evaluation, manifest)
