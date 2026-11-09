"""Versioned train-only expansion: 32 fresh layouts, four demonstrations each."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import shutil
import time
import numpy as np
from .attitude_collection import atomic_json, file_hash
from .scene_suite import DIVERSE_FAMILIES
from .velocity_collection import (CONTRACT, DISTURBANCES, SOURCE_FILES as BASE_SOURCES,
    _episode, _json_value, validate_registered_manifest)

SCHEMA = 'velocity-expanded-training-curriculum-v1'
TRAIN_SEEDS = tuple(range(1740000, 1740032))
SOURCE_FILES = (*BASE_SOURCES, 'velocity_curriculum.py')


def flight_plan():
    return [dict(episode_id=f'expanded-{i:02d}-{kind}', seed=seed,
                 family=DIVERSE_FAMILIES[i % 8], disturbance=kind,
                 disturbance_time_seconds=None if kind == 'baseline' else 2.)
            for i, seed in enumerate(TRAIN_SEEDS) for kind in DISTURBANCES]


def source_identity():
    return {name: file_hash(Path(__file__).parent/name) for name in SOURCE_FILES}


def validate_manifest(path, *, require_complete=True, expected_source_hashes=None):
    path = Path(path)
    if path.is_dir(): path /= 'manifest.json'
    value = json.loads(path.read_text())
    if value.get('split') != 'train':
        raise ValueError('Expanded curriculum permits only the frozen training namespace')
    return validate_registered_manifest(path, plan=flight_plan(), schema=SCHEMA,
        source_files=SOURCE_FILES, require_complete=require_complete,
        expected_source_hashes=expected_source_hashes)


def collect(output, *, wall_seconds=1800., max_flights=None, env_factory=None, expert_factory=None):
    if not math.isfinite(wall_seconds) or not 0 < wall_seconds <= 1800:
        raise ValueError('Expanded collection requires a positive wall bound <=1800 seconds')
    if max_flights is not None and (type(max_flights) is not int or not 1 <= max_flights <= 128):
        raise ValueError('max_flights must be within the frozen 128-case plan')
    output = Path(output).resolve()
    if output.is_relative_to(Path('/Volumes')):
        raise ValueError('Collect locally; NAS mirroring requires mount verification')
    if env_factory is None or expert_factory is None:
        from .velocity_control import VelocityEnv, VelocityExpert
        env_factory, expert_factory = env_factory or VelocityEnv, expert_factory or VelocityExpert
    plan, sources = flight_plan(), source_identity()
    output.mkdir(parents=True, exist_ok=False)
    snapshot = output/'source-snapshot'; snapshot.mkdir()
    for name in SOURCE_FILES:
        shutil.copyfile(Path(__file__).parent/name, snapshot/name)
        if file_hash(snapshot/name) != sources[name]: raise ValueError('Source changed during snapshot')
    value = dict(schema=SCHEMA, contract=CONTRACT, split='train', status='collecting',
        eligible_for_training=False, simulator_only=True, source_hashes=sources,
        created_at_utc=datetime.now(timezone.utc).isoformat(), episodes=[],
        collection=dict(flight_plan=plan, device='cpu', wall_seconds=wall_seconds,
            max_steps=1200, student_inputs=['frame','state'], label_timing='preaction_actual_state',
            behavior_policy='velocity_geometry_expert', dagger=False,
            final_reserved_seed_namespace_half_open=[1730000,1740000],
            protected_validation_seeds=list(range(1710000,1710008)),
            protected_development_seeds=list(range(1720000,1720008))))
    atomic_json(output/'manifest.json', value)
    deadline = time.monotonic()+wall_seconds
    try:
        for item in plan[:max_flights]:
            if time.monotonic() >= deadline: break
            if source_identity() != sources: raise ValueError('Source changed during collection')
            env = env_factory(max_steps=1200)
            try:
                env.reset(seed=item['seed'], family=item['family'])
                settings = _json_value(env.settings())
                if value.get('environment_metadata',settings) != settings:
                    raise ValueError('Environment settings changed')
                value['environment_metadata'] = settings
                arrays, labels, events, outcome = _episode(env, expert_factory(env),
                    disturbance=item['disturbance'], deadline=deadline, max_steps=1200)
            finally:
                env.close()
            directory = output/item['episode_id']; directory.mkdir()
            np.savez_compressed(directory/'arrays.npz', **arrays)
            atomic_json(directory/'labels.json', labels)
            atomic_json(directory/'disturbances.json', events)
            record = dict(**item, directory=item['episode_id'],
                layout_id=f"{item['seed']}:{item['family']}", n=len(arrays['state']), outcome=outcome,
                eligible_for_training=outcome['eligible_for_training'],
                files={name:dict(sha256=file_hash(directory/name))
                    for name in ('arrays.npz','labels.json','disturbances.json')})
            atomic_json(directory/'episode.json',record)
            value['episodes'].append(record)
            atomic_json(output/'manifest.json',value)
        complete = len(value['episodes']) == len(plan)
        eligible = complete and all(r['eligible_for_training'] for r in value['episodes'])
        value.update(status='complete' if eligible else 'failed' if complete else 'incomplete',
                     eligible_for_training=bool(eligible))
    except Exception as failure:
        value.update(status='failed',error=f'{type(failure).__name__}: {failure}')
        atomic_json(output/'manifest.json',value)
        raise
    atomic_json(output/'manifest.json',value)
    validate_manifest(output,require_complete=False)
    return value


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',required=True);p.add_argument('--wall-seconds',type=float,default=1800.)
    p.add_argument('--max-flights',type=int)
    args=p.parse_args();value=collect(args.output,wall_seconds=args.wall_seconds,max_flights=args.max_flights)
    print(json.dumps(dict(status=value['status'],episodes=len(value['episodes']))))
    return 0 if value['eligible_for_training'] else 1

if __name__=='__main__':raise SystemExit(main())
