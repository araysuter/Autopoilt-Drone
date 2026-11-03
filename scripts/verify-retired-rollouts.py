#!/usr/bin/env python3
"""Gate corrective collection on reproduction of every retired MPS failure."""
import argparse
import json
import math
from pathlib import Path


def verify(evaluation, manifest):
    expected = {row['seed']: row for row in evaluation['episodes'] if not row['success']}
    config = manifest['collection']
    if (config.get('correction_device') != 'mps'
            or config.get('correction_checkpoint_sha256') != evaluation['checkpoint_sha256']
            or config.get('control_noise_mps_std') != 0):
        raise ValueError('Actor checkpoint, MPS device, or control noise differs')
    actual = {row['seed']: row for row in manifest['episodes'] if row['seed'] in expected}
    if len(expected) != 17 or set(actual) != set(expected):
        raise ValueError('All 17 retired failures must be present before proceeding')
    mismatches = []
    for seed, old in expected.items():
        row = actual[seed]
        item, new = row['flight_plan_item'], row['outcome']
        if (row['family'] != old['family'] or item.get('scene_perturbation') is not None
                or item.get('teacher_probability') != 0
                or row['student_plan_samples'] != row['n'] or row['teacher_plan_samples'] != 0):
            raise ValueError(f'Retired flight {seed} has altered geometry or behavior')
        differences = [key for key in ('success', 'collision', 'out_of_bounds', 'altitude_violation', 'steps')
                       if new.get(key) != old.get(key)]
        for key in ('simulation_time', 'distance'):
            if not math.isclose(new[key], old[key], rel_tol=1e-6, abs_tol=1e-5):
                differences.append(key)
        if differences:
            mismatches.append({'seed': seed, 'fields': differences,
                               'old': {key: old.get(key) for key in differences},
                               'new': {key: new.get(key) for key in differences}})
    return {'status': 'passed' if not mismatches else 'failed', 'retired_flights': len(expected),
            'checkpoint_sha256': evaluation['checkpoint_sha256'], 'device': 'mps',
            'mismatches': mismatches}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evaluation', required=True, type=Path)
    parser.add_argument('--manifest', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    report = verify(json.loads(args.evaluation.read_text()), json.loads(args.manifest.read_text()))
    with args.output.open('x') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps(report), flush=True)
    return 0 if report['status'] == 'passed' else 1


if __name__ == '__main__':
    raise SystemExit(main())
