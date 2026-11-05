#!/usr/bin/env python3
"""Collect or validate versioned simulator-only DAgger data directly on Studio."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    collect = sub.add_parser('collect')
    collect.add_argument('--output', type=Path, required=True)
    collect.add_argument('--flight-plan', type=Path, required=True)
    collect.add_argument('--parent-checkpoint', type=Path, required=True)
    collect.add_argument('--parent-sha256', required=True)
    collect.add_argument('--split', choices=('train', 'validation'), required=True)
    collect.add_argument('--teacher-clearance', type=float, default=.35)
    collect.add_argument('--teacher-quality-report', type=Path, required=True)
    collect.add_argument('--teacher-quality-sha256', required=True)
    collect.add_argument('--max-steps', type=int, default=4800)
    collect.add_argument('--max-seconds', type=float, default=60.)
    collect.add_argument('--control-noise', type=float, default=0.)
    collect.add_argument('--max-new-episodes', type=int)
    collect.add_argument('--workers', type=int, choices=(1,), default=1)
    collect.add_argument('--resume', action='store_true')
    collect.add_argument('--reserved-seeds', type=Path, help='JSON list of additional reserved scene seeds')
    validate = sub.add_parser('validate')
    validate.add_argument('manifest', type=Path)
    recovery = sub.add_parser('recovery-plan')
    recovery.add_argument('--student-manifest', type=Path, required=True)
    recovery.add_argument('--output', type=Path, required=True)
    recovery.add_argument('--max-episodes', type=int, default=40)
    recovery.add_argument('--before-failure-rows', type=int, default=20)
    recovery.add_argument('--max-forks-per-episode', type=int, choices=(1, 2), default=2)
    args = parser.parse_args(argv)
    from drone_nav.dagger_data import (collect_dagger_dataset, validate_dagger_manifest,
                                      select_recovery_plan, file_hash)
    if args.command == 'collect':
        path = collect_dagger_dataset(args.output, args.flight_plan, args.parent_checkpoint,
            expected_parent_sha256=args.parent_sha256, split=args.split,
            teacher_quality_report=args.teacher_quality_report,
            expected_teacher_quality_sha256=args.teacher_quality_sha256,
            teacher_settings={'clearance': args.teacher_clearance}, max_steps=args.max_steps,
            max_seconds=args.max_seconds, control_noise=args.control_noise,
            max_new_episodes=args.max_new_episodes, workers=args.workers, resume=args.resume,
            reserved_seeds=json.loads(args.reserved_seeds.read_text()) if args.reserved_seeds else ())
        value = json.loads(path.read_text())
        print(json.dumps({'manifest': str(path), 'sha256': file_hash(path),
                          'status': value['status'], 'n': value['n'],
                          'included_count': value['included_count']}), flush=True)
    elif args.command == 'validate':
        value = validate_dagger_manifest(args.manifest, check_hashes=True)
        print(json.dumps({'status': 'verified', 'episodes': len(value['episodes']),
                          'n': value['n'], 'included_count': value['included_count']}))
    else:
        plan = select_recovery_plan(args.student_manifest, max_episodes=args.max_episodes,
                                    before_failure_rows=args.before_failure_rows,
                                    max_forks_per_episode=args.max_forks_per_episode)
        with args.output.open('x') as stream:
            json.dump(plan, stream, indent=2, sort_keys=True)
            stream.write('\n')
        print(json.dumps({'plan': str(args.output), 'episodes': len(plan['episodes']),
                          'sha256': file_hash(args.output)}))


if __name__ == '__main__':
    main()
