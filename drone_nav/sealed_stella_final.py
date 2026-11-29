"""Register private simulator test layouts and evaluate one finalized development selection."""
import argparse
from collections import Counter
import fcntl
from hashlib import sha256
from importlib.util import find_spec
import json
import os
from pathlib import Path
import secrets
import tempfile

from .scene_suite import DIVERSE_FAMILIES, generate_suite_scene
from .novel_scene_suite import canonical_sha256, file_sha256

SCHEMA = 'stella-final20-new-layouts-v1'
SCENARIOS = ('baseline', 'near-goal-overshoot', 'cross-track-late-correction')
# All previously shipped catalog and historical suite seeds live below this namespace.
SEED_BASE = 0x40000000
SOURCE_FILES = ('scene_suite', 'scenes', 'planner_sim', 'recovery96_env', 'catalog_collection')


def source_identity():
    hashes = {name + '.py': file_sha256(find_spec('drone_nav.' + name).origin) for name in SOURCE_FILES}
    hashes['sealed_stella_final.py'] = file_sha256(__file__)
    return hashes


def exclusions(catalog, other):
    from .catalog_collection import load_catalog
    catalog_hash, rows = load_catalog(catalog)
    seeds = {r['seed'] for r in rows}
    extra = {}
    for path in other:
        raw = path.read_bytes()
        values = json.loads(raw)
        if not isinstance(values, list) or any(type(v) is not int for v in values):
            raise ValueError('Additional seed inventories must be JSON lists of integers')
        seeds.update(values)
        extra[sha256(raw).hexdigest()] = len(values)
    return catalog_hash, rows, seeds, extra


def descriptors(salt, excluded):
    cases = []
    occupied = set(excluded)
    for family in DIVERSE_FAMILIES:
        attempt = 0
        while True:
            message = f'{SCHEMA}/{family}/{attempt}'.encode()
            value = int.from_bytes(sha256(salt + message).digest()[:4], 'big')
            seed = SEED_BASE + value % SEED_BASE
            if seed not in occupied:
                break
            attempt += 1
        occupied.add(seed)
        cases.append(dict(family=family, seed=seed))
    return cases


def registration(salt, catalog, other):
    catalog_hash, rows, blocked, extras = exclusions(catalog, other)
    layouts = descriptors(salt, blocked)
    return dict(schema=SCHEMA, split='reserved_test', training_eligible=False,
                selection_eligible=False, layouts=len(layouts), flights=len(layouts)*len(SCENARIOS),
                scenarios=list(SCENARIOS), generator_sources=source_identity(),
                catalog_sha256=catalog_hash, excluded_seed_inventory_sha256=canonical_sha256(sorted(blocked)),
                extra_seed_inventories=extras, descriptor_commitment=canonical_sha256(layouts),
                salt_commitment=sha256(salt).hexdigest()), rows, layouts


def write_json(path, value):
    with tempfile.NamedTemporaryFile(dir=path.parent, mode='w', delete=False) as tmp:
        json.dump(value, tmp, sort_keys=True, allow_nan=False)
        tmp.write('\n')
        tmp.flush()
        os.fsync(tmp.fileno())
    os.replace(tmp.name, path)


def freeze(args):
    salt = secrets.token_bytes(32)
    receipt, _, _ = registration(salt, args.catalog, args.exclude_seeds)
    args.root.mkdir(mode=0o700, parents=False, exist_ok=False)
    with os.fdopen(os.open(args.root/'salt.bin', os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), 'wb') as f:
        f.write(salt)
    write_json(args.root/'registration.json', receipt)


def footprints(bounds, boxes):
    return canonical_sha256([[round(float(x), 7) for x in bounds],
                             sorted([round(float(x), 7) for x in box] for box in boxes)])


def final_cases(layouts, routes):
    # Called only after the checkpoint claim has been persisted.
    occupied = {footprints(r['bounds'], r['obstacles']) for r in routes}
    plan = []
    for i, item in enumerate(layouts):
        scene = generate_suite_scene(item['seed'], item['family'])
        boxes = [(o.x-o.half_x, o.x+o.half_x, o.y-o.half_y, o.y+o.half_y) for o in scene.obstacles]
        key = footprints(scene.bounds, boxes)
        if key in occupied:
            raise ValueError('A reserved obstacle layout duplicates an earlier layout')
        occupied.add(key)
        geometry = canonical_sha256(dict(bounds=scene.bounds, start=scene.start, goal=scene.goal,
                                         obstacles=[vars(o) for o in scene.obstacles]))
        for scenario in SCENARIOS:
            plan.append(dict(**item, episode_id=f'final-{i:02d}-{scenario}', layout_id=f'final-{i:02d}',
                             scenario=scenario, split='reserved_test', geometry_sha256=geometry))
    return plan


def evaluate(args):
    from .real_slam_async_flights import load_policy, simulator_inputs
    from .real_slam_evaluation import policy_flight, _check_completed_row
    from .velocity_training import strict_mps

    salt = (args.root/'salt.bin').read_bytes()
    receipt, routes, layouts = registration(salt, args.catalog, args.exclude_seeds)
    if len(salt) != 32 or receipt != json.loads((args.root/'registration.json').read_bytes()):
        raise ValueError('Final registration, catalog, inventory or simulator source changed')
    with (args.root/'final.lock').open('a+b') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        checkpoint, epoch, selection = selected_checkpoint(args)
        claim = dict(schema=SCHEMA, checkpoint_sha256=file_sha256(checkpoint), epoch=epoch,
                     selection_sha256=selection, registration_sha256=canonical_sha256(receipt))
        claim_path = args.root/'checkpoint-claim.json'
        if claim_path.exists():
            if json.loads(claim_path.read_bytes()) != claim:
                raise ValueError('This reservation is already bound to another selection')
        else:
            write_json(claim_path, claim)
        strict_mps()
        model, identity = load_policy(checkpoint, claim['checkpoint_sha256'], epoch)
        _, factory = simulator_inputs(args, identity)
        plan = final_cases(layouts, routes)
        output = args.root/'final-results.json'
        result = dict(**claim, split='reserved_test', teacher_used=False, supervisor_used=False,
                      simulator_only=True, selection_eligible=False, complete=False,
                      registered_layouts=len(layouts), registered_flights=len(plan),
                      mapper_config=identity['mapper_config'], stella=identity['stella'], flights=[])
        if output.exists():
            previous = json.loads(output.read_bytes())
            if any(previous.get(k) != v for k,v in result.items() if k not in ('flights', 'complete')):
                raise ValueError('Reserved results differ from the frozen selection')
            result['flights'] = previous['flights']
            if len(result['flights']) > len(plan):
                raise ValueError('Extra reserved flights')
            for row, case in zip(result['flights'], plan):
                _check_completed_row(row, case)
        for case in plan[len(result['flights']):]:
            row = policy_flight(model, case, slam_factory=factory, slam_size=identity['camera']['width'], guard=lambda: None)
            _check_completed_row(row, case)
            result['flights'].append(row)
            write_json(output, result)
        result.update(complete=True, counts_by_launch={
            scenario: dict(Counter(r['status'] for r in result['flights'] if r['scenario'] == scenario))
            for scenario in SCENARIOS})
        write_json(output, result)


def selected_checkpoint(args):
    from .physical_selection import FINAL_SCHEMA
    from .real_slam_async_flights import verify_completion

    run = args.run.resolve(strict=True)
    path = run/'physical-selection-final.json'
    raw = path.read_bytes()
    final = json.loads(raw)
    epoch = final['epoch']
    if (final.get('schema') != FINAL_SCHEMA or final.get('split') != 'development'
            or final.get('complete') is not True or final.get('eligible') is not True
            or final.get('total_epochs') != 150 or type(epoch) is not int or epoch not in range(5, 151, 5)
            or final.get('identity_sha256') != file_sha256(run/'identity.json')):
        raise ValueError('Final test requires an eligible frozen 150-epoch development selection')
    selected = json.loads((run/f'selection-{epoch:03d}.json').read_bytes())
    evidence = verify_completion(run, epoch)
    if (selected != final.get('candidate') or any(final.get(key) != evidence.get(key) for key in
            ('checkpoint_sha256', 'evaluation_sha256', 'selection_sha256'))):
        raise ValueError('Final selection no longer matches sealed development evidence')
    checkpoint = run/f'epoch-{epoch:03d}.pt'
    if file_sha256(checkpoint) != final['checkpoint_sha256']:
        raise ValueError('Frozen checkpoint has changed')
    return checkpoint, epoch, sha256(raw).hexdigest()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest='mode', required=True)
    for mode in ('freeze', 'evaluate'):
        sub = modes.add_parser(mode)
        sub.add_argument('--catalog', required=True, type=Path)
        sub.add_argument('--root', required=True, type=Path)
        sub.add_argument('--exclude-seeds', type=Path, action='append', default=[])
        if mode == 'evaluate':
            for field in ('run', 'data', 'bridge', 'vocabulary', 'dense-maps'):
                sub.add_argument('--' + field, type=Path, required=True)
    args = parser.parse_args(argv)
    if args.mode == 'freeze':
        freeze(args)
    else:
        evaluate(args)


if __name__ == '__main__':
    main()
