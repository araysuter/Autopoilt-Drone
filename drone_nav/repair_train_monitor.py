"""Autonomous flights on two seen training starts, separate from checkpoint selection."""
from __future__ import annotations

from functools import partial
import json
import random

import numpy as np
import torch

from .catalog_collection import load_catalog
from .catalog_replay import LOSS_RECOVERY_CONFIG
from . import dense_stella
from .levit_training import atomic_json, digest


TRAIN_ROUTES = ('base_train-1840000-train-00-baseline', 'base_train-1840001-train-01-baseline')
OUTCOMES = ('success', 'collision', 'exit', 'timeout')


def validate_flight(flight, route_id):
    if (flight.get('route_id') != route_id or flight.get('launch') != 'exact'
            or flight.get('split') != 'train' or flight.get('status') not in OUTCOMES
            or not flight.get('trace') or flight.get('controls') != len(flight['trace'])):
        raise ValueError(f'Invalid closed-loop training monitor flight: {route_id}')


def evaluate_training_starts(model, *, args, epoch, checkpoint_sha256, guard):
    """Repeat exact nominal starts after Full60 without changing the learner's RNG."""
    from .real_slam_train_probe import probe_flight

    catalog_sha, routes = load_catalog(args.catalog)
    manifest_path = args.data / 'train' / 'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    selected = {r['id']: r for r in routes if r['split'] == 'train' and r['scenario'] == 'baseline'}
    records = {r['route_id']: r for r in manifest['episodes']}
    for route_id in TRAIN_ROUTES:
        route, record = selected[route_id], records[route_id]
        if (record['split'], record['seed'], record['family']) != ('train', route['seed'], route['family']):
            raise ValueError(f'Training monitor case is missing from the fitted dataset: {route_id}')
    if manifest['mapper_config'] != LOSS_RECOVERY_CONFIG:
        raise ValueError('Training monitor mapper differs from the fitted data')
    identity = dict(schema='repair4-train-monitor-v1', split='train', launch='exact',
                    checkpoint_sha256=checkpoint_sha256, epoch=epoch, map_size=model.map_size,
                    catalog_sha256=catalog_sha, manifest_sha256=digest(manifest_path),
                    route_ids=list(TRAIN_ROUTES), teacher_used=False, simulator_only=True)
    mapper = LOSS_RECOVERY_CONFIG
    dense_root = getattr(args, 'dense_maps', None)
    if getattr(model, 'dense_maps', False) or dense_root is not None:
        run_identity = json.loads((args.output / 'identity.json').read_bytes())
        mapper = dense_stella.verified_mapper(run_identity, dense_root)
        if model.metadata()['model_contract'] != run_identity['model_contract']:
            raise ValueError('Training monitor model differs from registered mapper')
        identity.update(mapper_config=mapper, dense_maps=run_identity['dense_maps'])
    path = args.output / f'train-flights-{epoch:03d}.json'
    result = dict(identity, complete=False, flights={})
    if path.exists():
        result = json.loads(path.read_text())
        if any(result.get(k) != v for k, v in identity.items()):
            raise ValueError('Training monitor checkpoint or registration changed')
        flights = result['flights']
        if not set(flights).issubset(TRAIN_ROUTES):
            raise ValueError('Unrecognized training monitor flight')
        for route_id, flight in flights.items():
            validate_flight(flight, route_id)
        if result['complete']:
            if set(flights) != set(TRAIN_ROUTES):
                raise ValueError('Incomplete training monitor marked complete')
            return result
    factory = partial(dense_stella.make_profile_slam, bridge=args.bridge, vocabulary=args.vocabulary,
                      mapper_config=mapper)
    rng = random.getstate(), np.random.get_state(), torch.get_rng_state(), torch.mps.get_rng_state()
    was_training = model.training
    try:
        model.eval()
        for route_id in TRAIN_ROUTES:
            if route_id in result['flights']:
                continue
            guard()
            flight = probe_flight(model, selected[route_id], 'exact', slam_factory=factory,
                                  slam_size=manifest['camera']['width'], teacher_controls=records[route_id]['n'],
                                  guard=guard)
            validate_flight(flight, route_id)
            result['flights'][route_id] = flight
            atomic_json(path, result)
        result['counts'] = {s: sum(r['status'] == s for r in result['flights'].values()) for s in OUTCOMES}
        result['complete'] = True
        atomic_json(path, result)
        return result
    finally:
        random.setstate(rng[0])
        np.random.set_state(rng[1])
        torch.set_rng_state(rng[2])
        torch.mps.set_rng_state(rng[3])
        model.train(was_training)
