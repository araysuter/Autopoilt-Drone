"""Opt-in dense map warm start and training-only closed-loop correction records."""
from .real_slam_model import load_warmstart


def initialize_policy(model, parent, *, fresh_map_encoder=False):
    if not fresh_map_encoder:
        load_warmstart(model, parent)
        return
    if not (model.dense_maps and model.goal_history and model.map_size == 96):
        raise ValueError('Fresh map initialization requires the dense 19-channel simulator policy')
    # The model was constructed under the registered run seed. Keep this branch's
    # initial tensors while the original loader verifies every parent tensor.
    fresh = {name: tensor.detach().clone() for name, tensor in model.map_encoder.state_dict().items()}
    load_warmstart(model, parent)
    model.map_encoder.load_state_dict(fresh, strict=True)
    if not all(parameter.requires_grad for parameter in model.parameters()):
        raise ValueError('The improved recipe must train every policy parameter')


def correction_records(root, parent_sha256, engine, routes):
    from .improved_correction_data import records
    from .recovery96_collection import FINAL_RESERVED_NAMESPACE
    from .repair_finalist_audit import RESERVED_SEEDS
    from .sealed_stella_final import SEED_BASE

    forbidden = set(RESERVED_SEEDS) | set(range(*FINAL_RESERVED_NAMESPACE))
    forbidden.update(route['seed'] for route in routes)
    result, manifest_sha = records(root, parent_sha256=parent_sha256, forbidden_seeds=forbidden,
                                   bridge_sha256=engine['bridge_sha256'],
                                   vocabulary_sha256=engine['vocabulary_sha256'])
    if any(SEED_BASE <= row['seed'] < 2 * SEED_BASE or row['seed'] in forbidden for row in result):
        raise ValueError('Training correction reuses a registered or reserved seed')
    if not result or any(row.get('source') != 'recovery' or not row.get('improved_correction') for row in result):
        raise ValueError('Expected qualified on-policy recovery records')
    return result, manifest_sha
