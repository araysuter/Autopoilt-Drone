"""Opt-in Stella preprocessing for simulator GPS signed-velocity flights."""
import re

from .catalog_replay import LOSS_RECOVERY_CONFIG, make_replay_slam

DATA_CONTRACT = 'catalog-stella-sim-gps-goal-velocity-orb400-map96-v1'
MODEL_CONTRACT = 'stella-rgb224-map3x96-gru512-sim-gps-goal-velocity-orb400-v1'
TRAINER_CONTRACT = 'stella-sim-gps-signed-velocity-orb400-v1'
HISTORY_DATA_CONTRACT = 'catalog-stella-sim-gps-goal-history-orb400-map96-v1'
HISTORY_MODEL_CONTRACT = 'stella-rgb224-map3x96-gru512-sim-gps-goal-history-orb400-v1'
HISTORY_TRAINER_CONTRACT = 'stella-sim-gps-goal-history-orb400-v1'
DENSE_CONFIG = dict(LOSS_RECOVERY_CONFIG, orb_min_size=400)
SOURCE_FILES = ('dense_stella.py', 'dense_stella_data.py', 'stella_anchor_pilot.py')


def make_profile_slam(env, *, bridge, vocabulary, mapper_config):
    if mapper_config == LOSS_RECOVERY_CONFIG:
        return make_replay_slam(env, bridge=bridge, vocabulary=vocabulary, mapper_config=mapper_config)
    if mapper_config != DENSE_CONFIG:
        raise ValueError('Unrecognized simulator mapper profile')
    from .stella_anchor_pilot import feature_bridge

    with feature_bridge(bridge, DENSE_CONFIG['orb_min_size']) as wrapped:
        return make_replay_slam(env, bridge=wrapped, vocabulary=vocabulary, mapper_config=LOSS_RECOVERY_CONFIG)


def verify_profile(identity):
    model = identity.get('model_contract')
    dense = model in (MODEL_CONTRACT, HISTORY_MODEL_CONTRACT)
    history = model == HISTORY_MODEL_CONTRACT
    if dense:
        from .dense_stella_data import CONTRACT as bank_contract

        receipt = identity.get('dense_maps')
        if (not isinstance(receipt, dict) or receipt.get('profile') != DENSE_CONFIG
                or receipt.get('contract') != bank_contract
                or not isinstance(receipt.get('stella'), dict)
                or receipt['stella'] != identity.get('stella')
                or receipt.get('catalog_sha256') != identity.get('catalog_sha256')
                or any(not re.fullmatch('[0-9a-f]{64}', str(receipt.get(name)))
                       for name in ('config_sha256', 'index_sha256', 'catalog_sha256'))):
            raise ValueError('Dense Stella checkpoint map receipt differs')
        data_contract = HISTORY_DATA_CONTRACT if history else DATA_CONTRACT
        trainer_contract = HISTORY_TRAINER_CONTRACT if history else TRAINER_CONTRACT
        if (identity.get('map_size') != 96 or identity.get('dataset_contract') != data_contract
                or identity.get('trainer_contract') != trainer_contract
                or identity.get('mapper_config') != DENSE_CONFIG):
            raise ValueError('Dense Stella checkpoint input provenance differs')
    elif (identity.get('dataset_contract') in (DATA_CONTRACT, HISTORY_DATA_CONTRACT)
          or identity.get('mapper_config') == DENSE_CONFIG or 'dense_maps' in identity
          or identity.get('trainer_contract') in (TRAINER_CONTRACT, HISTORY_TRAINER_CONTRACT)):
        raise ValueError('Legacy checkpoint cannot consume dense Stella inputs')
    return dense


def verified_mapper(identity, root):
    dense = verify_profile(identity)
    if dense != (root is not None):
        raise ValueError('Provide dense maps only for a dense Stella checkpoint')
    if dense:
        from .dense_stella_data import read_identity
        if read_identity(root) != identity['dense_maps']:
            raise ValueError('Dense mapper receipt differs from training')
    return DENSE_CONFIG if dense else LOSS_RECOVERY_CONFIG


def bind_records(root, kind, records, manifest_sha256):
    from .dense_stella_data import bind_dense_records
    from .simulator_goal_history import DATA_CONTRACT as history_contract
    from .simulator_goal_velocity import DATA_CONTRACT as velocity_contract

    contracts = {record.get('dataset_contract') for record in records}
    if len(contracts) != 1 or not contracts <= {velocity_contract, history_contract}:
        raise ValueError('Dense maps require signed simulator velocity records')
    contract = HISTORY_DATA_CONTRACT if history_contract in contracts else DATA_CONTRACT
    bind_dense_records(root, kind, records, manifest_sha256)
    for record in records:
        record['dataset_contract'] = contract
