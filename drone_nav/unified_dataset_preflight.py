"""Teacher-forced simulator dataset inference on the staged dense bank and pinned parent."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path

import torch

from . import dense_stella, dense_stella_data, simulator_goal_history, simulator_goal_velocity, simulator_gps
from .prepare_gps_dataset import SOURCES, bind_records, digest
from .real_slam_data import load_episode, signature
from .real_slam_model import PARENT_SHA256, RealSlamPolicy, load_warmstart


@torch.inference_mode()
def compare_window(model, episode, start, device):
    """Compare a short recorded window with identical zero initial recurrent state."""
    stop = min(start + 4, len(episode['state']))
    if start < 0 or stop <= start:
        raise ValueError('Empty preflight window')
    frames, states, maps = (episode[key][None, start:stop] for key in ('images', 'state', 'maps'))
    nbytes = sum(value.numel() * value.element_size() for value in (frames, states, maps))
    if nbytes >= 2_000_000 or states.shape[-1] != 19 or not torch.isfinite(states).all():
        raise ValueError('Invalid 19-channel preflight input or batch exceeds limit')
    frames, states, maps = (value.to(device) for value in (frames, states, maps))
    expected, final = model.sequence(frames, states, maps)
    hidden = model.initial_state(1)
    actions = []
    for i in range(stop - start):
        action, hidden = model(frames[:, i], states[:, i], maps[:, i], hidden)
        actions.append(action)
    actual = torch.stack(actions, dim=1)
    if not all(torch.isfinite(t).all().item() for t in (actual, expected, hidden, final)):
        raise ValueError('Nonfinite action or recurrent state')
    torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(hidden, final, atol=1e-4, rtol=1e-4)
    return dict(start_control=start, stop_control_exclusive=stop, model_input_bytes=nbytes,
                max_action_difference=(actual - expected).abs().max().item(),
                max_hidden_difference=(hidden - final).abs().max().item(),
                actions=actual[0].cpu().tolist())


def source_episode(paths, bank, index, kind):
    manifest = paths.get(kind + '_manifest', paths['data'] / kind / 'manifest.json')
    raw = manifest.read_bytes()
    rows = json.loads(raw)['episodes']
    manifest_sha = sha256(raw).hexdigest()
    bind_records(paths['gps_dataset'], index, kind, rows, manifest_sha)
    # The dense binder authenticates the whole source against its manifest. Only
    # the sampled route needs its full-rate QA physics re-opened for velocity.
    dense_stella_data.bind_dense_records(bank, kind, rows, manifest_sha)
    row = min(rows, key=lambda r: r['route_id'])
    directory = (manifest.parent / row['directory']).resolve(strict=True)
    if not directory.is_relative_to(manifest.parent.resolve()):
        raise ValueError('Recorded route directory escapes source')
    row.update(path=directory / 'data.npz', qa_path=directory / 'qa.npz')
    row['signature'] = signature(row['path'])
    if digest(row['path']) != row['sha256']:
        raise ValueError('Selected recorded episode differs')
    simulator_goal_velocity.bind_velocity_records([row])
    simulator_goal_history.bind_history_records([row])
    row['dataset_contract'] = dense_stella.HISTORY_DATA_CONTRACT
    episode = load_episode(row, map_size=96)
    if digest(manifest) != manifest_sha:
        raise ValueError('Source manifest changed')
    return row, episode, manifest_sha


def run(config_path):
    config = json.loads(config_path.read_bytes())
    if not (config.get('epochs') == 150 and config.get('map_size', 96) == 96 and
            all(config.get(key) is True for key in ('goal_velocity', 'goal_history', 'dense_stella'))):
        raise ValueError('Expected unified 150-epoch map96 recipe')
    paths = {key: Path(value).resolve(strict=True) for key, value in config['inputs'].items()}
    if config['parent_sha256'] != PARENT_SHA256 or digest(paths['parent']) != PARENT_SHA256:
        raise ValueError('Pinned 60.25 parent differs')
    bank = paths.get('dense_maps', config_path.resolve().parent / 'dense-maps')
    bank_id = dense_stella_data.read_identity(bank)
    gps_raw = (paths['gps_dataset'] / 'index.json').read_bytes()
    index = json.loads(gps_raw)
    if (sha256(gps_raw).hexdigest() != config['index_sha256'] or index['sensor'] != simulator_gps.identity()
            or index['contract'] != simulator_gps.DATA_CONTRACT or bank_id['profile'] != dense_stella.DENSE_CONFIG
            or index['catalog_sha256'] != bank_id['catalog_sha256'] or digest(paths['catalog']) != index['catalog_sha256']
            or bank_id['stella'] != {key + '_sha256': digest(paths[key]) for key in ('bridge', 'vocabulary')}):
        raise ValueError('Simulator sensor, catalogue or dense mapper bank differs')
    if not torch.backends.mps.is_available() or os.getenv('PYTORCH_ENABLE_MPS_FALLBACK') == '1':
        raise ValueError('Preflight requires MPS with CPU fallback disabled')
    fresh_map = config.get('fresh_map_encoder', False)
    if fresh_map:
        torch.manual_seed(20261123)
    model = RealSlamPolicy(map_size=96, goal_velocity=True, goal_history=True, dense_maps=True)
    saved = torch.load(paths['parent'], map_location='cpu', weights_only=False)
    if fresh_map:
        from .improved_campaign_recipe import initialize_policy
        initialize_policy(model, saved, fresh_map_encoder=True)
    else:
        load_warmstart(model, saved)
    del saved
    model.to('mps').eval()
    result = dict(schema='unified150-teacher-forced-inference-v1', simulator_only=True,
                  verification='teacher-forced recorded observations; zero GRU state at window start',
                  device='mps', torch_version=str(torch.__version__), parent_sha256=PARENT_SHA256,
                  gps_index_sha256=config['index_sha256'], bank=bank_id, model_contract=model.metadata()['model_contract'],
                  atol=1e-4, rtol=1e-4, sources={})
    for kind in SOURCES:
        row, episode, manifest_sha = source_episode(paths, bank, index, kind)
        start = max(row.get('takeover_step', 0), min(5, row['n'] - 1))
        result['sources'][kind] = dict(route_id=row['route_id'], episode_controls=row['n'],
                                       manifest_sha256=manifest_sha, episode_sha256=row['sha256'],
                                       **compare_window(model, episode, start, 'mps'))
        del episode
    if fresh_map:
        result.update(optimization_recipe='dense19-fresh-map-full-finetune-v1', initialization_seed=20261123,
                      optimizer_steps=0, trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad))
    if 'improved_corrections' in paths:
        from .catalog_collection import load_catalog
        from .improved_campaign_recipe import correction_records
        _, routes = load_catalog(paths['catalog'])
        rows, checksum = correction_records(paths['improved_corrections'], PARENT_SHA256, bank_id['stella'], routes)
        if checksum != config['improved_corrections_sha256']:
            raise ValueError('Training correction manifest differs during forward preflight')
        checks = []
        for row in rows:
            episode = load_episode(row, map_size=96)
            checks.append(dict(route_id=row['route_id'], episode_controls=row['n'],
                               supervised_controls=row['n'] - row['takeover_step'], episode_sha256=row['sha256'],
                               **compare_window(model, episode, row['takeover_step'], 'mps')))
            del episode
        result['sources']['on_policy_recovery'] = dict(manifest_sha256=checksum, episodes=checks)
    if dense_stella_data.read_identity(bank) != bank_id:
        raise ValueError('Dense bank changed during preflight')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Select a new private result path')
    result = run(args.config)
    with os.fdopen(os.open(args.output, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), 'w') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')


if __name__ == '__main__':
    main()
