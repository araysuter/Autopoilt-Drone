"""Compare policy actions on recorded validation observations; actions are never executed."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from . import simulator_goal_history, simulator_goal_velocity, simulator_gps
from .attitude_collection import atomic_json, file_hash
from .dense_stella_data import load_dense_maps
from .openvins_goal_qualification import VALIDATION_BASELINES
from .openvins_policy_stream import CONTRACT
from .real_slam_async_flights import mps_setup
from .simulator_input_ablation import weights


@torch.inference_mode()
def predict_pair(model, images, maps, states):
    hidden = model.initial_state(2)
    device = next(model.parameters()).device
    prediction = []
    for start in range(0, len(images), 16):
        sl = slice(start, start+16)
        rgb = model.encode(torch.from_numpy(images[sl]).to(device))
        mapped = model.encode_map(torch.from_numpy(maps[sl]).to(device))
        inputs = torch.from_numpy(states[sl]).to(device)
        for i in range(len(rgb)):
            action, hidden = model.forward_encoded(rgb[i:i+1].expand(2,-1), inputs[i], mapped[i:i+1].expand(2,-1), hidden)
            prediction.append(action.cpu().numpy())
    result = np.stack(prediction)
    if result.shape != (len(images), 2, 3) or not np.isfinite(result).all():
        raise ValueError('Invalid paired actions')
    return result


def run(args):
    mps_setup()
    cfg = json.loads(args.config.read_bytes())
    paths = {k: Path(v) for k,v in cfg['inputs'].items()}
    model, weight_receipt = weights(args, cfg, paths)
    validation = paths['data'] / 'validation'
    manifest_file = validation / 'manifest.json'
    manifest = json.loads(manifest_file.read_bytes())
    records = {r['route_id']: r for r in manifest['episodes']}
    gps_index_file = paths['gps_dataset'] / 'index.json'
    if file_hash(gps_index_file) != cfg['index_sha256']:
        raise ValueError('GPS index differs from registered source')
    gps_index = json.loads(gps_index_file.read_bytes())['sources']['validation']
    bank_index = json.loads((args.bank / 'index.json').read_bytes())
    bank_cfg = bank_index['config']
    from .dense_stella import DENSE_CONFIG
    if (bank_cfg['profile'] != DENSE_CONFIG or bank_cfg['sources']['validation'] != file_hash(manifest_file)
            or gps_index['manifest_sha256'] != file_hash(manifest_file) or manifest['split'] != 'validation'):
        raise ValueError('Mismatched validation dataset or mapper')
    args.output.mkdir(parents=True, exist_ok=False, mode=0o700)
    result = dict(**weight_receipt, kind='fixed-recording policy action comparison', split='validation',
                  closed_loop=False, optimizer_steps=0, model=model.metadata(), routes={},
                  gps_index_sha256=file_hash(gps_index_file), dense_index_sha256=file_hash(args.bank/'index.json'),
                  metric='mean absolute difference in normalized control units, axes body-x, body-y and yaw')
    for rid in VALIDATION_BASELINES:
        row = records[rid]
        source, audit = (validation/rid/(k+'.npz') for k in ('data','qa'))
        dense = args.bank/'validation'/(rid+'.npz')
        gps_path = paths['gps_dataset']/'validation'/(rid+'.npy')
        exported = args.streams/rid/'state19-diagnostic.npz'
        capture = json.loads((args.streams/rid/'metadata.json').read_bytes())
        entry = bank_index['episodes']['validation'][rid]
        if (capture['route_id'] != rid or capture['source_sha256'] != {'data.npz':row['sha256'],'qa.npz':row['qa_sha256']}
                or file_hash(source) != row['sha256'] or file_hash(audit) != row['qa_sha256']
                or file_hash(dense) != entry['sha256'] or entry['identity']['data_sha256'] != row['sha256']
                or file_hash(gps_path) != gps_index['episodes'][rid]['sha256']):
            raise ValueError(f'Source mismatch for {rid}')
        with np.load(source, allow_pickle=False) as data, np.load(audit, allow_pickle=False) as qa:
            frames, imu, targets, t = (data[k] for k in ('frames','state','actions','timestamps'))
            pre = qa['physics_state'][:-1:12]
        gps = np.load(gps_path, allow_pickle=False)
        h = simulator_goal_history.ExposureHistory()
        full = np.column_stack((simulator_gps.policy_state(imu,gps),
                                simulator_goal_velocity.from_gps(gps,pre[:,9],pre[:,10:13]),
                                np.stack([h.update(s,g) for s,g in zip(t,gps,strict=True)])))
        with np.load(exported, allow_pickle=False) as vio:
            observed, available = vio['state'], vio['available']
            if (str(vio['contract']) != CONTRACT or str(vio['purpose']) != 'diagnostic'
                    or not np.array_equal(t,vio['timestamps']) or observed.shape != full.shape
                    or not np.array_equal(observed[:,3:8],imu[:,3:8])
                    or not np.array_equal(observed[:,9:12],imu[:,9:12]) or not np.isfinite(observed).all()):
                raise ValueError('OpenVINS observations differ from captured timestamps or IMU')
        predictions = predict_pair(model,frames,load_dense_maps(dense),np.stack((full,observed),axis=1))
        a,b = predictions[:,0], predictions[:,1]
        np.savez_compressed(args.output/(rid+'.npz'), timestamps=t, full=a, openvins=b, expert=targets,
                            openvins_available=available)
        result['routes'][rid] = dict(frames=len(t), available=int(available.sum()), state_sha256=file_hash(exported),
                control_delta_mae=np.abs(a-b).mean(0).tolist(), full_expert_mae=np.abs(a-targets).mean(0).tolist(),
                openvins_expert_mae=np.abs(b-targets).mean(0).tolist())
        atomic_json(args.output/'summary.json',result)
        print(json.dumps({rid:result['routes'][rid]}),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('config','bank','streams','output'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--checkpoint',type=Path)
    p.add_argument('--checkpoint-sha256')
    args=p.parse_args()
    if bool(args.checkpoint)!=bool(args.checkpoint_sha256):
        p.error('Supply both checkpoint arguments')
    run(args)


if __name__=='__main__':
    main()
