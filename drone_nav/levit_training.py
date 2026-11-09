"""Bounded Studio-MPS frozen-backbone imitation pilot; not flight evaluation."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import time
import zlib

import numpy as np
import torch
from .levit_control_model import LevitControlPolicy, MODEL_CONTRACT


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def swapouts():
    return int(re.search(r'Swapouts:\s+(\d+)', subprocess.check_output(['vm_stat'], text=True))[1])


def atomic_json(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False))
    tmp.replace(path)


def mount_check():
    rows = subprocess.check_output(['mount'], text=True).splitlines()
    if not any(' on /Volumes/ML_Checkpoints (' in row and 'smbfs' in row for row in rows):
        raise RuntimeError('Actual SMB NAS mount required')


def pooled(model, images):
    x = images.permute(0, 3, 1, 2).contiguous().float() / 255
    f = model.backbone.forward_features((x-model.image_mean)/model.image_std)
    f = f.transpose(1, 2).reshape(-1, 512, 4, 4)
    return torch.nn.functional.avg_pool2d(f, 2).flatten(1)


def chunk(model, data, hidden):
    visual = model.encode(data['images']) if 'images' in data else model.visual(data['features'])
    outputs = []
    for i in range(len(visual)):
        out, hidden = model.forward_encoded(visual[i:i+1], data['state'][i:i+1],
                                           data['previous_actions'][i:i+1], hidden)
        outputs.append(out)
    return torch.cat(outputs), hidden


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--initial', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--nas', type=Path, required=True)
    p.add_argument('--epochs', type=int, default=5)
    p.add_argument('--wall-seconds', type=int, default=3600)
    p.add_argument('--resume', type=Path)
    p.add_argument('--unfreeze-vision', action='store_true')
    p.add_argument('--chunk-size',type=int,default=32)
    p.add_argument('--vision-lr',type=float,default=1e-5)
    args = p.parse_args()
    assert 1 <= args.epochs <= 100 and 300 <= args.wall_seconds <= 28800
    assert args.chunk_size in (32,64,128,256,512)
    assert 0 < args.vision_lr <= 3e-5
    if not torch.backends.mps.is_available() or os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK') != '0':
        raise RuntimeError('Strict MPS required')
    mount_check()
    args.nas = args.nas.resolve()
    if not args.nas.is_relative_to(Path('/Volumes/ML_Checkpoints/drone-model').resolve()):
        raise ValueError('NAS must be under the verified mount')
    args.output.mkdir(parents=True, exist_ok=True)
    if not args.resume and (args.output/'status.json').exists():
        raise RuntimeError('Use a new run directory or explicit resume; never overwrite a run')
    lock = args.output/'run.lock'
    fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    os.write(fd, str(os.getpid()).encode()); os.close(fd)
    start = time.monotonic(); swaps = swapouts()
    def guard():
        if time.monotonic()-start > args.wall_seconds-60:
            raise RuntimeError('Wall budget reached; resume from last complete epoch')
        if swapouts() > swaps:
            raise RuntimeError('New system swapouts; stopped to preserve memory headroom')
    def status(**kw):
        atomic_json(args.output/'status.json', dict(device='mps',elapsed=time.monotonic()-start, **kw))
    try:
        torch.set_num_threads(4)
        torch.manual_seed(20261105); random.seed(20261105); np.random.seed(20261105)
        model = LevitControlPolicy(hover_fraction=4/9).to('mps')
        init = torch.load(args.initial, map_location='cpu', weights_only=False)
        assert init['metadata']['model_contract'] == MODEL_CONTRACT
        model.load_state_dict(init['model']); model.configure_backbone(trainable=args.unfreeze_vision); model.eval()
        identity = {'contract': MODEL_CONTRACT, 'initial_sha256':digest(args.initial),
                    'trainer_sha256':digest(Path(__file__)), 'source_commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
                    'manifests':{s:digest(args.data/s/'manifest.json') for s in ('train','validation')},
                    'model_source_sha256':digest(Path(__file__).with_name('levit_control_model.py')),
                    'contract_source_sha256':digest(Path(__file__).with_name('attitude_contract.py')),
                    'chunk':args.chunk_size if args.unfreeze_vision else 128,'lr':0.0003,
                    'vision_lr':args.vision_lr if args.unfreeze_vision else 0.,'backbone_frozen':not args.unfreeze_vision}
        assert identity['manifests'] == {'train':'bdd9ad0c62fce4d56bddd3fb88ef64ca0d5fb7b8f0aff6c270e3ccf73a9aae57', 'validation':'04a5c765572c0de182b7bca6f5381af6611f39c90af4847e5d441d1315ad6317'}, 'Requires the independently audited dataset'
        datasets = {}; seeds = set()
        # Cache only the immutable pretrained spatial features, not trainable projections.
        for split in ('train','validation'):
            manifest = json.loads((args.data/split/'manifest.json').read_text())
            assert manifest['status'] == 'complete' and manifest['split'] == split
            episodes = []
            for j, rec in enumerate(manifest['episodes']):
                guard()
                assert rec['eligible_for_training'] and rec['seed'] not in seeds
                seeds.add(rec['seed'])
                path = args.data/split/rec['directory']/'arrays.npz'
                assert digest(path) == rec['files']['arrays.npz']['sha256']
                with np.load(path, allow_pickle=False) as arrays:
                    images = arrays['frames']
                    data = {k:torch.from_numpy(arrays[k].copy()) for k in ('state','previous_actions','actions')}
                    if args.unfreeze_vision:
                        data['compressed_images'] = zlib.compress(images.tobytes(),level=1)
                        data['image_shape'] = images.shape
                    else:
                        with torch.no_grad():
                            features = torch.cat([pooled(model, torch.from_numpy(images[k:k+64]).to('mps')).cpu()
                                                  for k in range(0,len(images),64)])
                            if j == 0:
                                raw = model.encode(torch.from_numpy(images[:2]).to('mps'))
                                torch.testing.assert_close(model.visual(features[:2].to('mps')),raw,rtol=1e-4,atol=1e-5)
                        data['features'] = features
                    assert all(torch.isfinite(v).all() for v in data.values() if isinstance(v,torch.Tensor))
                    episodes.append(data)
                status(stage='encoding',split=split,episodes_done=j+1,episodes_total=len(manifest['episodes']))
            datasets[split] = episodes
        groups=[{'params':[p for n,p in model.named_parameters() if not n.startswith('backbone.') and p.requires_grad],'lr':3e-4}]
        if args.unfreeze_vision: groups.append({'params':list(model.backbone.parameters()),'lr':args.vision_lr})
        optimizer = torch.optim.AdamW(groups,weight_decay=1e-4)
        def episode(split,index):
            data=datasets[split][index]
            if not args.unfreeze_vision:return data
            images=np.frombuffer(zlib.decompress(data['compressed_images']),dtype=np.uint8).reshape(data['image_shape']).copy()
            return {**{k:v for k,v in data.items() if isinstance(v,torch.Tensor)},'images':torch.from_numpy(images)}
        first_epoch = 1
        def checkpoint(epoch):
            return {'model':model.state_dict(),'optimizer':optimizer.state_dict(),'identity':identity,
                    'epoch':epoch,'torch_rng':torch.get_rng_state(),'mps_rng':torch.mps.get_rng_state(),
                    'python_rng':random.getstate(),'numpy_rng':np.random.get_state(),'trained':epoch>0,
                    'metadata':init['metadata']}
        if args.resume:
            saved = torch.load(args.resume,map_location='cpu',weights_only=False)
            assert saved['identity'] == identity
            model.load_state_dict(saved['model']); optimizer.load_state_dict(saved['optimizer'])
            torch.set_rng_state(saved['torch_rng']); torch.mps.set_rng_state(saved['mps_rng'])
            random.setstate(saved['python_rng']); np.random.set_state(saved['numpy_rng'])
            first_epoch = saved['epoch']+1
        # Real update + exact save/load continuation preflight on a short sequence.
        import copy
        initial_state = copy.deepcopy(checkpoint(first_epoch-1))
        data = {k:v[:32].to('mps') for k,v in episode('train',0).items()}
        def update():
            optimizer.zero_grad(set_to_none=True)
            pred,_ = chunk(model,data,model.initial_state(1))
            loss = (pred-data['actions']).square().mean(); loss.backward()
            assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
            optimizer.step(); return float(loss.detach().cpu())
        model.train(); before = model.control[-1].weight.detach().clone()
        vision_parameter=next(model.backbone.parameters());vision_before=vision_parameter.detach().clone()
        update()
        if args.unfreeze_vision: assert not torch.equal(vision_before,vision_parameter), 'Vision weights did not update'
        assert not torch.equal(before,model.control[-1].weight)
        proof_path=args.output/'resume-preflight.pt'; torch.save(checkpoint(first_epoch-1),proof_path)
        expected_loss=update(); expected=copy.deepcopy(model.state_dict())
        saved=torch.load(proof_path,map_location='cpu',weights_only=False)
        model.load_state_dict(saved['model']);optimizer.load_state_dict(saved['optimizer'])
        torch.set_rng_state(saved['torch_rng']); torch.mps.set_rng_state(saved['mps_rng'])
        random.setstate(saved['python_rng']); np.random.set_state(saved['numpy_rng'])
        observed_loss=update()
        for k,v in expected.items(): torch.testing.assert_close(v,model.state_dict()[k],rtol=1e-5,atol=1e-6)
        assert abs(expected_loss-observed_loss)<1e-6
        model.load_state_dict(initial_state['model']);optimizer.load_state_dict(initial_state['optimizer'])
        torch.set_rng_state(initial_state['torch_rng']);torch.mps.set_rng_state(initial_state['mps_rng'])
        random.setstate(initial_state['python_rng']);np.random.set_state(initial_state['numpy_rng'])
        atomic_json(args.output/'preflight.json',{'passed':True,'resume_loss':observed_loss,'identity':identity})
        del expected, saved, initial_state
        guard()
        for epoch in range(first_epoch,args.epochs+1):
            epoch_metrics={}
            for split in ('train','validation'):
                model.train(split=='train'); order=list(range(len(datasets[split])))
                if split=='train': random.shuffle(order)
                squared=np.zeros(4); count=0
                for episode_index,index in enumerate(order):
                    data=episode(split,index); hidden=model.initial_state(1)
                    for offset in range(0,len(data['actions']),identity['chunk']):
                        guard()
                        batch={k:v[offset:offset+identity['chunk']].to('mps') for k,v in data.items()}
                        with torch.set_grad_enabled(split=='train'):
                            prediction,hidden=chunk(model,batch,hidden)
                            errors=(prediction-batch['actions']).square()
                            loss=errors.mean()
                            if not torch.isfinite(loss): raise RuntimeError('Non-finite loss')
                            if split=='train':
                                optimizer.zero_grad(set_to_none=True);loss.backward()
                                norm=torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],1.,error_if_nonfinite=True)
                                optimizer.step()
                            hidden=hidden.detach()
                        squared+=errors.detach().sum(0).cpu().numpy();count+=len(prediction)
                    status(stage='training' if split=='train' else 'validation',epoch=epoch,epochs=args.epochs,
                           episodes_done=episode_index+1,episodes_total=len(order),mse=float(squared.sum()/(count*4)))
                epoch_metrics[split]={'mse':float(squared.sum()/(count*4)),'rmse_per_action':np.sqrt(squared/count).tolist(),'frames':count}
            guard(); mount_check()
            destination=args.output/f'epoch-{epoch:03d}.pt';tmp=destination.with_suffix('.tmp')
            torch.save(checkpoint(epoch),tmp);tmp.replace(destination)
            args.nas.mkdir(parents=True,exist_ok=True)
            mirror=args.nas/destination.name;partial=mirror.with_suffix('.partial')
            shutil.copyfile(destination,partial)
            assert digest(destination)==digest(partial);partial.replace(mirror)
            record={'epoch':epoch,'metrics':epoch_metrics,'checkpoint_sha256':digest(destination),'nas_verified':True,'new_swapouts':swapouts()-swaps}
            atomic_json(args.output/f'epoch-{epoch:03d}.json',record)
            shutil.copyfile(args.output/f'epoch-{epoch:03d}.json',args.nas/f'epoch-{epoch:03d}.json')
            print(json.dumps(record),flush=True)
        status(stage='complete',epoch=args.epochs,epochs=args.epochs)
    except Exception as exc:
        status(stage='stopped',reason=str(exc));raise
    finally:
        lock.unlink(missing_ok=True)


if __name__=='__main__': main()
