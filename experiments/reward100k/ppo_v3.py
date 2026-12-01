"""Synchronous recurrent PPO with frozen visual features and live independent Stella flights."""
import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import copy
import fcntl
import hashlib
import json
import multiprocessing as mp
import os
import platform
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.distributions import Normal, kl_divergence
from drone_nav.real_slam_model import RealSlamPolicy
from drone_nav.attitude_collection import file_hash

from ppo_v3_env import worker
import reward_v3

CONTRACT = 'live-stella-ppo-v3'
CAMERA_CONTRACT = 'camera-map-ppo-wide-rgb-dual-depth-stella-v1'
LIDAR_CONTRACT = 'live-stella-planar-lidar-residual-ppo-v1'


def action_contract(cfg):
    if cfg.action_prior == 'none':
        return dict(contract=CONTRACT, action_prior='none')
    if cfg.action_prior == 'camera-map':
        return dict(contract=CAMERA_CONTRACT, action_prior='camera-map', residual_scale=cfg.residual_scale,
                    depth_interval=cfg.depth_interval, depth_profile='full90+center60-pinhole',
                    navigation_source='causal-metric-rgbd-stella', policy_rgb='full-fov')
    from range_control import CONTRACT as sensor_contract, RESIDUAL_CONTRACT
    return dict(contract=LIDAR_CONTRACT, action_prior='lidar', sensor_contract=sensor_contract,
                residual_contract=RESIDUAL_CONTRACT, residual_scale=cfg.residual_scale)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', required=True, type=Path)
    p.add_argument('--routes', type=Path, default=Path('data/reward-training-routes.json'))
    p.add_argument('--bridge', default='linux-stella/run-bridge')
    p.add_argument('--bridge-helper',type=Path,help='Optional separately installed native executable used by the bridge launcher, for provenance')
    p.add_argument('--vocabulary', default='linux-stella/orb_vocab.fbow')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--device', choices=['cuda','mps','cpu'], required=True)
    p.add_argument('--action-prior',choices=('none','lidar','camera-map'),default='none')
    p.add_argument('--depth-weights',type=Path,help='Pinned local snapshot for the metric depth backend')
    p.add_argument('--depth-interval',type=int,default=4)
    p.add_argument('--wall-hours',type=float,help='Wall budget including interruptions; finish at the next completed rollout')
    p.add_argument('--resume',action='store_true',help='Restore latest optimizer/learner checkpoint; reset flights explicitly')
    p.add_argument('--advanced-routes',type=Path,help='Training-only expansion eligible after a verified original-20 gate')
    p.add_argument('--residual-scale',type=float,default=.1,help='Per-axis correction as a fraction of full control range')
    p.add_argument('--start-method',choices=('spawn','forkserver'),
                   default='spawn' if sys.platform=='darwin' else 'forkserver')
    p.add_argument('--seed', type=int, default=415)
    p.add_argument('--streams', type=int, default=16)
    p.add_argument('--rollout', type=int, default=128, help='Control steps per stream at each full collection')
    budget = p.add_mutually_exclusive_group(required=True)
    budget.add_argument('--steps', type=int, help='Exact fresh transitions summed across streams')
    budget.add_argument('--cycles', type=int)
    p.add_argument('--passes', type=int, default=3)
    p.add_argument('--sequence', type=int, default=16)
    p.add_argument('--sequences-per-minibatch', type=int, default=4)
    p.add_argument('--max-episode-steps', type=int, default=3600)
    p.add_argument('--advanced-episode-steps', type=int, default=5200)
    p.add_argument('--checkpoint-every', type=int, default=25)
    p.add_argument('--starts', choices=['mixed','full','suffix','recovery','fixed'], default='mixed')
    p.add_argument('--route-ids', nargs='+')
    p.add_argument('--exit-cost','--exit-penalty', type=float, default=10., help='Positive magnitude')
    p.add_argument('--collision-cost', type=float, default=10.)
    p.add_argument('--gamma', type=float, default=.9995)
    p.add_argument('--gae-lambda', type=float, default=.97)
    p.add_argument('--actor-lr', type=float, default=1e-5)
    p.add_argument('--critic-lr', type=float, default=3e-4)
    p.add_argument('--critic-warmup-passes', type=int, default=2, help='Value-head-only passes before the first actor update')
    p.add_argument('--reference-kl-weight', type=float, default=.001)
    p.add_argument('--target-kl', type=float, default=.02)
    p.add_argument('--clip', type=float, default=.2)
    cfg = p.parse_args()
    if cfg.cycles is not None: cfg.steps = cfg.cycles*cfg.rollout*cfg.streams
    if cfg.depth_interval < 1 or (cfg.wall_hours is not None and cfg.wall_hours<=0):
        p.error('Depth interval and wall budget must be positive')
    if cfg.action_prior=='camera-map' and not cfg.depth_weights:
        p.error('Camera map requires a pinned local depth snapshot')
    if cfg.advanced_routes and cfg.advanced_episode_steps<5000:
        p.error('Expanded routes require a horizon of at least 250 simulator seconds')
    if cfg.advanced_routes and cfg.action_prior!='camera-map':
        p.error('Advanced-course gate requires the camera experiment contract')
    if min(cfg.steps,cfg.rollout,cfg.streams,cfg.passes,cfg.sequence,cfg.sequences_per_minibatch,
           cfg.max_episode_steps,cfg.checkpoint_every)<1:
        p.error('Budget, buffer sizes and intervals must be positive')
    if not (0<cfg.gamma<1 and 0<cfg.gae_lambda<=1 and 0<cfg.clip<1 and cfg.reference_kl_weight>=0 and cfg.target_kl>0):
        p.error('Invalid PPO hyperparameters')
    if not 0<cfg.residual_scale<=1:
        p.error('Residual scale must be positive and at most one')
    if cfg.critic_warmup_passes<0:
        p.error('Critic warm-up passes must be nonnegative')
    if min(cfg.exit_cost,cfg.collision_cost,cfg.actor_lr,cfg.critic_lr)<=0:
        p.error('Penalties and learning rates must be positive')
    return cfg


def write_json(path, payload):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(payload,indent=2,allow_nan=False)+'\n')
    tmp.replace(path)


def receive(pipe):
    value=pipe.recv()
    if isinstance(value,dict):
        raise RuntimeError(value['worker_error'])
    return value


def dist(mean, logstd):
    return Normal(torch.atanh(mean.clamp(-.99999,.99999)),logstd.exp())


def advantages(rewards, values, ends, timeout_values, bootstrap, gamma, lam):
    """Trace cuts on any reset. Only a time-limit transition bootstraps at reset."""
    result = np.empty(len(rewards), dtype=np.float32)
    gae = 0.
    for i in reversed(range(len(rewards))):
        future = timeout_values[i] if ends[i] else bootstrap
        delta = rewards[i]+gamma*future-values[i]
        gae = delta + (0. if ends[i] else gamma*lam*gae)
        result[i], bootstrap = gae, values[i]
    return result


@dataclass
class Step:
    hidden: torch.Tensor
    value_features: torch.Tensor
    feature: torch.Tensor
    state: torch.Tensor
    raster: torch.Tensor
    sample: torch.Tensor
    old_logprob: torch.Tensor
    ref_mean: torch.Tensor
    value: float
    reward: float
    end: bool
    timeout_value: float = 0.
    advantage: float = 0.
    target: float = 0.
    action_applied: bool = True


class Learner:
    def __init__(self, cfg):
        self.cfg=cfg
        self.first_rollout=True
        self.model=RealSlamPolicy(map_size=96, gps_goal=True, goal_velocity=True, goal_history=True, dense_maps=True)
        saved=torch.load(cfg.checkpoint,map_location='cpu',weights_only=False)
        self.model.load_state_dict(saved['model'],strict=True)
        contract=action_contract(cfg)
        if cfg.action_prior=='camera-map' and saved.get('contract')==LIDAR_CONTRACT:
            if saved['residual_scale']!=cfg.residual_scale:
                raise ValueError('Camera residual warm start has a different scale')
        elif saved.get('contract') in (CAMERA_CONTRACT,LIDAR_CONTRACT):
            if any(saved.get(k)!=v for k,v in contract.items()):
                raise ValueError('Range residual checkpoint requires its original sensor and action scale')
        elif cfg.action_prior in ('lidar','camera-map'):
            # A direct velocity policy is not a trained residual. Preserve its visual encoder,
            # map and recurrent features, but begin at the deterministic controller.
            output=self.model.control[-1]
            nn.init.zeros_(output.weight)
            nn.init.zeros_(output.bias)
        self.model.backbone.requires_grad_(False)
        self.model.visual.requires_grad_(False)
        self.model.to(cfg.device).eval()
        self.reference=copy.deepcopy(self.model)
        del self.reference.backbone, self.reference.visual
        self.reference.requires_grad_(False)
        self.critic=nn.Linear(512,1).to(cfg.device)
        self.reward_sha=file_hash(reward_v3.__file__)
        reward_identity=dict(contract=contract['contract'], reward_contract=reward_v3.CONTRACT, reward_sha256=self.reward_sha,
                             gamma=cfg.gamma, exit_cost=cfg.exit_cost, collision_cost=cfg.collision_cost)
        if all(saved.get(key)==value for key,value in reward_identity.items()):
            self.critic.load_state_dict(saved['critic'])
        else:
            nn.init.zeros_(self.critic.weight)
            nn.init.zeros_(self.critic.bias)
        self.logstd=nn.Parameter(saved.get('logstd',torch.full((3,),-2.)).detach().to(cfg.device).clone())
        self.ref_logstd=self.logstd.detach().clone()
        self.actor=[p for p in self.model.parameters() if p.requires_grad]+[self.logstd]
        self.opt=torch.optim.AdamW([{'params':self.actor,'lr':cfg.actor_lr},
                                    {'params':self.critic.parameters(),'lr':cfg.critic_lr}])
        self.minibatch_rng=np.random.default_rng(cfg.seed)
        self.probe=None

    def inputs(self, observations):
        return [torch.from_numpy(np.stack(items)).to(self.cfg.device) for items in zip(*(o[:3] for o in observations))]

    @torch.no_grad()
    def values(self, obs, hidden):
        x,state,raster=self.inputs(obs)
        _,h=self.model.forward_encoded(self.model.encode(x),state,self.model.encode_map(raster),hidden)
        return self.critic(h).flatten().cpu().tolist()

    @torch.no_grad()
    def act(self, obs, h, ref_h):
        x,state,raster=self.inputs(obs)
        features=self.model.encode(x)
        mean,h_new=self.model.forward_encoded(features,state,self.model.encode_map(raster),h)
        ref_mean,ref_new=self.reference.forward_encoded(features,state,self.reference.encode_map(raster),ref_h)
        old=dist(mean,self.logstd)
        sample=old.sample()
        return (sample.tanh().cpu().numpy(), h_new, ref_new, features, state, raster,
                sample,old.log_prob(sample).sum(-1),ref_mean,self.critic(h_new).flatten().cpu().tolist())

    @torch.no_grad()
    def visual_probe(self, rows):
        # The same exposures and hidden states are reused for the whole run.
        if self.probe is None:
            sampled=[rows[i] for i in np.linspace(0,len(rows)-1,min(32,len(rows)),dtype=int)]
            self.probe=tuple(torch.stack([getattr(r,k) for r in sampled]) for k in ('feature','state','raster','hidden'))
        f,s,m,h=self.probe
        maps=self.model.encode_map(m)
        usual,_=self.model.forward_encoded(f,s,maps,h)
        swapped,_=self.model.forward_encoded(torch.roll(f,max(1,len(f)//2),0),s,maps,h)
        return dict(samples=len(f),rms_normalized_action=(swapped-usual).square().mean().sqrt().item(),
                    mean_normalized_outputs=usual.mean(0).tolist(),
                    fraction_saturated_outputs=(usual.abs()>.98).float().mean().item())

    def update(self, lanes, boot, roles):
        cfg=self.cfg
        chunks=defaultdict(list)
        for lane,after in zip(lanes,boot):
            adv=advantages([r.reward for r in lane],[r.value for r in lane],[r.end for r in lane],
                           [r.timeout_value for r in lane],after,cfg.gamma,cfg.gae_lambda)
            for row,a in zip(lane,adv):
                row.advantage=float(a)
                row.target=row.value+row.advantage
            for t in range(0,len(lane),cfg.sequence):
                group=lane[t:t+cfg.sequence]
                chunks[len(group)].append(group)
        all_rows=[r for lane in lanes for r in lane]
        acted = [r.advantage for r in all_rows if r.action_applied]
        a=np.asarray(acted or [0.])
        targets=np.asarray([r.target for r in all_rows])
        v=np.asarray([r.value for r in all_rows])
        explained=float(1-np.var(targets-v)/np.var(targets)) if targets.var()>1e-10 else None
        by_mode={}
        for name in sorted(set(roles)):
            rows=[r for role,lane in zip(roles,lanes) if name==role for r in lane]
            if not rows:
                continue
            actual=np.array([r.target for r in rows])
            est=np.array([r.value for r in rows])
            by_mode[name]=dict(transitions=len(rows),value_rmse=float(np.mean((actual-est)**2)**.5),
                               explained_variance=float(1-np.var(actual-est)/actual.var()) if actual.var()>1e-10 else None)
        probe_before=self.visual_probe(all_rows)
        center,scale=float(a.mean()),max(float(a.std()),1e-8)
        for row in all_rows:
            row.advantage=(row.advantage-center)/scale
        warmups=0
        if self.first_rollout and cfg.critic_warmup_passes:
            # Fit the newly initialized value head to the frozen rollout before changing any action.
            frozen_h=torch.stack([r.value_features for r in all_rows])
            returns=torch.as_tensor(targets,device=cfg.device,dtype=torch.float32)
            for _ in range(cfg.critic_warmup_passes):
                for idx in np.array_split(self.minibatch_rng.permutation(len(returns)), max(1,(len(returns)+255)//256)):
                    mask=torch.as_tensor(idx,device=cfg.device)
                    estimate=self.critic(frozen_h[mask]).flatten()
                    loss=nn.functional.smooth_l1_loss(estimate,returns[mask])
                    self.opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.critic.parameters(),1.,error_if_nonfinite=True)
                    self.opt.step()
                    warmups+=1
        self.first_rollout=False
        metrics=Counter()
        count=updates=0
        stopped=False
        for _ in range(cfg.passes):
            batches=[]
            for seqs in chunks.values():
                self.minibatch_rng.shuffle(seqs)
                batches.extend(seqs[i:i+cfg.sequences_per_minibatch] for i in range(0,len(seqs),cfg.sequences_per_minibatch))
            self.minibatch_rng.shuffle(batches)
            for batch in batches:
                metrics_batch=self.minibatch(batch)
                size=len(batch)*len(batch[0])
                if metrics_batch is None:
                    stopped=True
                    break
                for k,val in metrics_batch.items():
                    metrics[k]+=val*size
                count+=size
                updates+=1
            if stopped:break
        return {**{k:v/max(count,1) for k,v in metrics.items()},'gradient_updates':updates,'critic_warmup_updates':warmups,
                'kl_early_stop':stopped,'explained_variance_before':explained,'prefit_values_by_mode':by_mode,
                'fixed_rgb_substitution_before':probe_before,'fixed_rgb_substitution_after':self.visual_probe(all_rows),
                'action_std_latent':self.logstd.detach().exp().cpu().tolist()}

    def minibatch(self,batch):
        cfg=self.cfg
        n,t=len(batch),len(batch[0])
        rows=[r for lane in batch for r in lane]
        def stack(name):
            data=torch.stack([getattr(r,name) for r in rows])
            return data.reshape(n,t,*data.shape[1:])
        def numbers(name):
            return torch.tensor([getattr(r,name) for r in rows],device=cfg.device).reshape(n,t)
        features,state=stack('feature'),stack('state')
        maps=self.model.encode_map(torch.stack([r.raster for r in rows])).reshape(n,t,-1)
        ends=numbers('end')
        h=torch.stack([lane[0].hidden for lane in batch])
        means,values=[],[]
        for j in range(t):
            mu,h=self.model.forward_encoded(features[:,j],state[:,j],maps[:,j],h)
            means.append(mu)
            # A freshly fitted critic must not overwrite the inherited actor representation.
            values.append(self.critic(h.detach()).squeeze(-1))
            h=h*(~ends[:,j,None])
        current=dist(torch.stack(means,1),self.logstd)
        ref=dist(stack('ref_mean'),self.ref_logstd)
        logratio=current.log_prob(stack('sample')).sum(-1)-stack('old_logprob')
        ratio=logratio.exp()
        eligible=numbers('action_applied').float()
        def policy_mean(values):
            return (values*eligible).sum()/eligible.sum().clamp_min(1)
        approx_kl=policy_mean(ratio-1-logratio)
        if not torch.isfinite(approx_kl):
            raise FloatingPointError('Nonfinite PPO ratio')
        if approx_kl.item()>1.5*cfg.target_kl:
            return None
        a=numbers('advantage')
        policy_loss=-policy_mean(torch.minimum(ratio*a,ratio.clamp(1-cfg.clip,1+cfg.clip)*a))
        value_loss=nn.functional.smooth_l1_loss(torch.stack(values,1),numbers('target'))
        ref_kl=policy_mean(kl_divergence(current,ref).sum(-1))
        loss=policy_loss+value_loss+cfg.reference_kl_weight*ref_kl
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.actor,1.,error_if_nonfinite=True)
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(),1.,error_if_nonfinite=True)
        if not torch.any(eligible):
            # Decoupled weight decay and Adam momentum must not move an actor
            # on steps where the observer blocked every sampled command.
            for parameter in self.actor:
                parameter.grad = None
        self.opt.step()
        return dict(approx_kl=approx_kl.item(),reference_kl=ref_kl.item(),
                    clip_fraction=policy_mean(((ratio-1).abs()>cfg.clip).float()).item(),value_loss=value_loss.item(),
                    policy_loss=policy_loss.item(),latent_entropy=policy_mean(current.entropy().sum(-1)).item())

    def save(self,cycle,steps,destination,identity):
        temp=destination.with_suffix('.tmp')
        torch.save(dict(**action_contract(self.cfg),cycle=cycle,training_steps=steps,model=self.model.state_dict(),
                        critic=self.critic.state_dict(),optimizer=self.opt.state_dict(),logstd=self.logstd.detach().cpu(),
                        gamma=self.cfg.gamma,exit_cost=self.cfg.exit_cost,collision_cost=self.cfg.collision_cost,
                        reward_contract=reward_v3.CONTRACT,reward_sha256=self.reward_sha,experiment_id=identity),temp)
        temp.replace(destination)


def stream_roles(cfg):
    if cfg.starts!='mixed':
        return [cfg.starts]*cfg.streams
    if cfg.streams<3:
        raise ValueError('Mixed launch coverage needs at least three streams; select a single --starts mode for a smaller run')
    # Keep about two thirds of the *transitions* on full launches regardless of timeouts.
    specialist=max(1,round(cfg.streams/6))
    return ['full']*(cfg.streams-2*specialist)+['suffix']*specialist+['recovery']*specialist


def collect(learner, cfg, count, conns, obs, hidden, ref_hidden, roles):
    lanes=[[] for _ in conns]
    summaries=[]
    totals, samples, tracked, pose_status, applied_by_mode=Counter(),Counter(),Counter(),Counter(),Counter()
    while count:
        n=min(count,len(conns))
        result=learner.act(obs[:n],hidden[:n],ref_hidden[:n])
        cmd,hnew,rnew,features,states,rasters,latent,lp,ref,values=result
        for pipe,action in zip(conns,cmd):
            pipe.send(action)
        timeout_ids,finals=[],[]
        for i in range(n):
            terms,outcome,timeout_obs,summary=receive(conns[i])
            row=Step(hidden[i].clone(),hnew[i].clone(),features[i],states[i],rasters[i],latent[i],lp[i],ref[i],
                     values[i],sum(terms.values()),outcome is not None)
            row.action_applied = bool(obs[i][4]) if len(obs[i])>4 else True
            applied_by_mode[roles[i]]+=int(row.action_applied)
            lanes[i].append(row)
            if timeout_obs is not None:
                assert outcome=='timeout'
                timeout_ids.append(i)
                finals.append(timeout_obs)
            if summary is not None:
                summaries.append(summary)
            if len(obs[i])>5:
                pose_status[obs[i][5]]+=1
            samples[roles[i]]+=1
            tracked[roles[i]]+=int(obs[i][3]=='tracked')
            totals.update(terms)
        if finals:
            for i,value in zip(timeout_ids,learner.values(finals,hnew[timeout_ids])):
                lanes[i][-1].timeout_value=value
        for i in range(n):
            if lanes[i][-1].end:
                hnew[i].zero_()
                rnew[i].zero_()
            obs[i]=receive(conns[i])
        hidden[:n]=hnew
        ref_hidden[:n]=rnew
        count-=n
    boot=learner.values(obs,hidden)
    return lanes,boot,dict(finished_episodes=summaries,reward_terms_sum=dict(totals),mode_transitions=dict(samples),
                            tracked_transitions=dict(tracked),pose_status=dict(pose_status),policy_applied_steps=sum(applied_by_mode.values()),
                            policy_applied_by_mode=dict(applied_by_mode),end_counts=dict(Counter(r['outcome'] for r in summaries)))


def train(cfg):
    if cfg.device=='cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA device unavailable')
    if cfg.device=='mps' and not torch.backends.mps.is_available():
        raise RuntimeError('MPS device unavailable')
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    torch.set_num_threads(1)
    if cfg.device=='cuda':
        torch.cuda.manual_seed_all(cfg.seed)
        torch.backends.cudnn.benchmark=False
        torch.backends.cudnn.deterministic=True
    roles=stream_roles(cfg)
    routes=json.loads(cfg.routes.read_text())['routes']
    if not routes or any(r['split']!='train' or not r['trainingEligible'] for r in routes):
        raise ValueError('Route file must contain training-eligible training layouts only')
    if cfg.starts!='fixed' and any(str(r['scenario']).startswith('terminal-smoke') for r in routes):
        raise ValueError('Diagnostic terminal-smoke routes require --starts fixed')
    if cfg.route_ids:
        routes=[r for r in routes if r['id'] in cfg.route_ids]
        if set(cfg.route_ids)!={r['id'] for r in routes}:
            raise ValueError('One or more requested training IDs are missing')
    if len(routes)!=len({r['id'] for r in routes}):
        raise ValueError('Route IDs must be unique')
    for path in [cfg.checkpoint,cfg.routes,Path(cfg.bridge),Path(cfg.vocabulary)]:
        if not path.is_file():
            raise FileNotFoundError(path)
    # This is a new experiment; never overwrite a previous run or an initializer.
    if cfg.resume:
        if not (cfg.output/'latest.pt').is_file() or (cfg.output/'final.json').is_file():
            raise ValueError('Resume needs an unfinished run with a saved checkpoint')
    else:
        cfg.output.mkdir(parents=True,exist_ok=False)
    config={k:str(v) if isinstance(v,Path) else v for k,v in vars(cfg).items()}
    source=Path(__file__).resolve().parent
    files=['ppo_v3.py','ppo_v3_env.py','reward_v3.py','launch_setback.py']
    config.pop('resume',None)
    if cfg.action_prior in ('lidar','camera-map'):files.append('range_control.py')
    if cfg.action_prior=='camera-map':
        files.extend(['camera_ppo_observer.py','camera_depth_fusion.py','camera_map_prior.py'])
        config['depth_weights_sha256']={p:file_hash(cfg.depth_weights/p) for p in ('model.safetensors','config.json','preprocessor_config.json')}
    if cfg.advanced_routes:
        config['advanced_routes_sha256']=file_hash(cfg.advanced_routes)
        files.extend(['camera_curriculum_gate.py','long_courses.py'])
    source_sha256={name:file_hash(source/name) for name in files}
    from drone_nav.dense_stella import DENSE_CONFIG
    from drone_nav import visual_slam
    runtime=dict(python=platform.python_version(),platform=platform.platform(),arch=platform.machine(),
                 hostname_sha256=hashlib.sha256(platform.node().encode()).hexdigest(),mapper_config=DENSE_CONFIG,
                 stella_source_revision=visual_slam.STELLA_REVISION,bridge_client_sha256=file_hash(visual_slam.__file__),
                 runtime_image=os.environ.get('STELLA_RUNTIME_IMAGE'),
                 bridge_sha256=file_hash(cfg.bridge),vocabulary_sha256=file_hash(cfg.vocabulary),
                 bridge_helper_sha256=file_hash(cfg.bridge_helper) if cfg.bridge_helper else None)
    config.update(**action_contract(cfg),runtime=runtime,reward_contract=reward_v3.CONTRACT,reward_sha256=file_hash(reward_v3.__file__),source_sha256=source_sha256,steps_requested=cfg.steps,initializer_sha256=file_hash(cfg.checkpoint),
                  routes_sha256=file_hash(cfg.routes),stream_roles=roles,visual_policy='backbone and projection frozen; features reused',
                  critic_gradients='critic head only',timeout_bootstrap=True,torch=torch.__version__)
    identity=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()
    cfg.experiment_id = identity
    config['experiment_id']=identity
    start_file=cfg.output/'start.json'
    if cfg.resume:
        if json.loads((cfg.output/'config.json').read_text())!=config:
            raise ValueError('Resume config/source/weight identities differ')
        started=json.loads(start_file.read_text())['unix_time']
    else:
        started=time.time()
        write_json(start_file,dict(unix_time=started))
        write_json(cfg.output/'config.json',config)
    devices=mp.get_context(cfg.start_method)
    if cfg.start_method=='forkserver':
        devices.set_forkserver_preload(['ppo_overnight'])
    learner=Learner(cfg)
    def finalize(path,cycle,processed):
        final=dict(**action_contract(cfg),training_steps=processed,cycle=cycle,checkpoint=str(path),
                   sha256=file_hash(path),reward_contract=reward_v3.CONTRACT,reward_sha256=config['reward_sha256'],
                   runtime=runtime,initializer_sha256=config['initializer_sha256'],experiment_id=identity)
        write_json(cfg.output/'final.json',final)
        return final

    processed=cycle=0
    if cfg.resume:
        last=torch.load(cfg.output/'latest.pt',map_location='cpu',weights_only=True)
        if last['experiment_id']!=identity:
            raise ValueError('Checkpoint belongs to another run')
        learner.model.load_state_dict(last['model'])
        learner.critic.load_state_dict(last['critic'])
        learner.logstd.data.copy_(last['logstd'])
        learner.opt.load_state_dict(last['optimizer'])
        cycle,processed=last['cycle'],last['training_steps']
        learner.first_rollout=False
        learner.minibatch_rng=np.random.default_rng(cfg.seed+processed)
        torch.manual_seed(cfg.seed+processed)
        cfg.seed+=processed
        # Any trailing metrics after the last atomic checkpoint are speculative.
        journal=cfg.output/'cycles.jsonl'
        kept=[]
        for row in journal.read_text().splitlines():
            if len(kept)==cycle:
                break
            if json.loads(row)['cycle']!=len(kept)+1:
                raise ValueError('Saved cycle history has a gap')
            kept.append(row)
        if len(kept)!=cycle:
            raise ValueError('Saved cycle history ends before the checkpoint')
        recovered=journal.with_suffix('.recovered')
        recovered.write_text('\n'.join(kept)+'\n')
        recovered.replace(journal)
        if processed >= cfg.steps or (cfg.wall_hours is not None and time.time() >= started + cfg.wall_hours*3600):
            path=(cfg.output/'latest.pt').resolve(strict=True)
            return finalize(path,cycle,processed)
    conns=[]
    workers=[]
    try:
        for i,mode in enumerate(roles):
            parent,child=devices.Pipe()
            proc=devices.Process(target=worker,args=(child,routes,i,mode,cfg))
            proc.start()
            child.close()
            conns.append(parent)
            workers.append(proc)
        obs=[receive(c) for c in conns]
        hidden=learner.model.initial_state(cfg.streams)
        ref_hidden=hidden.clone()
        while processed<cfg.steps:
            cycle+=1
            count=min(cfg.rollout*cfg.streams,cfg.steps-processed)
            start=time.monotonic()
            lanes,boot,report=collect(learner,cfg,count,conns,obs,hidden,ref_hidden,roles)
            collected=time.monotonic()
            metrics=learner.update(lanes,boot,roles)
            if cfg.device=='cuda':torch.cuda.synchronize()
            if cfg.device=='mps':torch.mps.synchronize()
            elapsed=time.monotonic()-start
            processed+=count
            metrics.update(report,cycle=cycle,transitions=count,training_steps=processed,planned_steps=cfg.steps,
                           collection_s=collected-start,update_s=elapsed-(collected-start),steps_s=count/elapsed)
            with (cfg.output/'cycles.jsonl').open('a') as f:
                print(json.dumps(metrics,allow_nan=False),file=f)
            print(json.dumps(dict(cycle=cycle,steps=processed,rate=metrics['steps_s'],outcomes=metrics['end_counts'])),flush=True)
            deadline_reached = cfg.wall_hours is not None and time.time() >= started + 3600*cfg.wall_hours
            if cycle==1 or cycle%cfg.checkpoint_every==0 or processed==cfg.steps or deadline_reached:
                path=cfg.output/f'cycle-{cycle:04d}.pt'
                learner.save(cycle,processed,path,identity)
                # Latest is an atomically replaced symlink to the actual persisted checkpoint.
                shortcut=cfg.output/'latest.tmp'
                shortcut.symlink_to(path.name)
                shortcut.replace(cfg.output/'latest.pt')
            write_json(cfg.output/'status.json',metrics)
            if deadline_reached:
                break
        return finalize(path,cycle,processed)
    finally:
        for conn in conns:
            try:
                conn.send(None)
            except (OSError,EOFError):
                pass
            conn.close()
        for proc in workers:
            proc.join(timeout=2)
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=5)


if __name__=='__main__':
    args=parse_args()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with (args.output.parent/(args.output.name+'.lock')).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        train(args)
