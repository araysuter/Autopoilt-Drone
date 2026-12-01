"""Ubuntu simulator benchmark. One CUDA policy, independent live Stella environments."""
import argparse
import os
import json
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.distributions import Normal
from reward_v2 import RouteReward
from drone_nav.catalog_collection import CatalogVelocityEnv, PolicyInertialState
from drone_nav.recovery96_env import RecoveryEnv
from drone_nav.real_slam_model import RealSlamPolicy, policy_raster
from drone_nav.dense_stella import make_profile_slam, DENSE_CONFIG
from drone_nav import simulator_gps, simulator_goal_velocity, simulator_goal_history


class TrainingEnv(CatalogVelocityEnv):
    step = RecoveryEnv.step
    _goal_capture = RecoveryEnv._goal_capture


def worker(pipe, routes, short):
    env = TrainingEnv(slam_size=448)
    try:
        episode = 0
        while True:
            route = routes[episode % len(routes)]
            episode += 1
            points = np.asarray(route['approved_path'])
            delta = np.diff(points, axis=0)
            length = np.linalg.norm(delta, axis=1)
            starts = np.r_[0., length.cumsum()[:-1]]
            if short and len(points) > 2:
                segment = int(np.argmax(np.linalg.norm(np.diff(delta / length[:, None], axis=0), axis=1)))
                start = points[segment+1] - min(.8, length[segment]/2)*delta[segment]/length[segment]
                route = dict(route, start=start.tolist(), initialScenario={})
            else:
                segment = 0
            obs = env.reset_route(route)
            env._goal_hold_steps = 0
            inertial = PolicyInertialState(env)
            history = simulator_goal_history.ExposureHistory()
            idx = segment

            def project(pos):
                nonlocal idx
                inds = np.arange(max(0, idx-1), min(len(delta), idx+2))
                t = np.clip(np.sum((pos-points[inds])*delta[inds], axis=1)/length[inds]**2, 0., 1.)
                err = np.linalg.norm(pos-points[inds]-t[:,None]*delta[inds], axis=1)
                j = err.argmin()
                idx = inds[j]
                return starts[idx]+t[j]*length[idx], err[j]

            reward = RouteReward(project(env.raw[:2])[0])
            with make_profile_slam(env, bridge=Path('linux-stella/run-bridge'), vocabulary=Path('linux-stella/orb_vocab.fbow'), mapper_config=DENSE_CONFIG) as slam:
                while True:
                    stamp = float(obs['timestamp'])
                    vision = slam.update(env.slam_frame, stamp)
                    gps = simulator_gps.gps_features(env.raw[:3], env.raw[9], env.raw[10:13], env.goal)
                    state = simulator_gps.policy_state(inertial.update(obs), gps)
                    state = simulator_goal_velocity.append_state(state, simulator_goal_velocity.from_gps(gps, env.raw[9], env.raw[10:13]))
                    state = np.concatenate((state, history.update(stamp, gps)))
                    pipe.send((obs['frame'], state, policy_raster(vision.raster, 96), vision.status))
                    action = pipe.recv()
                    if action is None:
                        return
                    obs, _, done, truncated, info = env.step(action)
                    drone = int(env.aviary.DRONE_IDS[0])
                    clearance = .25
                    for obstacle in env.obstacle_ids:
                        for contact in env.p.getClosestPoints(drone, obstacle, .25, physicsClientId=env.client):
                            clearance = min(clearance, contact[8])
                    progress, error = project(env.raw[:2])
                    # Aim along the reviewed path, up to one metre ahead of this projection.
                    target_s = min(progress + 1., starts[-1]+length[-1])
                    seg = min(len(length)-1, np.searchsorted(starts, target_s, side='right')-1)
                    target = points[seg]+delta[seg]*((target_s-starts[seg])/length[seg])
                    direction = target-env.raw[:2]
                    aligned_speed = float(env.raw[10:12] @ direction / max(np.linalg.norm(direction),1e-6))
                    outcome = next((k for k, hit in [('collision',info['collision']),('exit',info['out_of_bounds']),('success',info['success']),('timeout',truncated)] if hit), None)
                    pipe.send((reward.step(progress,error,clearance,.05,1.,outcome,aligned_speed),done or truncated))
                    if done or truncated:
                        break
    finally:
        env.close()


def tensors(obs):
    return [torch.from_numpy(np.stack(x)).cuda() for x in zip(*(o[:3] for o in obs))]


def bench(n, checkpoint, steps=128, cycles=1, output=None):
    routes = json.loads(Path('data/reward-training-routes.json').read_text())['routes']
    ctx = mp.get_context('forkserver')
    ctx.set_forkserver_preload(['ppo_bench'])
    workers, pipes = [], []
    try:
        for i in range(n):
            parent, child = ctx.Pipe()
            proc = ctx.Process(target=worker,args=(child,routes[i::n],i%3==2))
            proc.start()
            child.close()
            workers.append(proc)
            pipes.append(parent)
        torch.manual_seed(415)
        model = RealSlamPolicy(map_size=96,gps_goal=True,goal_velocity=True,goal_history=True,dense_maps=True).cuda().eval()
        model.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=False)['model'])
        critic = nn.Linear(512,1).cuda()
        logstd = nn.Parameter(torch.full((3,),-2.,device='cuda'))
        params = list(model.parameters())+list(critic.parameters())+[logstd]
        opt = torch.optim.AdamW(params,lr=1e-5)
        def distribution(mu):
            return Normal(torch.atanh(mu.clamp(-.99999,.99999)),logstd.exp())
        obs = [p.recv() for p in pipes]
        h = model.initial_state(n)
        for cycle in range(1, cycles+1):
            records = []
            tracked = np.zeros(n,int)
            torch.cuda.reset_peak_memory_stats()
            start = time.monotonic()
            for t in range(steps):
                tracked += [o[3]=='tracked' for o in obs]
                with torch.no_grad():
                    mu, new_h = model(*tensors(obs),h)
                    dist = distribution(mu)
                    z = dist.sample()
                    lp = dist.log_prob(z).sum(-1)
                    value = critic(new_h).squeeze(-1)
                    for pipe,a in zip(pipes,z.tanh().cpu().numpy()):
                        pipe.send(a)
                    rewards, ends = zip(*(p.recv() for p in pipes))
                    end = torch.tensor(ends,device='cuda')
                    records.append((obs,h,z,lp,value,torch.tensor(rewards,device='cuda',dtype=torch.float32),end))
                    h = new_h*(~end[:,None])
                    obs = [p.recv() for p in pipes]
            with torch.no_grad():
                _,last = model(*tensors(obs),h)
                next_v = critic(last).squeeze(-1)
                gae = torch.zeros_like(next_v)
                advantages = []
                for row in reversed(records):
                    _,_,_,_,v,r,end = row
                    gae = r + .99*(~end)*next_v-v + .99*.95*(~end)*gae
                    advantages.append(gae)
                    next_v=v
                adv = torch.stack(advantages[::-1])
                targets = adv+torch.stack([r[4] for r in records])
                adv = (adv-adv.mean())/(adv.std()+1e-8)
            collected = time.monotonic()
            chunks = [(i,t) for i in range(n) for t in range(0,steps,16)]
            rng = np.random.default_rng(415+cycle)
            for epoch in range(3):
                rng.shuffle(chunks)
                sequences = int(os.environ.get('PPO_SEQUENCES', '2'))
                for offset in range(0,len(chunks),sequences):
                    batch = chunks[offset:offset+sequences]
                    ids = [i for i,t in batch]
                    ts = [t for i,t in batch]
                    lanes = [[records[t+j] for j in range(16)] for t in ts]
                    images,states,maps = tensors([r[0][i] for i,lane in zip(ids,lanes) for r in lane])
                    visual = model.encode(images).reshape(len(ids),16,-1)
                    mapped = model.encode_map(maps).reshape(len(ids),16,-1)
                    states = states.reshape(len(ids),16,-1)
                    hh = torch.stack([lane[0][1][i] for i,lane in zip(ids,lanes)])
                    means,values = [],[]
                    for j in range(16):
                        mu,hh=model.forward_encoded(visual[:,j],states[:,j],mapped[:,j],hh)
                        means.append(mu);values.append(critic(hh).squeeze(-1))
                        hh=hh*(~torch.stack([lane[j][6][i] for i,lane in zip(ids,lanes)]))[:,None]
                    normal = distribution(torch.stack(means,dim=1))
                    latent=torch.stack([torch.stack([r[2][i] for r in lane]) for i,lane in zip(ids,lanes)])
                    old=torch.stack([torch.stack([r[3][i] for r in lane]) for i,lane in zip(ids,lanes)])
                    ratio=(normal.log_prob(latent).sum(-1)-old).exp()
                    a=torch.stack([adv[t:t+16,i] for i,t in batch])
                    target=torch.stack([targets[t:t+16,i] for i,t in batch])
                    loss=-torch.minimum(ratio*a,ratio.clamp(.8,1.2)*a).mean()+.5*(torch.stack(values,1)-target).square().mean()
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
                    opt.step()
            torch.cuda.synchronize()
            finish = time.monotonic()
            metrics = dict(streams=n,transitions=n*steps,tracked_streams=int((tracked>0).sum()),tracked_frames=int(tracked.sum()),collection_s=collected-start,update_s=finish-collected,steps_s=n*steps/(finish-start),gpu_reserved_MiB=torch.cuda.max_memory_reserved()/2**20)
            if output:
                metrics.update(stage='PPO velocity and clearance training', cycle=cycle, cycles=cycles, training_steps=cycle*n*steps, planned_steps=cycles*n*steps, mean_reward=float(torch.stack([r[5] for r in records]).mean()))
                temp=output/'saving.pt'
                torch.save(dict(model=model.state_dict(), critic=critic.state_dict(), optimizer=opt.state_dict(), logstd=logstd.detach().cpu(), cycle=cycle, initializer=str(checkpoint)),temp)
                temp.replace(output/(f'cycle-{cycle:03}.pt' if cycle%5==0 or cycle==cycles else 'latest.pt'))
                with (output/'cycles.jsonl').open('a') as f:
                    print(json.dumps(metrics),file=f)
                tmp=Path('ppo-status.tmp')
                tmp.write_text(json.dumps(metrics))
                tmp.replace('reward-status.json')
        return metrics
    finally:
        for p in pipes:
            try:p.send(None)
            except (BrokenPipeError,EOFError):pass
        for proc in workers:
            proc.join(4)
            if proc.is_alive():proc.terminate();proc.join()


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('streams',type=int)
    parser.add_argument('--cycles',type=int,default=1)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    if args.output: args.output.mkdir(parents=True,exist_ok=False)
    print(json.dumps(bench(args.streams,'ppo50-001/cycle-050.pt',cycles=args.cycles,output=args.output)),flush=True)
