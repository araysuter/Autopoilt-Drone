"""Teacher collection and closed-loop held-out evaluation. Simulator only."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import time
import numpy as np
from .sim import VisualDroneEnv
from .environments import ENVIRONMENTS, environment_family, environment_pool, scene_version

SIMULATOR_DEPENDENCY_COMMIT = 'a8c238c21c7586ee1735bafb358a4d5637402f14'


def collect(output: Path, start_seed: int, episodes: int, max_steps: int,
            initial_position_jitter=0., initial_yaw_jitter=0., action_noise=0.,
            policy: Path | None = None, teacher_probability=.5, device='cpu',
            max_seconds: float | None = None, environment='wall'):
    version = scene_version(environment)
    if output.suffix != ".npz":
        raise ValueError("dataset output must end in .npz")
    if output.exists():
        raise ValueError(f'Refusing to overwrite dataset {output}')
    if not 0 <= teacher_probability <= 1 or min(initial_position_jitter,initial_yaw_jitter,action_noise)<0:
        raise ValueError('jitter/noise must be nonnegative; teacher probability in [0,1]')
    if max_seconds is not None and max_seconds <= 0:
        raise ValueError('max_seconds must be positive')
    model = None
    if policy is not None:
        import torch
        from .model import NavigationPolicy, load_policy_state
        torch.set_num_threads(2)
        saved = torch.load(policy,map_location=device,weights_only=False)
        model = NavigationPolicy().to(device)
        load_policy_state(model,saved); model.eval()
    rows = {k: [] for k in ('frames','state','actions','scene_seeds','timestamps','frame_times','episode_steps')}
    summaries = []
    started = time.monotonic()
    with environment_pool(environment, max_steps=max_steps, initial_position_jitter=initial_position_jitter,
                          initial_yaw_jitter=initial_yaw_jitter) as env_for_seed:
        for seed in range(start_seed, start_seed + episodes):
            if summaries and max_seconds and time.monotonic()-started >= max_seconds:
                break
            env = env_for_seed(seed)
            obs = env.reset(seed)
            rng = np.random.default_rng(seed + 1000000)
            for step in range(max_steps):
                # Observe t, label teacher command at t, THEN advance physics.
                # Student/noise execution produces recovery examples without changing labels.
                action = env.teacher_action()
                executed = action.copy()
                if model is not None and rng.random() >= teacher_probability:
                    with torch.inference_mode():
                        executed = model(torch.from_numpy(obs['frames'][None]).to(device),
                            torch.from_numpy(obs['state'][None]).to(device))[0].cpu().numpy()
                executed = executed + rng.normal(0,action_noise,size=4)
                for key in ('frames','state','frame_times'):
                    rows[key].append(obs[key].copy())
                rows['actions'].append(action.copy())
                rows['scene_seeds'].append(seed)
                rows['timestamps'].append(obs['timestamp'])
                rows['episode_steps'].append(step)
                obs, _, terminated, truncated, info = env.step(executed)
                budget_expired = bool(max_seconds and time.monotonic()-started >= max_seconds)
                if terminated or truncated or budget_expired:
                    summaries.append({'seed':seed,'environment':environment,
                        'family':environment_family(environment,seed),
                        'collection_budget_expired':budget_expired, **info})
                    print(json.dumps(summaries[-1]), flush=True)
                    break
    output.parent.mkdir(parents=True, exist_ok=True)
    import os, tempfile
    fd, temporary = tempfile.mkstemp(prefix='.dataset-',dir=output.parent)
    try:
        with os.fdopen(fd,'wb') as stream:
            np.savez_compressed(stream, **{k:np.asarray(v) for k,v in rows.items()})
        os.replace(temporary,output)
    finally:
        if os.path.exists(temporary): os.unlink(temporary)
    manifest = {'schema':2, 'kind':'simulator_teacher_imitation', 'dataset':output.name,
        'start_seed':start_seed, 'requested_episodes':episodes, 'episodes':len(summaries),
        'samples':len(rows['actions']), 'collection_seconds':time.monotonic()-started,
        'max_steps':max_steps, 'policy_hz':20, 'physics_hz':240, 'jpeg_quality':75,
        'altitude_bounds_m':[.5,1.5], 'scene_version':version,
        'environment':environment, 'environment_families':sorted({r['family'] for r in summaries}),
        'initial_position_jitter':initial_position_jitter, 'initial_yaw_jitter':initial_yaw_jitter,
        'executed_action_noise_std':action_noise, 'rollout_policy':str(policy) if policy else None,
        'teacher_probability':teacher_probability if policy else 1.,
        # Keep the legacy key while clarifying that this is the upstream physics
        # dependency revision; scene_version identifies our environment geometry.
        'simulator_commit':SIMULATOR_DEPENDENCY_COMMIT,
        'simulator_dependency_commit':SIMULATOR_DEPENDENCY_COMMIT,
        'observation_time':'before command; latest frame and state at same simulator time',
        'state':'goal-relative xyz, world velocity xyz, roll/pitch/yaw, world angular velocity xyz, altitude',
        'actions':'privileged teacher world vx/vy/vz m/s and yaw rate rad/s, even during student/noisy rollout',
        'episodes_summary':summaries}
    output.with_suffix('.json').write_text(json.dumps(manifest,indent=2)+'\n')
    return manifest


def evaluate(checkpoint: Path | None, start_seed: int, episodes: int,
             max_steps: int, output: Path, device='cpu', teacher=False,
             initial_position_jitter=0., initial_yaw_jitter=0., environment='wall'):
    version = scene_version(environment)
    import torch
    from .model import NavigationPolicy, load_policy_state
    torch.set_num_threads(2)
    model = None
    if not teacher:
        # Only load checkpoints created by this project: torch pickle is trusted input.
        saved = torch.load(checkpoint, map_location=device, weights_only=False)
        model = NavigationPolicy().to(device)
        load_policy_state(model,saved)
        model.eval()
    modes = ('teacher',) if teacher else ('normal','blank','shuffle')
    records = []
    # A donor video from a different held-out scene destroys current visual alignment.
    donors = []
    if not teacher:
        with environment_pool(environment, max_steps=max_steps) as donor_for_seed:
            donor_seed = start_seed + 100000
            donor = donor_for_seed(donor_seed)
            obs = donor.reset(donor_seed)
            for _ in range(max_steps):
                donors.append(obs['frames'].copy())
                obs, _, term, trunc, _ = donor.step(donor.teacher_action())
                if term or trunc:
                    break
    with environment_pool(environment, max_steps=max_steps, initial_position_jitter=initial_position_jitter,
                          initial_yaw_jitter=initial_yaw_jitter) as env_for_seed:
        for mode in modes:
            for seed in range(start_seed, start_seed + episodes):
                env = env_for_seed(seed)
                obs = env.reset(seed)
                violations = 0
                for step in range(max_steps):
                    if teacher:
                        action = env.teacher_action()
                    else:
                        frames = obs['frames']
                        if mode == 'blank':
                            frames = np.zeros_like(frames)
                        elif mode == 'shuffle':
                            # Deterministic temporally shuffled donor frames, never current geometry.
                            frames = donors[(step * 73 + seed) % len(donors)]
                        with torch.inference_mode():
                            action = model(torch.from_numpy(frames[None]).to(device),
                                torch.from_numpy(obs['state'][None]).to(device))[0].cpu().numpy()
                    obs, _, term, trunc, info = env.step(action)
                    violations += int(not .5 <= obs['state'][-1] <= 1.5)
                    if term or trunc:
                        records.append({'mode':mode,'seed':seed,'environment':environment,
                            'family':environment_family(environment,seed),
                            'altitude_violation_steps':violations,**info})
                        print(json.dumps(records[-1]),flush=True)
                        break
    def summarize(subset):
        return {key:float(np.mean([r[key] for r in subset])) for key in
            ('success','collision','out_of_bounds','distance','altitude_violation_steps','simulation_time')}
    summary = {mode:summarize([r for r in records if r['mode']==mode]) for mode in modes}
    families = sorted({r['family'] for r in records})
    summary_by_family = {
        family:{mode:summarize([r for r in records if r['family']==family and r['mode']==mode])
                for mode in modes}
        for family in families}
    result = {'checkpoint':str(checkpoint) if checkpoint else None,'start_seed':start_seed,
        'environment':environment, 'environment_families':families,
        'scene_version':version,
        'simulator_dependency_commit':SIMULATOR_DEPENDENCY_COMMIT,
        'evaluation_kind':'simulator_teacher_preview' if teacher else 'simulator_learned_policy_replay',
        'episodes_per_mode':episodes, 'initial_position_jitter':initial_position_jitter,
        'initial_yaw_jitter':initial_yaw_jitter,'summary':summary,
        'summary_by_family':summary_by_family,'episodes':records,
        'limits':'Small idealized static benchmark; ablation differences alone do not certify real-world navigation.'}
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(result,indent=2)+'\n')
    return result


def smoke(output: Path):
    import torch
    from .model import NavigationPolicy, load_policy_state
    torch.set_num_threads(2)
    with VisualDroneEnv(max_steps=8) as env:
        obs = env.reset(0)
        first = obs['state'].copy()
        first_image = obs['frames'][-1].copy()
        assert obs['frames'].shape == (4,96,96,3)
        assert obs['state'].shape == (13,)
        assert np.array_equal(obs['frame_times'],np.zeros(4))
        action = env.teacher_action()
        next_obs,_,_,_,_ = env.step(action)
        assert abs(next_obs['timestamp'] - .05) < 1e-8
        assert next_obs['frame_times'][-1] == next_obs['timestamp']
        assert np.array_equal(next_obs['frames'][:-1],obs['frames'][1:])
        sides = {env.obstacle_side}
        paired = False
        for seed in range(1,32):
            other = env.reset(seed)
            sides.add(env.obstacle_side)
            assert np.array_equal(other['state'],first)
            if not np.array_equal(other['frames'][-1],first_image):
                paired = True
        assert sides == {-1,1} and paired
        env.reset(0)
        model = NavigationPolicy()
        prediction = model(torch.from_numpy(obs['frames'][None]),torch.from_numpy(obs['state'][None]))
        assert prediction.shape == (1,4) and torch.isfinite(prediction).all()
        try:
            env.step([float('nan')]*4)
            raise AssertionError('nonfinite action accepted')
        except ValueError:
            pass
    result = {'passed':True,'parameters':sum(p.numel() for p in model.parameters()),
              'frame_shape':[4,96,96,3],'state_shape':[13],'action_shape':[4],
              'checks':['physics step','camera/state timestamps','history shift/reset',
                        'same telemetry/different visual layouts','model forward','reject nonfinite actions']}
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))
    return result


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='command',required=True)
    c=sub.add_parser('collect')
    c.add_argument('--output',type=Path,required=True)
    c.add_argument('--start-seed',type=int,default=0)
    c.add_argument('--episodes',type=int,default=20)
    c.add_argument('--max-steps',type=int,default=400)
    c.add_argument('--initial-position-jitter',type=float,default=0.)
    c.add_argument('--initial-yaw-jitter',type=float,default=0.)
    c.add_argument('--action-noise',type=float,default=0.)
    c.add_argument('--policy',type=Path)
    c.add_argument('--teacher-probability',type=float,default=.5)
    c.add_argument('--device',choices=('cpu','cuda','mps'),default='cpu')
    c.add_argument('--max-seconds',type=float)
    c.add_argument('--environment',choices=ENVIRONMENTS,default='wall')
    e=sub.add_parser('evaluate')
    e.add_argument('--checkpoint',type=Path)
    e.add_argument('--teacher',action='store_true')
    e.add_argument('--initial-position-jitter',type=float,default=0.)
    e.add_argument('--initial-yaw-jitter',type=float,default=0.)
    e.add_argument('--start-seed',type=int,default=10000)
    e.add_argument('--episodes',type=int,default=10)
    e.add_argument('--max-steps',type=int,default=400)
    e.add_argument('--device',choices=('cpu','cuda','mps'),default='cpu')
    e.add_argument('--output',type=Path,required=True)
    e.add_argument('--environment',choices=ENVIRONMENTS,default='wall')
    s=sub.add_parser('smoke')
    s.add_argument('--output',type=Path,default=Path('artifacts/smoke.json'))
    args=vars(parser.parse_args(argv)); command=args.pop('command')
    if args.get('episodes',1)<1 or args.get('max_steps',1)<1:
        parser.error('episodes and max-steps must be positive')
    if command=='evaluate' and not args['teacher'] and args['checkpoint'] is None:
        parser.error('evaluate requires --checkpoint or --teacher')
    globals()[command](**args)
    return 0
