"""Evaluate one saved camera-map PPO checkpoint on registered original development launches."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import fcntl
import json
import multiprocessing
import os
from pathlib import Path
from statistics import median

from camera_curriculum_gate import CONTRACT, FULL_LIMIT, SCHEMA, file_digest, stopped_original_twenty


def load_actor(cfg):
    import torch
    from drone_nav.real_slam_model import RealSlamPolicy
    saved = torch.load(cfg.checkpoint, map_location='cpu', weights_only=True)
    if (saved.get('contract') != CONTRACT or saved.get('experiment_id') != cfg.run_id
            or saved.get('cycle') != cfg.cycle or saved.get('action_prior') != 'camera-map'
            or saved.get('residual_scale') != cfg.residual_scale
            or saved.get('depth_interval') != cfg.depth_interval
            or saved.get('depth_profile') != 'full90+center60-pinhole'
            or saved.get('navigation_source') != 'causal-metric-rgbd-stella'
            or saved.get('policy_rgb') != 'full-fov'):
        raise ValueError('Checkpoint disagrees with the requested camera action contract, cycle or run')
    model = RealSlamPolicy(map_size=96, gps_goal=True, goal_velocity=True, goal_history=True, dense_maps=True)
    model.load_state_dict(saved['model'], strict=True)
    return model.to(cfg.device).eval()


def initialize(cfg):
    import cv2
    import torch
    from camera_ppo_observer import load_depth_backend
    global config, actor, depth
    config = cfg
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    cv2.setRNGSeed(0)
    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True, warn_only=True)
    if torch.backends.cudnn.is_available():
        torch.backends.cudnn.benchmark = False
    actor = load_actor(cfg)
    depth = load_depth_backend(cfg)


def run_case(case):
    import numpy as np
    import torch
    from camera_ppo_observer import CameraPPOObserver
    from drone_nav.attitude_collection import atomic_json
    from drone_nav.real_slam_evaluation import Full60Env

    path = config.output / (case['episode_id'] + '.json')
    if path.exists():
        old = json.loads(path.read_text())
        if (old['evaluation_id'] != config.evaluation_id or old['case'] != case
                or old['summary']['status'] not in ('success', 'collision', 'exit', 'timeout')):
            raise ValueError('Previous case does not match current evaluation')
        return old['summary']
    with Full60Env(slam_size=448, max_steps=config.limit_steps) as env:
        obs = env.reset_case(case)
        # Simulator pose is recorded only for scoring after the observation adapter has been created.
        with CameraPPOObserver(env, config, depth) as observer, torch.inference_mode():
            hidden = actor.initial_state(1)
            start = env.raw[:3].copy()
            target = env.goal.copy()
            initial_distance = float(np.linalg.norm(target - start))
            closest_precontact = initial_distance
            mapped_frames, pose_frames = Counter(), Counter()
            valid_frames = 0
            residual_frames = 0
            trace = [dict(t=0., xyz=start.tolist())]
            for index in range(config.limit_steps):
                frame, state, raster, tracking, residual_allowed, pose_status = observer.observe(obs)
                residual_frames += int(residual_allowed)
                mapped_frames[str(tracking)] += 1
                pose_frames[str(pose_status)] += 1
                valid_frames += int(observer.prior.valid)
                inputs = [torch.from_numpy(np.array(x)[None]).to(config.device) for x in (frame, state, raster)]
                mean, hidden = actor(*inputs, hidden)
                action = observer.apply(mean[0].cpu().numpy(), config.residual_scale)
                obs, _, terminated, truncated, info = env.step(action)
                distance = float(info['distance'])
                if not info['collision']:
                    closest_precontact = min(closest_precontact, distance)
                if (index + 1) % 4 == 0 or terminated or truncated:
                    trace.append(dict(t=float(info['simulation_time']), xyz=env.raw[:3].tolist(),
                                      action=np.asarray(action).tolist(), slam=tracking,
                                      pose=str(pose_status), pose_valid=bool(observer.prior.valid)))
                if terminated or truncated:
                    break
            flags = dict(collision=info['collision'], exit=info['out_of_bounds'] or info['altitude_violation'],
                         success=info['success'], timeout=truncated and not terminated)
            hits = [name for name, flag in flags.items() if flag]
            if len(hits) != 1:
                raise RuntimeError(f'Ambiguous simulator terminal {flags}')
            result = dict(**case, status=hits[0], seconds=float(info['simulation_time']), steps=index+1,
                          start=start.tolist(), goal=target.tolist(), terminal_xyz=env.raw[:3].tolist(),
                          before_contact_or_end_goal_closure_m=initial_distance-closest_precontact,
                          terminal_goal_distance_m=distance, terminal_horizontal_speed_m_s=float(info['horizontal_speed']),
                          goal_hold_steps=int(info['goal_hold_steps']), slam_frames=dict(mapped_frames),
                          pose_frames=dict(pose_frames), valid_pose_frames=valid_frames,
                          residual_eligible_frames=residual_frames, observer_counters=dict(observer.stats))
    atomic_json(path, dict(evaluation_id=config.evaluation_id, case=case, summary=result, trace_5hz=trace))
    print(f"{case['episode_id']} {result['status']} {result['seconds']:.2f}s", flush=True)
    return result


def evaluate(cfg):
    import hashlib
    from drone_nav.attitude_collection import atomic_json
    from drone_nav.recovery96_evaluation import evaluation_plan
    from drone_nav import visual_slam
    from drone_nav.dense_stella import DENSE_CONFIG
    from camera_ppo_observer import __file__ as observer_file
    from camera_depth_fusion import __file__ as depth_file
    from camera_map_prior import __file__ as pose_file
    import camera_curriculum_gate

    if not 1 <= cfg.workers <= 32 or cfg.limit_steps < 1 or cfg.depth_interval < 1:
        raise ValueError('Invalid worker count or horizon')
    cfg.action_prior = 'camera-map'
    cfg.residual_scale = .1
    cfg.checkpoint = cfg.checkpoint.resolve()
    cfg.cycle = int(cfg.checkpoint.stem.removeprefix('cycle-'))
    plan = evaluation_plan('monitor')
    if cfg.pilot_indices is not None:
        if len(set(cfg.pilot_indices)) != len(cfg.pilot_indices) or any(i not in range(20) for i in cfg.pilot_indices):
            raise ValueError('Pilot indices must be distinct original-course indices')
        plan = [plan[i] for i in cfg.pilot_indices]
    paths = [observer_file, depth_file, pose_file, __file__, camera_curriculum_gate.__file__]
    hashes = {Path(p).name:file_digest(p) for p in paths}
    settings = dict(schema=SCHEMA, contract=CONTRACT, experiment_id=cfg.run_id,
                    checkpoint_sha256=file_digest(cfg.checkpoint), cycle=cfg.cycle,
                    original_layouts=len(plan), full_limit_steps=cfg.limit_steps, depth_interval=cfg.depth_interval,
                    source_sha256=hashes, depth_weight_sha256=file_digest(cfg.depth_weights/'model.safetensors'),
                    vocabulary_sha256=file_digest(cfg.vocabulary), bridge_sha256=file_digest(cfg.bridge),
                    bridge_client_sha256=file_digest(visual_slam.__file__), stella_source_revision=visual_slam.STELLA_REVISION,
                    mapper_profile=DENSE_CONFIG, device=cfg.device, plan=plan)
    cfg.evaluation_id = hashlib.sha256(json.dumps(settings,sort_keys=True).encode()).hexdigest()
    settings['evaluation_id'] = cfg.evaluation_id
    cfg.output.mkdir(parents=True,exist_ok=True)
    with (cfg.output/'writer.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan_path = cfg.output/'plan.json'
        if plan_path.exists() and json.loads(plan_path.read_text()) != settings:
            raise ValueError('Existing evaluation plan differs; use a new output folder')
        atomic_json(plan_path, settings)
        if cfg.workers == 1:
            initialize(cfg)
            rows = [run_case(case) for case in plan]
        else:
            with ProcessPoolExecutor(cfg.workers,mp_context=multiprocessing.get_context('spawn'),
                                     initializer=initialize,initargs=(cfg,)) as executor:
                rows = list(executor.map(run_case,plan))
        report = dict(**settings, complete=True, all_held=cfg.limit_steps == FULL_LIMIT and stopped_original_twenty(rows),
                      finished_utc=datetime.now(timezone.utc).isoformat(), flights=rows,
                      outcomes=dict(Counter(r['status'] for r in rows)),
                      median_precontact_goal_closure_m=median(r['before_contact_or_end_goal_closure_m'] for r in rows))
        atomic_json(cfg.output/'summary.json',report)
        print(json.dumps(report['outcomes']),flush=True)


def main():
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint','output','bridge','vocabulary','depth-weights'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--run-id',required=True)
    p.add_argument('--pilot-indices',type=int,nargs='+',help='Bounded diagnostic on selected original course indices')
    p.add_argument('--depth-interval',type=int,default=4)
    p.add_argument('--device',choices=['cuda','mps','cpu'],default='cpu')
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--limit-steps',type=int,default=FULL_LIMIT)
    evaluate(p.parse_args())


if __name__ == '__main__':
    main()
