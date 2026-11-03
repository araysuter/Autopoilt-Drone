"""Held-out physical simulation evaluation of the single-frame waypoint planner.

The student sees only the current RGB observation and 13-value state. A separate
tracker turns predicted world offsets into 80 Hz velocity/yaw commands; PyBullet
integrates at 240 Hz. This is simulator evidence, never real flight validation.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from numbers import Integral
import os
from pathlib import Path
import subprocess
import tempfile
import time
from typing import Callable

import numpy as np

MODEL_CONTRACT = 'mobilenetv3large224-state13-world-waypoints3-v1'
FAMILIES = ('grove', 'yard', 'slalom')
MODES = ('normal', 'blank', 'shuffle')


def checkpoint_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open('rb') as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def source_commit() -> str | None:
    if os.environ.get('DRONE_SOURCE_COMMIT'):
        return os.environ['DRONE_SOURCE_COMMIT']
    try:
        return subprocess.check_output(['git', 'rev-parse', 'HEAD'],
            cwd=Path(__file__).resolve().parents[1], stderr=subprocess.DEVNULL, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def validate_checkpoint(saved: dict, expected_settings: dict, seeds: list[int]) -> dict:
    """Reject incompatible rendering/cadence and contaminated held-out scenes."""
    if saved.get('model_contract') != MODEL_CONTRACT:
        raise ValueError('Incompatible planner model contract')
    actual = saved.get('environment_metadata')
    if not isinstance(actual, dict):
        raise ValueError('Checkpoint is missing environment_metadata')
    differences = [key for key, value in expected_settings.items() if actual.get(key) != value]
    if differences:
        raise ValueError('Checkpoint environment metadata mismatch: ' + ', '.join(differences))
    manifest = saved.get('manifest', {})
    train = saved.get('train_scene_seeds', manifest.get('train_scene_seeds'))
    validation = saved.get('validation_scene_seeds', manifest.get('validation_scene_seeds', manifest.get('eval_scene_seeds')))
    if train is None or validation is None:
        raise ValueError('Checkpoint must declare train_scene_seeds and validation_scene_seeds')
    # Initialization preserves ancestral split reservations even when a child
    # trains on only a selected subset. Test seeds retired for corrections are
    # permanently contaminated, including under another geometry recipe.
    fields = {
        'training': ('train_scene_seeds', 'reserved_train_scene_seeds', 'train_used_scene_seeds'),
        'validation': ('validation_scene_seeds', 'reserved_validation_scene_seeds',
                       'validation_used_scene_seeds', 'eval_scene_seeds'),
        'retired_test': ('retired_test_scene_seeds', 'retired_test_seeds'),
    }
    containers = ('manifest', 'initialization', 'lineage', 'parent_checkpoint', 'parent',
                  'provenance', 'identity', 'parent_identity', 'dataset_plan', 'sources', 'plan')
    reservations = {category: set() for category in fields}
    sources = []

    def collect(node, path):
        if isinstance(node, list):
            for index, entry in enumerate(node):
                collect(entry, f'{path}[{index}]')
            return
        if not isinstance(node, dict):
            return
        for category, keys in fields.items():
            for key in keys:
                if key not in node:
                    continue
                values = node[key]
                if not isinstance(values, (list, tuple, set)) or any(
                        not isinstance(seed, Integral) or isinstance(seed, bool) or seed < 0 for seed in values):
                    raise ValueError(f'Invalid checkpoint seed reservations at {path}.{key}')
                values = {int(seed) for seed in values}
                reservations[category].update(values)
                sources.append({'path': f'{path}.{key}', 'category': category, 'scene_count': len(values)})
        for key in containers:
            if key in node:
                collect(node[key], f'{path}.{key}')

    collect(saved, 'checkpoint')
    used = set().union(*reservations.values())
    overlap = used.intersection(seeds)
    if overlap:
        raise ValueError(f'Held-out scene seeds overlap training/validation or retired tests: {sorted(overlap)}')
    return {'training_scene_count': len(reservations['training']),
            'validation_scene_count': len(reservations['validation']),
            'retired_test_scene_count': len(reservations['retired_test']),
            'excluded_scene_seeds': sorted(used), 'reservation_sources': sources,
            'evaluation_scene_seeds': seeds, 'overlap': []}


def evaluation_profile(suite: str, scene_perturbation: str | None = None) -> dict:
    """Geometry provenance stays separate from the checkpoint tensor contract."""
    from .scene_suite import DIVERSE_SUITE, scene_perturbation_settings
    recipe = scene_perturbation_settings(scene_perturbation)
    if scene_perturbation is not None and suite != DIVERSE_SUITE:
        raise ValueError('Scene perturbation requires diverse20-v1')
    return {'evaluation_profile': scene_perturbation or f'{suite}-base',
            'scene_perturbation': scene_perturbation, 'scene_perturbation_settings': recipe}


def family_for_seed(environment: str, seed: int, suite='outdoor-v1') -> str:
    if suite == 'outdoor-v1':
        if environment not in (*FAMILIES, 'mixed'):
            raise ValueError('Legacy planner evaluation supports grove, yard, slalom, or mixed')
        return FAMILIES[seed % len(FAMILIES)] if environment == 'mixed' else environment
    from .scene_suite import scene_family
    return scene_family(suite, environment, seed)


def evaluation_families(suite: str, environment: str) -> tuple[str, ...]:
    family_for_seed(environment, 0, suite)  # Validate even if the budget expires immediately.
    if environment != 'mixed':
        return (environment,)
    if suite == 'outdoor-v1':
        return FAMILIES
    from .scene_suite import scene_families
    return tuple(scene_families(suite))


def checkpoint_suite(saved: dict, requested: str | None = None) -> str:
    metadata = saved.get('environment_metadata')
    if not isinstance(metadata, dict):
        raise ValueError('Checkpoint is missing environment_metadata')
    recorded = metadata.get('scene_suite', 'outdoor-v1')
    if requested is not None and requested != recorded:
        raise ValueError('Requested suite differs from checkpoint scene suite')
    evaluation_families(recorded, 'mixed')
    return recorded


def summarize(records: list[dict]) -> dict:
    """Incomplete episodes have their own count, never count as completed failures."""
    complete = [row for row in records if row['complete']]
    result = {'started_episodes': len(records), 'completed_episodes': len(complete),
              'partial_episodes': len(records) - len(complete)}
    for key in ('success', 'collision', 'out_of_bounds', 'altitude_violation', 'distance', 'simulation_time'):
        result[key] = float(np.mean([row[key] for row in complete])) if complete else None
    return result


def evaluate_rollouts(predict: Callable | None, *, env_factory: Callable,
                      tracker_factory: Callable, expert: Callable, environment='mixed',
                      start_seed=20000, episodes=6, max_steps=4800, modes=('normal',),
                      teacher=False, max_seconds=None, clock=time.monotonic,
                      frame_callback=None, suite='outdoor-v1', scene_perturbation=None) -> dict:
    """Run bounded episodes. Injected factories keep testing independent of torch.

    ``predict`` receives only copied ``frame`` and ``state`` arrays. The callback
    is a read-only spectator hook for video; its observations never feed inference.
    """
    if episodes < 1 or max_steps < 1 or start_seed < 0:
        raise ValueError('episodes/max_steps must be positive and start_seed nonnegative')
    if not modes or len(set(modes)) != len(modes) or any(mode not in MODES for mode in modes):
        raise ValueError('Choose distinct normal, blank, or shuffle modes')
    if max_seconds is not None and (not np.isfinite(max_seconds) or max_seconds <= 0):
        raise ValueError('max_seconds must be positive and finite')
    if not teacher and predict is None:
        raise ValueError('A student predictor is required')
    families = evaluation_families(suite, environment)
    profile = evaluation_profile(suite, scene_perturbation)
    effective_modes = ('teacher',) if teacher else tuple(modes)
    started = clock()
    expired = lambda: max_seconds is not None and clock() - started >= max_seconds
    records = []
    stopped = False
    for mode in effective_modes:
        for seed in range(start_seed, start_seed + episodes):
            if expired():
                stopped = True
                break
            family = family_for_seed(environment, seed, suite)
            env_options = {'family': family, 'max_steps': max_steps}
            if suite != 'outdoor-v1':
                env_options['suite'] = suite
            if scene_perturbation is not None:
                env_options['scene_perturbation'] = scene_perturbation
            with env_factory(**env_options) as env:
                if hasattr(env, 'dt') and (not np.isclose(env.dt, 1 / 240) or env.substeps != 3):
                    raise ValueError('Observed physics settings differ from 240 Hz / 3 substeps contract')
                obs = env.reset(seed)
                tracker = tracker_factory()
                # One reproducible permutation per episode; current state remains aligned.
                permutation = np.random.default_rng(seed + 87191).permutation(224 * 224)
                inferences = 0
                planner_times = []
                violations = 0
                episode_start = clock()
                info = {'success': False, 'collision': False, 'out_of_bounds': False,
                        'altitude_violation': False, 'distance': float(np.linalg.norm(obs['state'][:3])),
                        'steps': 0, 'simulation_time': float(obs['timestamp'])}
                complete = False
                for step in range(max_steps):
                    if expired():
                        stopped = True
                        break
                    if bool(obs['planner_due']):
                        planner_time = float(obs['timestamp'])
                        if not np.isclose(planner_time, float(obs['frame_timestamp']), atol=1e-7):
                            raise ValueError('Planner inference requires a fresh aligned camera frame')
                        if planner_times and not np.isclose(planner_time - planner_times[-1], .1, atol=1e-7):
                            raise ValueError('Observed planner cadence differs from 10 Hz contract')
                        planner_times.append(planner_time)
                        state = np.asarray(obs['state']).copy()
                        if teacher:
                            offsets = expert(env)
                        else:
                            frame = np.asarray(obs['frame']).copy()
                            if frame.shape != (224, 224, 3) or frame.dtype != np.uint8 or state.shape != (13,):
                                raise ValueError('Planner observation must be uint8 224x224 RGB and state13')
                            if mode == 'blank':
                                frame.fill(0)
                            elif mode == 'shuffle':
                                frame = frame.reshape(-1, 3)[permutation].reshape(frame.shape)
                            offsets = predict(frame, state)
                        offsets = np.asarray(offsets, dtype=np.float32)
                        if offsets.shape != (3, 3) or not np.isfinite(offsets).all():
                            raise ValueError('Planner must produce three finite world-offset waypoints')
                        tracker.set_plan(offsets, state)
                        inferences += 1
                    action = np.asarray(tracker.action(np.asarray(obs['state']).copy(), 1 / 80), dtype=np.float32)
                    if action.shape != (4,) or not np.isfinite(action).all():
                        raise ValueError('Tracker must produce four finite control values')
                    if frame_callback and mode == effective_modes[0] and seed == start_seed:
                        frame_callback(env, obs, action, None)
                    previous_timestamp = float(obs['timestamp'])
                    obs, _, terminated, truncated, info = env.step(action)
                    if not (terminated or truncated) and not np.isclose(float(obs['timestamp']) - previous_timestamp, 1 / 80, atol=1e-7):
                        raise ValueError('Observed tracker cadence differs from 80 Hz contract')
                    violations += int(not .5 <= float(obs['state'][-1]) <= 1.5)
                    if terminated or truncated:
                        complete = True
                        if frame_callback and mode == effective_modes[0] and seed == start_seed:
                            frame_callback(env, obs, action, info)
                        break
                # Protect JSON serialization against numpy scalars in simulator info.
                row = {'mode': mode, 'seed': seed, 'family': family, 'suite': suite, 'complete': complete,
                       'evaluation_profile': profile['evaluation_profile'], 'scene_perturbation': scene_perturbation,
                       'stop_reason': ('terminal' if terminated else 'episode_time_limit') if complete else 'wall_time_budget',
                       'planner_inferences': inferences, 'altitude_violation_steps': violations,
                       'planner_timestamps': planner_times,
                       'wall_seconds': clock() - episode_start,
                       **{key: (value.item() if isinstance(value, np.generic) else value) for key, value in info.items()}}
                records.append(row)
                print(json.dumps(row), flush=True)
            if stopped:
                break
        if stopped:
            break
    requested = episodes * len(effective_modes)
    completed = sum(row['complete'] for row in records)
    coverage = {}
    for mode in effective_modes:
        covered = {row['family'] for row in records if row['mode'] == mode and row['complete']}
        missing = sorted(set(families) - covered)
        coverage[mode] = {'expected_families': len(families), 'completed_families': len(covered),
                          'missing_families': missing, 'all_families_evaluated': not missing}
    return {'evaluation_kind': 'simulator_teacher_preview' if teacher else 'simulator_learned_policy_replay',
            'status': 'complete' if completed == requested else 'partial',
            'stop_reason': 'wall_time_budget' if stopped else 'all_requested_episodes_completed',
            'requested_episodes': requested, 'completed_episodes': completed,
            'episodes_per_mode': episodes, 'start_seed': start_seed, 'max_steps': max_steps,
            'max_seconds': max_seconds, 'wall_seconds': clock() - started,
            'environment': environment, 'scene_suite': suite, 'environment_families': list(families), **profile,
            'family_coverage': coverage, 'modes': list(effective_modes),
            'summary': {mode: summarize([r for r in records if r['mode'] == mode]) for mode in effective_modes},
            'summary_by_family': {family: {mode: summarize([r for r in records if r['family'] == family and r['mode'] == mode])
                                          for mode in effective_modes} for family in families},
            'shuffle_definition': 'seeded fixed spatial pixel permutation, RGB channels retained; state unchanged',
            'episodes': records,
            'limits': 'Simulation-only held-out scenes; no real flight or hardware safety claims.'}


class EvaluationVideo:
    """Optional spectator recording of the actual first evaluated episode."""
    def __init__(self, path: Path, *, teacher=False):
        if path.suffix.lower() != '.mp4' or path.exists():
            raise ValueError('Video output must be a new .mp4 file')
        import imageio_ffmpeg
        from PIL import Image, ImageDraw, ImageFont
        self.Image, self.ImageDraw = Image, ImageDraw
        font_path = Path('/System/Library/Fonts/Supplemental/Arial.ttf')
        self.font = ImageFont.truetype(str(font_path), 18) if font_path.exists() else ImageFont.load_default()
        path.parent.mkdir(parents=True, exist_ok=True)
        descriptor, name = tempfile.mkstemp(prefix='.planner-replay-', suffix='.mp4', dir=path.parent)
        os.close(descriptor)
        self.path, self.temporary = path, Path(name)
        self.writer = imageio_ffmpeg.write_frames(str(self.temporary), (1280, 720), fps=10,
            codec='libx264', pix_fmt_in='rgb24', pix_fmt_out='yuv420p',
            output_params=['-crf', '20', '-movflags', '+faststart'])
        self.writer.send(None)
        self.teacher = teacher
        self.frames = 0
        self.last_timestamp = -1.
        self.trail = []

    def __call__(self, env, obs, action, info):
        if not obs['planner_due'] and info is None:
            return
        timestamp = float(obs['timestamp'])
        if timestamp == self.last_timestamp:
            return
        self.last_timestamp = timestamp
        p = env.p
        position = env.raw[:3].copy()
        self.trail.append(position)
        eye = position + np.array([-5., -8., 8.])
        view = p.computeViewMatrix(eye, position + np.array([2., 0., 0.]), [0., 0., 1.])
        projection = p.computeProjectionMatrixFOV(55, 848 / 600, .05, 45.)
        pixels = p.getCameraImage(848, 600, viewMatrix=view, projectionMatrix=projection,
                                 renderer=p.ER_TINY_RENDERER, physicsClientId=env.client)[2]
        outside = self.Image.fromarray(np.asarray(pixels, dtype=np.uint8).reshape(600, 848, 4)[..., :3])
        transform = np.array(projection).reshape(4, 4, order='F') @ np.array(view).reshape(4, 4, order='F')
        def screen(point):
            projected = transform @ np.r_[point, 1.]
            projected = projected[:3] / projected[3]
            return ((projected[0] + 1) * 424, (1 - projected[1]) * 300)
        overlay = self.ImageDraw.Draw(outside)
        if len(self.trail) > 1:
            overlay.line([screen(point) for point in self.trail], fill='#f5c451', width=3)
        x, y = screen(env.goal)
        overlay.ellipse([x - 8, y - 8, x + 8, y + 8], outline='#55efab', width=3)
        image = self.Image.new('RGB', (1280, 720), '#101827')
        image.paste(outside, (16, 86))
        image.paste(self.Image.fromarray(obs['frame']).resize((384, 384)), (880, 86))
        draw = self.ImageDraw.Draw(image)
        label = 'PRIVILEGED EXPERT PREVIEW' if self.teacher else 'LEARNED WAYPOINT PLANNER'
        draw.text((20, 15), label + ' / PHYSICAL SIMULATION', font=self.font, fill='#f4f6fb')
        draw.text((20, 48), 'Actual first evaluation episode | spectator view never enters student', font=self.font, fill='#aebed3')
        lines = ['ACTUAL 224 x 224 RGB CAMERA', 'JPEG 85 | 10 Hz planner', '80 Hz tracker | 240 Hz physics',
                 f'Simulation time: {timestamp:.3f} s', f'Camera time: {obs["frame_timestamp"]:.3f} s',
                 f'Distance: {np.linalg.norm(obs["state"][:3]):.2f} m',
                 f'Altitude: {obs["state"][-1]:.2f} m',
                 'Velocity: ' + ', '.join(f'{value:+.2f}' for value in action[:3])]
        if info:
            lines.append('SUCCESS' if info['success'] else ('COLLISION' if info['collision'] else
                         'OUT OF BOUNDS' if info['out_of_bounds'] else 'EPISODE TIME LIMIT'))
        for index, line in enumerate(lines):
            draw.text((880, 486 + index * 23), line, font=self.font, fill='#d3deed')
        self.writer.send(np.asarray(image))
        self.frames += 1

    def close(self, *, publish=True):
        self.writer.close()
        if publish and self.frames:
            # Hard-link creation is atomic and refuses an existing destination.
            os.link(self.temporary, self.path)
        self.temporary.unlink(missing_ok=True)
        return {'path': str(self.path) if publish and self.frames else None,
                'frames': self.frames, 'fps': 10, 'duration_seconds': self.frames / 10,
                'kind': 'simulator_teacher_preview' if self.teacher else 'simulator_learned_policy_replay',
                'timing': '10 Hz simulation cadence; final frame rounded up to next video frame',
                'source': 'same first evaluated episode, no independent replay'}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--environment', default='mixed', help='mixed or a family in the selected scene suite')
    parser.add_argument('--suite', choices=('outdoor-v1', 'diverse20-v1'),
                        help='Derived from checkpoint; legacy suite by default for teacher previews')
    parser.add_argument('--scene-perturbation', choices=('corrective-geometry-v1',),
                        help='Optional geometry recipe; tensor/camera/cadence contract remains unchanged')
    parser.add_argument('--start-seed', type=int, default=None)
    parser.add_argument('--episodes', type=int, default=None)
    parser.add_argument('--max-steps', type=int, default=4800)
    parser.add_argument('--max-seconds', type=float)
    parser.add_argument('--source-commit', default=None, help='Git commit for uploaded source without .git metadata')
    parser.add_argument('--video', type=Path, help='Record actual first evaluation episode as dual-view MP4')
    parser.add_argument('--device', choices=('mps', 'cpu'), default='mps', help='CPU is an explicit smoke-test option only')
    parser.add_argument('--modes', choices=MODES, nargs='+', default=['normal'])
    parser.add_argument('--teacher', action='store_true', help='Privileged geometric teacher baseline; no student evaluated')
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error('Choose a new output file')
    if not args.teacher and args.checkpoint is None:
        parser.error('--checkpoint is required for student evaluation')
    if args.video and not args.teacher and args.modes[0] != 'normal':
        parser.error('--video requires normal as the first mode to record the actual student camera')
    from .planner_sim import PlannerEnv, WaypointTracker, expert_waypoints, planner_settings
    predict = None
    provenance = {}
    suite = args.suite or 'outdoor-v1'
    if not args.teacher:
        import torch
        if args.device == 'mps':
            if not torch.backends.mps.is_available():
                parser.error('Studio MPS is required; CPU tests require explicit --device cpu')
            if os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK') == '1':
                parser.error('Disable PYTORCH_ENABLE_MPS_FALLBACK for explicit MPS evaluation')
        torch.set_num_threads(2)
        torch.manual_seed(0)
        torch.use_deterministic_algorithms(True)
        before = checkpoint_sha256(args.checkpoint)
        saved = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
        suite = checkpoint_suite(saved, args.suite)
        args.start_seed = args.start_seed if args.start_seed is not None else (300000 if suite == 'diverse20-v1' else 20000)
        args.episodes = args.episodes if args.episodes is not None else (40 if suite == 'diverse20-v1' else 6)
        split = validate_checkpoint(saved, planner_settings(suite), list(range(args.start_seed, args.start_seed + args.episodes)))
        # Strict checkpoint restoration never asks torchvision for pretrained weights.
        from .planner_model import MobileNetWaypointPlanner, load_planner_state
        model = MobileNetWaypointPlanner(pretrained=False, fine_tune_blocks=saved.get('config', {}).get('fine_tune_blocks', 3)).to(args.device)
        load_planner_state(model, saved)
        model.eval()
        def predict(frame, state):
            with torch.inference_mode():
                return model(torch.from_numpy(frame[None]).to(args.device),
                             torch.from_numpy(state[None]).to(args.device))[0].cpu().numpy()
        provenance = {'checkpoint': str(args.checkpoint), 'checkpoint_sha256': before,
                      'training_source_commit': saved.get('source_commit'), 'held_out_validation': split}
    args.start_seed = args.start_seed if args.start_seed is not None else (300000 if suite == 'diverse20-v1' else 20000)
    args.episodes = args.episodes if args.episodes is not None else (40 if suite == 'diverse20-v1' else 6)
    evaluation_families(suite, args.environment)
    evaluation_profile(suite, args.scene_perturbation)
    settings = planner_settings(suite)
    video = EvaluationVideo(args.video, teacher=args.teacher) if args.video else None
    try:
        result = evaluate_rollouts(predict, env_factory=PlannerEnv, tracker_factory=WaypointTracker,
            expert=expert_waypoints, environment=args.environment, start_seed=args.start_seed,
            episodes=args.episodes, max_steps=args.max_steps, modes=args.modes,
            teacher=args.teacher, max_seconds=args.max_seconds, frame_callback=video, suite=suite,
            scene_perturbation=args.scene_perturbation)
    except BaseException:
        if video:
            video.close(publish=False)
        raise
    if video:
        result['video'] = video.close()
    if not args.teacher and checkpoint_sha256(args.checkpoint) != before:
        raise RuntimeError('Checkpoint changed during evaluation')
    result.update(provenance)
    result.update({'created_utc': datetime.now(timezone.utc).isoformat(), 'source_commit': args.source_commit or source_commit(),
        'evaluator_source_sha256': checkpoint_sha256(Path(__file__)),
        'model_contract': MODEL_CONTRACT, 'environment_metadata': settings,
        'device': None if args.teacher else args.device, 'checkpoint_unchanged': not args.teacher,
        'physics_and_render': 'CPU PyBullet TinyRenderer; planner inference on declared device'})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as destination:
        json.dump(result, destination, indent=2, allow_nan=False)
        destination.write('\n')
    print(json.dumps({'output': str(args.output), 'status': result['status'], 'summary': result['summary']}), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
