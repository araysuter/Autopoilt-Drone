"""Compare frozen RGB metric depth with the aligned depth buffer on training-route teacher flights."""
import argparse
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import transformers
from transformers import AutoImageProcessor, AutoModelForDepthEstimation

from drone_nav.catalog_collection import CAMERA_PITCH_DEG, CatalogTeacher, CatalogVelocityEnv, smooth_route

REVISION = '8078d68a9c75a972131914f6afd0c1723be0da7f'
SEEDS = (1840001, 1840002, 1840003, 1840005, 1840009, 1840012, 1840016, 1840018)
STEPS = (0, 20, 60, 120, 180, 240)
ANGLE = np.arange(-35, 36)
CATEGORIES = ('all', 'box', 'pole', 'other_obstacle', 'background')


def aligned_exposure(env):
    """Replay the same exposure and require byte-identical encoded camera input."""
    original = env.slam_frame_jpeg
    render = env.p.getCameraImage
    outputs = []

    def capture(*args, **kwargs):
        image = render(*args, **kwargs)
        outputs.append(image)
        return image

    with patch.object(env.p, 'getCameraImage', capture):
        env._camera()
    if original != env.slam_frame_jpeg or len(outputs) != 1:
        raise ValueError('Exposure differs from the recorded camera image')
    width, height, _, buffer, segmentation = outputs[0]
    # For a 90 degree, square pinhole, the OpenGL buffer inverts to optical Z.
    z = .03 * 25 / (25 - (25 - .03) * np.asarray(buffer, dtype=np.float64).reshape(height, width))
    labels = np.asarray(segmentation).reshape(height, width) & ((1 << 24) - 1)
    kinds = np.full(labels.shape, 'background', dtype='U14')
    ids = iter(env.obstacle_ids)
    for obj in env.scene.obstacles:
        if obj.kind == 'tree':
            kinds[labels == next(ids)] = 'other_obstacle'
        category = 'box' if obj.kind == 'box' else 'pole'
        kinds[labels == next(ids)] = category
    if next(ids, None) is not None:
        raise ValueError('Unexpected obstacle ID ordering')
    return z, kinds


def sample_bearings(env, shape):
    rotation = np.asarray(env.p.getMatrixFromQuaternion(env.raw[3:7])).reshape(3, 3)
    pitch = np.deg2rad(CAMERA_PITCH_DEG)
    forward = rotation @ [np.cos(pitch), 0., np.sin(pitch)]
    up = rotation @ [-np.sin(pitch), 0., np.cos(pitch)]
    yaw = env.raw[9] + np.deg2rad(ANGLE)
    ray = np.column_stack((np.cos(yaw), np.sin(yaw), np.zeros(len(yaw))))
    along = ray @ forward
    height, width = shape
    x = np.floor(width / 2 * (1 + ray @ np.cross(forward, up) / along)).astype(int)
    y = np.floor(height / 2 * (1 - ray @ up / along)).astype(int)
    valid = (along > 0) & (x >= 0) & (x < width) & (y >= 0) & (y < height)
    return y.clip(0, height - 1), x.clip(0, width - 1), along, valid


def side_difference(ranges, angles):
    # Signed left - right difference in shoulder-sector lower quartile, capped at 4 m.
    left = np.minimum(ranges[(angles >= 10) & (angles <= 35)], 4.)
    right = np.minimum(ranges[(angles <= -10) & (angles >= -35)], 4.)
    if min(len(left), len(right)) < 15:
        return None
    return float(np.quantile(left, .25) - np.quantile(right, .25))


def summarize(frames):
    true = np.concatenate([f['truth_m'] for f in frames])
    pred = np.concatenate([f['estimate_m'] for f in frames])
    category = np.concatenate([f['geometry'] for f in frames])
    results = {}
    for kind in CATEGORIES:
        select = np.ones(len(true), dtype=bool) if kind == 'all' else category == kind
        near = select & (true <= 1)
        far = select & (true > 1)
        physical = select & (true <= 4)
        if not select.any():
            continue
        results[kind] = dict(rays=int(select.sum()), near=int(near.sum()), far=int(far.sum()),
                             false_clear=int((near & (pred > 1)).sum()),
                             false_blocked=int((far & (pred <= 1)).sum()),
                             within_4m=int(physical.sum()),
                             mae_within_4m=float(abs(pred[physical]-true[physical]).mean()) if physical.any() else None,
                             median_signed_within_4m=float(np.median(pred[physical]-true[physical])) if physical.any() else None)
    decisive = [f for f in frames if f['truth_left_minus_right_m'] is not None and abs(f['truth_left_minus_right_m']) >= .5]
    return dict(frames=len(frames), rays=results, decisive_views=len(decisive),
                wider_side_correct=sum(int(np.sign(f['truth_left_minus_right_m']) == np.sign(f['estimate_left_minus_right_m']))
                                       for f in decisive))


@torch.inference_mode()
def run(args):
    if args.weights.name != REVISION:
        raise ValueError('Expected pinned HF snapshot directory')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    processor = AutoImageProcessor.from_pretrained(args.weights, use_fast=False, local_files_only=True)
    model = AutoModelForDepthEstimation.from_pretrained(args.weights, local_files_only=True).cpu().eval()
    routes = {r['seed']: r for r in json.loads(args.routes.read_text())['routes']
              if r['split'] == 'train' and r['trainingEligible'] and r['scenario'] == 'baseline'}
    if not set(SEEDS) <= routes.keys():
        raise ValueError('Missing eligible training routes')
    args.output.mkdir(parents=True, exist_ok=False)
    frames = []
    for seed in SEEDS:
        route = routes[seed]
        with CatalogVelocityEnv(slam_size=448, max_steps=max(STEPS)+2) as env:
            env.reset_route(route)
            teacher = CatalogTeacher(env, smooth_route(route, env.scene))
            # The privileged motion replay reads only physics and the approved curve.
            # Render every selected exposure normally. Intermediate images are unused.
            render_camera = env._camera

            def sample_camera():
                if env.steps in STEPS:
                    return render_camera()
                return env._frame

            env._camera = sample_camera
            for step in range(max(STEPS)+1):
                if step in STEPS:
                    truth_z, kinds = aligned_exposure(env)
                    rgb = env.slam_frame.copy()
                    pixels = processor(images=rgb, return_tensors='pt').pixel_values
                    estimate = model(pixels).predicted_depth[:, None]
                    # Match the existing fpv_depth_trial inference and interpolation exactly.
                    estimate_z = torch.nn.functional.interpolate(estimate, size=rgb.shape[:2],
                        mode='bilinear', align_corners=False)[0, 0].numpy()
                    if not np.isfinite(estimate_z).all() or np.min(estimate_z) <= 0:
                        raise ValueError('Invalid metric depth')
                    y, x, along, valid = sample_bearings(env, truth_z.shape)
                    yp, xp, _, valid2 = sample_bearings(env, estimate_z.shape)
                    use = valid & valid2
                    true = truth_z[y[use], x[use]] / along[use]
                    pred = estimate_z[yp[use], xp[use]] / along[use]
                    frame = dict(seed=seed, family=route['family'], step=step, seconds=step/20,
                                 xyz=env.raw[:3].tolist(), quaternion_xyzw=env.raw[3:7].tolist(),
                                 camera_sha256=hashlib.sha256(env.slam_frame_jpeg).hexdigest(),
                                 heading_deg=ANGLE[use].tolist(), geometry=kinds[y[use], x[use]].tolist(),
                                 truth_m=true.tolist(), estimate_m=pred.tolist(),
                                 truth_left_minus_right_m=side_difference(true, ANGLE[use]),
                                 estimate_left_minus_right_m=side_difference(pred, ANGLE[use]))
                    frames.append(frame)
                    stem = f'{seed}-{step:03}'
                    (args.output / (stem+'.jpg')).write_bytes(env.slam_frame_jpeg)
                    np.savez_compressed(args.output / (stem+'.npz'), truth_z=truth_z.astype('float32'),
                                        estimate_z=estimate_z.astype('float32'))
                if step < max(STEPS):
                    _, _, done, cut, _ = env.step(teacher.action())
                    if done or cut:
                        break
            print(seed, route['family'], json.dumps(summarize([f for f in frames if f['seed']==seed])), flush=True)
    receipt = dict(model='depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf', revision=REVISION,
                   weights_sha256=hashlib.sha256((args.weights/'model.safetensors').read_bytes()).hexdigest(),
                   torch=torch.__version__, transformers=transformers.__version__, device='cpu-float32',
                   routes_sha256=hashlib.sha256(args.routes.read_bytes()).hexdigest(),
                   split='train', pose_source='CatalogTeacher physics replay', summary=summarize(frames), frames=frames)
    (args.output/'receipt.json').write_text(json.dumps(receipt))
    print(json.dumps(receipt['summary']), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--routes', type=Path, required=True)
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    run(parser.parse_args())
