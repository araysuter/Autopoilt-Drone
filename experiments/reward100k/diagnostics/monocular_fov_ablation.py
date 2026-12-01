"""Re-score paired central rays after cropping fixed 90-degree training images to approximately 60 degrees."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.spatial.transform import Rotation
from transformers import AutoImageProcessor, AutoModelForDepthEstimation

from monocular_depth_benchmark import REVISION
from drone_nav.catalog_collection import CAMERA_PITCH_DEG


def central_rays(record, size):
    angles = np.array(record['heading_deg'])
    rotation = Rotation.from_quat(record['quaternion_xyzw']).as_matrix()
    yaw = np.arctan2(rotation[1, 0], rotation[0, 0]) + np.deg2rad(angles)
    direction = np.column_stack((np.cos(yaw), np.sin(yaw), np.zeros(len(angles))))
    pitch = np.deg2rad(CAMERA_PITCH_DEG)
    forward = rotation @ [np.cos(pitch), 0., np.sin(pitch)]
    up = rotation @ [-np.sin(pitch), 0., np.cos(pitch)]
    along = direction @ forward
    # The original focal length is still 224 px in the cropped (unresized) pixels.
    col = np.floor(size / 2 + 224 * (direction @ np.cross(forward, up)) / along).astype(int)
    row = np.floor(size / 2 - 224 * (direction @ up) / along).astype(int)
    valid = (abs(angles) <= 25) & (along > 0) & (col >= 4) & (row >= 4) & (col < size-4) & (row < size-4)
    return valid, row[valid], col[valid], along[valid]


def score(frame_rows, name):
    truth = np.concatenate([f['truth_m'] for f in frame_rows])
    estimate = np.concatenate([f[name] for f in frame_rows])
    near, within = truth <= 1, truth <= 4
    return dict(rays=len(truth), within_4m=int(within.sum()), near=int(near.sum()),
                false_clear=int(np.sum(near & (estimate > 1))),
                false_blocked=int(np.sum(~near & (estimate <= 1))),
                mae_within_4m=float(abs(estimate[within]-truth[within]).mean()),
                median_signed_within_4m=float(np.median(estimate[within]-truth[within])))


@torch.inference_mode()
def run(args):
    original = json.loads((args.frames/'receipt.json').read_text())
    if original['split'] != 'train' or original['revision'] != REVISION or args.weights.name != REVISION:
        raise ValueError('Expected archive of the pinned frozen model on training data')
    if hashlib.sha256((args.weights/'model.safetensors').read_bytes()).hexdigest() != original['weights_sha256']:
        raise ValueError('Weights differ from original inference')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    processor = AutoImageProcessor.from_pretrained(args.weights, use_fast=False, local_files_only=True)
    model = AutoModelForDepthEstimation.from_pretrained(args.weights, local_files_only=True).cpu().eval()
    # Nearest even width to 448 * tan(30 degrees) = 258.65.
    size = 258
    offset = (448-size)//2
    rows = []
    for record in original['frames']:
        filename = args.frames / f"{record['seed']}-{record['step']:03}.jpg"
        if hashlib.sha256(filename.read_bytes()).hexdigest() != record['camera_sha256']:
            raise ValueError('JPEG hash mismatch')
        with Image.open(filename) as image:
            if image.size != (448, 448):
                raise ValueError('Unexpected camera size')
            cropped = image.convert('RGB').crop((offset, offset, offset+size, offset+size))
        pixels = processor(images=cropped, return_tensors='pt').pixel_values
        output = model(pixels).predicted_depth[:, None]
        z = torch.nn.functional.interpolate(output, size=(size,size), mode='bilinear',
                                            align_corners=False)[0,0].numpy()
        if not np.isfinite(z).all() or z.min() <= 0:
            raise ValueError('Invalid optical depth')
        use, row, col, along = central_rays(record, size)
        rows.append(dict(seed=record['seed'], step=record['step'], headings=np.asarray(record['heading_deg'])[use].tolist(),
                         truth_m=np.asarray(record['truth_m'])[use].tolist(),
                         original_m=np.asarray(record['estimate_m'])[use].tolist(),
                         cropped_m=(z[row, col]/along).tolist()))
    receipt = dict(source_model_revision=REVISION, original_camera_fov_degrees=90,
                   crop_width=size, crop_fov_degrees=float(2*np.rad2deg(np.arctan(size/448))),
                   scope='same training frames and common level bearings within ±25 degrees, 4 pixel crop edge guard',
                   frame_count=len(rows), full_image=score(rows, 'original_m'), cropped_image=score(rows,'cropped_m'),
                   frames=rows)
    with args.output.open('x') as handle:
        json.dump(receipt, handle)
    print(json.dumps({k:v for k,v in receipt.items() if k!='frames'}),flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--frames', type=Path, required=True)
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    run(parser.parse_args())
