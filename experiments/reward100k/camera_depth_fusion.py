"""Experimental calibrated monocular depth: wide view plus a magnified centre crop.

The untouched RGB frame remains available to policy/SLAM. Depth is an auxiliary,
fallible estimate, never a ground-truth range sensor. Calibration, depth scale and
model performance must be validated for each camera and operating domain.
"""
from dataclasses import dataclass
from pathlib import Path
import json
import numpy as np


@dataclass(frozen=True)
class CameraProfile:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    # Rotation maps optical coordinates (right, down, forward) to body (forward, left, up).
    optical_to_body: tuple
    camera_in_body_m: tuple = (0., 0., 0.)

    def __post_init__(self):
        rotation = np.asarray(self.optical_to_body, dtype=float)
        offset = np.asarray(self.camera_in_body_m, dtype=float)
        if (self.width <= 0 or self.height <= 0 or not np.isfinite([self.fx, self.fy, self.cx, self.cy]).all()
                or self.fx <= 0 or self.fy <= 0 or rotation.shape != (3, 3)
                or offset.shape != (3,) or not np.isfinite(rotation).all() or not np.isfinite(offset).all()
                or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5)
                or not np.isclose(np.linalg.det(rotation), 1., atol=1e-5)):
            raise ValueError('Invalid intrinsics or camera extrinsics')

    @classmethod
    def from_json(cls, path):
        """Load rectified pinhole intrinsics and optical-to-body extrinsics from JSON.

        Required keys are width, height, fx, fy, cx, cy, optical_to_body;
        camera_in_body_m is optional. Distorted imagery must first be rectified.
        Calibration and metric depth performance remain camera/domain-specific.
        """
        with Path(path).open(encoding='utf-8') as stream:
            return cls(**json.load(stream))

    @classmethod
    def simulator_90deg(cls, size=448, pitch_deg=-20.):
        """Profile of CatalogVelocityEnv's square camera, not a real camera calibration."""
        p = np.deg2rad(pitch_deg)
        forward = np.array([np.cos(p), 0., np.sin(p)])
        up = np.array([-np.sin(p), 0., np.cos(p)])
        right = np.cross(forward, up)
        return cls(size, size, size / 2, size / 2, size / 2, size / 2,
                   tuple(map(tuple, np.column_stack((right, -up, forward)))), (.06, 0., .025))


@dataclass(frozen=True)
class DepthResult:
    optical_z_m: np.ndarray  # NaN means unknown; meters along optical axis
    confidence: np.ndarray  # heuristic cross-view agreement, NOT calibrated probability
    observed: np.ndarray
    step: int


class HFMetricDepth:
    """Local pinned metric Depth Anything V2 snapshot; one batched model call.

    MPS must be available when requested. No silent CPU fallback, download, or
    model substitution. Input preprocessing resizes each view to model dimensions.
    """
    def __init__(self, snapshot, device='mps'):
        import torch
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation
        snapshot = Path(snapshot)
        if not snapshot.is_dir():
            raise ValueError('Expected a locally cached, pinned model snapshot directory')
        if device == 'mps' and not torch.backends.mps.is_available():
            raise RuntimeError('MPS is unavailable')
        self.torch = torch
        self.device = torch.device(device)
        self.processor = AutoImageProcessor.from_pretrained(snapshot, use_fast=False, local_files_only=True)
        self.model = AutoModelForDepthEstimation.from_pretrained(snapshot, local_files_only=True).eval().to(self.device)
        if getattr(self.model.config, 'depth_estimation_type', None) != 'metric':
            raise ValueError('Model config must explicitly declare metric depth')

    def __call__(self, images):
        torch = self.torch
        with torch.inference_mode():
            pixels = self.processor(images=images, return_tensors='pt').pixel_values.to(self.device)
            pred = self.model(pixel_values=pixels).predicted_depth[:, None]
            # Both images share dimensions before processing; return separate arrays.
            pred = torch.nn.functional.interpolate(pred, size=images[0].shape[:2], mode='bilinear', align_corners=False)
            return pred[:, 0].cpu().numpy()


class WideCenterDepth:
    def __init__(self, profile, backend, *, center_fraction=None, center_horizontal_fov_deg=None, interval_steps=1,
                 min_depth=.05, max_depth=20., agreement_relative=.25):
        if center_fraction is not None and center_horizontal_fov_deg is not None:
            raise ValueError('Specify a crop fraction or target field of view, not both')
        if center_horizontal_fov_deg is not None:
            # The crop remains image-centered and preserves aspect ratio. Binary
            # search handles a calibrated principal point away from image center.
            def fov(fraction):
                half = profile.width * fraction / 2
                middle = profile.width / 2 - profile.cx
                return np.rad2deg(np.arctan((middle + half) / profile.fx)
                                  - np.arctan((middle - half) / profile.fx))
            if not np.isfinite(center_horizontal_fov_deg) or not 0 < center_horizontal_fov_deg <= fov(1.):
                raise ValueError('Target crop FOV must fit within the calibrated image')
            lo, hi = 0., 1.
            for _ in range(48):
                mid = (lo + hi) / 2
                if fov(mid) < center_horizontal_fov_deg:
                    lo = mid
                else:
                    hi = mid
            center_fraction = (lo + hi) / 2
        elif center_fraction is None:
            # Retain the frozen simulator experiment's 258/448 crop by default.
            center_fraction = 258/448
        if not (0 < center_fraction <= 1 and interval_steps >= 1 and 0 < min_depth < max_depth and agreement_relative > 0):
            raise ValueError('Invalid depth settings')
        self.profile, self.backend = profile, backend
        self.fraction, self.interval = center_fraction, interval_steps
        self.min_depth, self.max_depth = min_depth, max_depth
        self.agreement = agreement_relative
        self.last = None

    @property
    def center_horizontal_fov_deg(self):
        """Crop field of view from calibrated intrinsics, including off-center principal points."""
        width = max(1, round(self.profile.width * self.fraction))
        left = (self.profile.width - width) // 2
        return float(np.rad2deg(np.arctan((left + width - self.profile.cx) / self.profile.fx)
                                - np.arctan((left - self.profile.cx) / self.profile.fx)))

    def reset(self):
        self.last = None

    def update(self, rgb, step):
        import torch
        import torch.nn.functional as F
        if rgb.shape != (self.profile.height, self.profile.width, 3) or rgb.dtype != np.uint8:
            raise ValueError('Expected calibrated uint8 RGB frame')
        if not isinstance(step, (int, np.integer)) or step < 0:
            raise ValueError('step must be a nonnegative integer')
        if self.last is not None:
            if step < self.last.step:
                raise ValueError('Reset depth state between episodes')
            if step - self.last.step < self.interval:
                return self.last
        h, w = rgb.shape[:2]
        ch, cw = max(1, round(h * self.fraction)), max(1, round(w * self.fraction))
        y0, x0 = (h - ch) // 2, (w - cw) // 2
        # Resize only the crop, leaving the caller's full RGB input untouched.
        crop = torch.from_numpy(rgb[y0:y0+ch, x0:x0+cw].copy()).permute(2, 0, 1)[None].float()
        crop = F.interpolate(crop, size=(h, w), mode='bilinear', align_corners=False)[0].permute(1, 2, 0).clamp(0, 255).byte().numpy()
        prediction = np.asarray(self.backend([rgb, crop]), dtype=np.float32)
        if prediction.shape != (2, h, w):
            raise ValueError('Depth backend must return batch x height x width')
        wide = prediction[0].copy()
        center = F.interpolate(torch.from_numpy(prediction[1])[None, None], size=(ch, cw), mode='bilinear', align_corners=False)[0, 0].numpy()
        valid = lambda x: np.isfinite(x) & (x >= self.min_depth) & (x <= self.max_depth)
        wide_ok, center_ok = valid(wide), valid(center)
        fused = np.where(wide_ok, wide, np.nan)
        confidence = np.where(wide_ok, .25, 0.).astype(np.float32)
        target = fused[y0:y0+ch, x0:x0+cw]
        conf = confidence[y0:y0+ch, x0:x0+cw]
        both = wide_ok[y0:y0+ch, x0:x0+cw] & center_ok
        agree = both & (np.abs(wide[y0:y0+ch, x0:x0+cw] - center) <= self.agreement * np.minimum(wide[y0:y0+ch, x0:x0+cw], center))
        # Conservative fusion is a heuristic, not a certified collision guarantee.
        target[center_ok & ~both] = center[center_ok & ~both]
        target[both] = np.minimum(target[both], center[both])
        conf[center_ok & ~both] = .25
        conf[both] = .1
        conf[agree] = 1.
        self.last = DepthResult(fused, confidence, np.isfinite(fused), int(step))
        return self.last


def project_scan(result, profile, *, body_to_level=None, bins=360, min_height=-.35, max_height=.35,
                 min_confidence=.1):
    """Project depth endpoints to a body-origin horizontal polar scan.

    body_to_level rotates body axes into a forward/left/up frame with roll and
    pitch compensated (yaw arbitrary). Unknown bins are NaN, never free space.
    Height limits are relative to body origin. Rotations must be supplied from
    an independent estimator, not privileged simulator state in deployment.
    """
    if bins <= 0 or min_height > max_height or not 0 <= min_confidence <= 1:
        raise ValueError('Invalid scan settings')
    if result.optical_z_m.shape != (profile.height, profile.width):
        raise ValueError('Depth size does not match camera calibration')
    rotation = np.eye(3) if body_to_level is None else np.asarray(body_to_level, dtype=float)
    if (rotation.shape != (3, 3) or not np.isfinite(rotation).all()
            or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5)
            or not np.isclose(np.linalg.det(rotation), 1., atol=1e-5)):
        raise ValueError('Invalid body-to-level rotation')
    z = np.asarray(result.optical_z_m)
    observed = np.asarray(result.observed)
    confidence = np.asarray(result.confidence)
    if observed.shape != z.shape or observed.dtype != np.bool_ or confidence.shape != z.shape:
        raise ValueError('Depth mask and confidence must match depth dimensions')
    if (not np.isfinite(confidence).all() or (confidence < 0).any() or (confidence > 1).any()
            or not np.isfinite(z[observed]).all() or (z[observed] <= 0).any()):
        raise ValueError('Observed depth and confidence must be finite and valid')
    rows, cols = np.nonzero(observed & (confidence >= min_confidence))
    # Explicit small-vector arithmetic avoids large Accelerate BLAS matmul calls,
    # which set spurious IEEE flags on Studio even for finite, bounded inputs.
    # A finite check is still mandatory: unknown depth is represented only by the mask.
    with np.errstate(over='raise', invalid='raise', divide='raise'):
        optical = np.stack(((cols-profile.cx)*z[rows, cols]/profile.fx,
                            (rows-profile.cy)*z[rows, cols]/profile.fy, z[rows, cols]), axis=1)
        r = np.asarray(profile.optical_to_body, dtype=float)
        offset = np.asarray(profile.camera_in_body_m, dtype=float)
        body = np.column_stack([optical[:, 0]*r[i, 0] + optical[:, 1]*r[i, 1]
                                + optical[:, 2]*r[i, 2] + offset[i] for i in range(3)])
        points = np.column_stack([body[:, 0]*rotation[i, 0] + body[:, 1]*rotation[i, 1]
                                  + body[:, 2]*rotation[i, 2] for i in range(3)])
    if not np.isfinite(points).all():
        raise ValueError('Non-finite projected depth points')
    select = (points[:, 2] >= min_height) & (points[:, 2] <= max_height)
    points = points[select]
    distance = np.linalg.norm(points[:, :2], axis=1)
    index = np.floor((np.arctan2(points[:, 1], points[:, 0]) % (2*np.pi)) * bins / (2*np.pi)).astype(int) % bins
    scan = np.full(bins, np.inf)
    np.minimum.at(scan, index, distance)
    scan[~np.isfinite(scan)] = np.nan
    return scan
