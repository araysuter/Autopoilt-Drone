#!/usr/bin/env python3
"""Encode actual epoch6-policy material RGB on Studio MPS and verify live parity."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-manifest', type=Path, required=True)
    parser.add_argument('--source-manifest-sha256', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--parent-checkpoint', type=Path, required=True)
    parser.add_argument('--parent-sha256', required=True)
    parser.add_argument('--teacher-quality-report', type=Path, required=True)
    parser.add_argument('--teacher-quality-report-sha256', required=True)
    parser.add_argument('--max-seconds', type=float, default=300.)
    args = parser.parse_args(argv)
    if os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK', '0').lower() not in ('0', 'false', ''):
        parser.error('MPS fallback must remain disabled')
    from drone_nav.current_policy_collection import validate_current_policy_manifest
    raw = validate_current_policy_manifest(args.source_manifest, check_hashes=False)
    if raw.get('production_eligible') is not True or raw.get('encoder_parent_checkpoint_sha256') != args.parent_sha256:
        parser.error('require production current-policy RGB and its distinct original frozen encoder parent')
    import torch
    from drone_nav.action_temporal_model import ActionTemporalWaypointPlanner
    from drone_nav.current_policy_features import build_current_policy_feature_cache, validate_current_policy_feature_cache
    from drone_nav.recovery_features import sha256
    if not torch.backends.mps.is_available():
        parser.error('Studio MPS is required; no device fallback')
    if sha256(args.parent_checkpoint) != args.parent_sha256:
        parser.error('immutable original encoder checkpoint SHA256 differs')
    torch.set_num_threads(2)
    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True)
    model = ActionTemporalWaypointPlanner(context_length=128)
    model.load_parent(torch.load(args.parent_checkpoint, map_location='cpu', weights_only=False),
                      checkpoint_sha256=args.parent_sha256)
    model.eval().requires_grad_(False).float().to('mps')
    encoder_hash = model.parameter_metadata()['encoder_sha256']
    @torch.inference_mode()
    def encode(frames):
        result = model.encode_frames(torch.from_numpy(frames).to('mps'))
        if result.dtype != torch.float32 or result.device.type != 'mps':
            raise ValueError('actual material RGB must produce FP32 features on MPS')
        return result.cpu().numpy()
    path = build_current_policy_feature_cache(args.source_manifest, args.output, encode,
        parent_checkpoint=args.parent_checkpoint, expected_parent_sha256=args.parent_sha256,
        encoder_sha256=encoder_hash, teacher_quality_report=args.teacher_quality_report,
        expected_source_manifest_sha256=args.source_manifest_sha256,
        teacher_quality_report_sha256=args.teacher_quality_report_sha256,
        batch_size=128, max_seconds=args.max_seconds, device='mps',
        progress_callback=lambda event: print(json.dumps(event), flush=True))
    value = validate_current_policy_feature_cache(path, require_complete=False)
    print(json.dumps({'sidecar': str(path), 'sha256': sha256(path), 'status': value['status'],
                      'base_cache_ref': value['base_cache_ref'], 'parity_report_ref': value['parity_report_ref'],
                      'encoder_sha256': encoder_hash}), flush=True)


if __name__ == '__main__':
    main()
