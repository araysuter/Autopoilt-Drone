#!/usr/bin/env python3
"""Build bounded action9 recovery caches, or wrap verified old anchor features."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('dagger', 'anchor'))
    parser.add_argument('--source-manifest', required=True, type=Path)
    parser.add_argument('--source-manifest-sha256', required=True, help='SHA256 of the exact --source-manifest file')
    parser.add_argument('--anchor-data-manifest-sha256', help='Anchor mode also verifies the underlying original data manifest')
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--parent-checkpoint', required=True, type=Path)
    parser.add_argument('--parent-sha256', required=True)
    parser.add_argument('--teacher-quality-report', type=Path)
    parser.add_argument('--teacher-quality-report-sha256')
    parser.add_argument('--max-seconds', type=float, default=300)
    args = parser.parse_args(argv)
    from drone_nav.recovery_features import (build_recovery_feature_cache, register_anchor_cache,
                                             sha256, validate_recovery_cache)
    if sha256(args.parent_checkpoint) != args.parent_sha256:
        parser.error('frozen original encoder parent checkpoint SHA256 differs')
    if os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK', '0').lower() not in ('0', 'false', ''):
        parser.error('disable silent MPS CPU fallback')
    import torch
    from drone_nav.action_temporal_model import ActionTemporalWaypointPlanner
    torch.set_num_threads(2)
    # Loading is CPU-only; the encoder tensor identity is context-independent.
    model = ActionTemporalWaypointPlanner(context_length=128)
    saved = torch.load(args.parent_checkpoint, map_location='cpu', weights_only=False)
    model.load_parent(saved, checkpoint_sha256=args.parent_sha256)
    model.eval().requires_grad_(False)
    encoder_hash = model.parameter_metadata()['encoder_sha256']
    if args.mode == 'anchor':
        if not args.anchor_data_manifest_sha256:
            parser.error('anchor requires --anchor-data-manifest-sha256 for the underlying original data')
        result = register_anchor_cache(args.source_manifest, args.output,
            parent_checkpoint=args.parent_checkpoint, expected_parent_sha256=args.parent_sha256,
            encoder_sha256=encoder_hash, expected_source_manifest_sha256=args.anchor_data_manifest_sha256,
            expected_legacy_cache_sha256=args.source_manifest_sha256)
    else:
        if not args.teacher_quality_report or not args.teacher_quality_report_sha256:
            parser.error('dagger requires the approved teacher quality report and its SHA256')
        if not torch.backends.mps.is_available():
            parser.error('Studio MPS unavailable; no device fallback')
        torch.manual_seed(0)
        torch.use_deterministic_algorithms(True)
        model = model.float().to('mps')
        @torch.inference_mode()
        def encode(frames):
            result = model.encode_frames(torch.from_numpy(frames).to('mps'))
            if result.dtype != torch.float32 or result.device.type != 'mps':
                raise ValueError('feature encoder must actually produce FP32 on MPS')
            return result.cpu().numpy()
        result = build_recovery_feature_cache(args.source_manifest, args.output, encode,
            parent_checkpoint=args.parent_checkpoint, expected_parent_sha256=args.parent_sha256,
            encoder_sha256=encoder_hash, teacher_quality_report=args.teacher_quality_report,
            teacher_quality_report_sha256=args.teacher_quality_report_sha256,
            expected_source_manifest_sha256=args.source_manifest_sha256, batch_size=128,
            max_seconds=args.max_seconds, device='mps')
    manifest = validate_recovery_cache(result, require_complete=False)
    print(json.dumps({'manifest': str(result), 'manifest_sha256': sha256(result), 'status': manifest['status'],
                      'source_name': manifest['source_name'], 'episodes': len(manifest['episodes']),
                      'observed_rows': manifest['n'], 'included_endpoints': manifest['included_count'],
                      'encoder_sha256': encoder_hash}, allow_nan=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
