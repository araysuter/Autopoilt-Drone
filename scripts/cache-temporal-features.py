#!/usr/bin/env python3
"""Cache original Studio images through the immutable best98 frozen encoder."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def calibration_parity_metrics(stream_features, batch_features, stream_parent, cached_zero, batch_parent):
    """Assert FP32 encoder and zero-residual waypoint agreement; record errors."""
    import numpy as np
    metrics = {
        "stream_batch_feature_max_abs": float(np.max(np.abs(stream_features - batch_features))),
        "cached_zero_vs_stream_parent_max_abs": float(np.max(np.abs(cached_zero - stream_parent))),
        "cached_zero_vs_batch_parent_max_abs": float(np.max(np.abs(cached_zero - batch_parent))),
        "feature_atol": 1e-5, "feature_rtol": 1e-4, "waypoint_atol_m": 1e-5, "sample_frames": len(stream_features),
    }
    # Print measured values before assertions so a failed probe retains evidence.
    print(json.dumps({"streaming_parity": metrics}), flush=True)
    np.testing.assert_allclose(stream_features, batch_features, rtol=1e-4, atol=1e-5,
                               err_msg="streaming batch1 vs cache batch128 features differ")
    np.testing.assert_allclose(cached_zero, stream_parent, rtol=0., atol=1e-5,
                               err_msg="zero residual cached output differs from streaming parent")
    np.testing.assert_allclose(cached_zero, batch_parent, rtol=0., atol=1e-5,
                               err_msg="zero residual cached output differs from batched parent")
    return metrics


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--parent-checkpoint", type=Path, required=True)
    parser.add_argument("--parent-sha256", required=True)
    parser.add_argument("--batch-size", type=int, choices=(64, 128), default=64)
    parser.add_argument("--max-seconds", type=float, default=300.)
    parser.add_argument("--calibrate", action="store_true", help="Measure bounded 64/128-frame batches before caching")
    args = parser.parse_args(argv)
    if os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "1":
        raise RuntimeError("MPS fallback must remain disabled")
    import numpy as np
    import torch
    from drone_nav.temporal_data import build_feature_cache, load_sequence_audit, sha256
    from drone_nav.temporal_model import TemporalWaypointPlanner
    if not torch.backends.mps.is_available():
        raise RuntimeError("Studio PyTorch MPS is required; no fallback")
    if sha256(args.parent_checkpoint) != args.parent_sha256:
        raise ValueError("immutable parent checkpoint SHA256 differs")
    torch.set_num_threads(2)
    torch.manual_seed(0)
    model = TemporalWaypointPlanner()
    saved = torch.load(args.parent_checkpoint, map_location="cpu", weights_only=False)
    model.load_parent(saved, checkpoint_sha256=args.parent_sha256)
    model.to("mps").eval()
    encoder_hash = model.parameter_metadata()["encoder_sha256"]

    def encode(frames):
        with torch.inference_mode():
            result = model.encode_frames(torch.from_numpy(frames).to("mps"))
            return result.detach().to(device="cpu", dtype=torch.float32).numpy()

    if args.calibrate:
        audit, source, _ = load_sequence_audit(args.audit, check_source_hashes=False)
        root = Path(audit["source_manifest"]).parent
        chunks, state_chunks, available = [], [], 0
        for episode in source["episodes"]:
            frames = np.load(root / episode["frames"], mmap_mode="r", allow_pickle=False)
            chunk = np.array(frames[:min(episode["n"], 128 - available)], copy=True)
            chunks.append(chunk)
            states = np.load(root / episode["states"], mmap_mode="r", allow_pickle=False)
            state_chunks.append(np.array(states[:len(chunk)], copy=True))
            available += len(chunk)
            if available == 128:
                break
        sample = np.concatenate(chunks)
        sample_states = np.concatenate(state_chunks)
        if len(sample) < 128:
            raise ValueError("64/128 calibration requires at least 128 source observations")
        timings = {}
        reference = None
        for size in (64, 128):
            encode(sample[:size])
            torch.mps.synchronize()
            start = time.monotonic()
            results = [encode(sample[offset:offset + size]) for offset in range(0, 128, size)]
            torch.mps.synchronize()
            seconds = time.monotonic() - start
            joined = np.concatenate(results)
            if reference is None:
                reference = joined
            else:
                np.testing.assert_allclose(joined, reference, rtol=1e-4, atol=1e-5,
                                           err_msg="MPS batch calibration features differ")
            timings[str(size)] = {"seconds": seconds, "frames_per_second": 128 / seconds}
        # The final joined array came from the measured batch128 encoder.
        stream_features = np.concatenate([encode(sample[i:i + 1]) for i in range(8)])
        with torch.inference_mode():
            images = torch.from_numpy(sample).to("mps")
            states = torch.from_numpy(sample_states).to("mps")
            stream_parent = torch.cat([model.parent(images[i:i + 1], states[i:i + 1]) for i in range(8)])
            batch_parent = model.parent(images, states)[:8]
            cached_zero = model.forward_features(
                torch.from_numpy(joined[:8]).to("mps")[:, None], states[:8, None],
                torch.ones(8, dtype=torch.long, device="mps"))
            parity = calibration_parity_metrics(
                stream_features, joined[:8], stream_parent.cpu().numpy(),
                cached_zero.cpu().numpy(), batch_parent.cpu().numpy())
        print(json.dumps({"calibration": timings, "streaming_parity": parity,
                          "selected_batch_size": args.batch_size}), flush=True)
    path = build_feature_cache(args.audit, args.output, encode,
                               parent_checkpoint=args.parent_checkpoint,
                               expected_parent_sha256=args.parent_sha256,
                               encoder_sha256=encoder_hash, batch_size=args.batch_size,
                               max_seconds=args.max_seconds,
                               progress_callback=lambda event: print(json.dumps(event), flush=True))
    print(json.dumps({"manifest": str(path), "sha256": sha256(path),
                      "status": json.loads(path.read_text())["status"]}), flush=True)


if __name__ == "__main__":
    main()
