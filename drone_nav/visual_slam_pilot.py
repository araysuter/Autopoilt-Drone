"""Measure Stella from camera-only video using matching lens calibration."""

import argparse
from collections import Counter
from contextlib import closing
import json
from time import monotonic

import numpy as np

from .visual_slam import MAP_CONTRACT, STELLA_REVISION, StellaVisualSlam


def run(video, intrinsics, distortion, *, max_frames=0, fps=None, camera_pitch_deg=0.0):
    from imageio_ffmpeg import read_frames

    fx, fy, cx, cy = intrinsics
    camera = [[fx, 0, cx], [0, fy, cy], [0, 0, 1]]
    durations = []
    states = Counter()
    inliers = []
    map_cells = []
    first_tracked = None
    longest_lost = consecutive_lost = 0
    with closing(read_frames(str(video), pix_fmt="rgb24")) as decoded:
        metadata = next(decoded)
        width, height = metadata["size"]
        fps = fps if fps is not None else metadata["fps"]
        if not np.isfinite(fps) or fps <= 0:
            raise ValueError("A positive constant video frame rate is required")
        with StellaVisualSlam(camera, image_size=(height, width), fps=fps,
                              distortion=distortion, camera_pitch_deg=camera_pitch_deg) as slam:
            start = monotonic()
            for frame_index, frame in enumerate(decoded):
                if max_frames and frame_index >= max_frames:
                    break
                rgb = np.frombuffer(frame, np.uint8).reshape(height, width, 3)
                result = slam.update(rgb, frame_index / fps)
                states[result.status] += 1
                durations.append(result.processing_ms)
                if result.status == "tracked":
                    if first_tracked is None:
                        first_tracked = frame_index / fps
                    inliers.append(result.inliers)
                    map_cells.append(int(result.raster[0].sum()))
                consecutive_lost = consecutive_lost + 1 if result.status == "lost" else 0
                longest_lost = max(consecutive_lost, longest_lost)
            elapsed = monotonic() - start
    if not durations:
        raise ValueError("No video frames were decoded")
    return {
        "contract": MAP_CONTRACT,
        "stella_expected_source_revision": STELLA_REVISION,
        "video_dimensions": [width, height],
        "input_fps": fps,
        "frames": len(durations),
        "states": dict(states),
        "tracked_fraction": states["tracked"] / len(durations),
        "tracked_fraction_after_initialization": (
            states["tracked"] / (len(durations) - round(first_tracked * fps))
            if first_tracked is not None else None
        ),
        "first_tracked_seconds": first_tracked,
        "longest_lost_seconds": longest_lost / fps,
        "median_inliers_tracked": float(np.median(inliers)) if inliers else None,
        "median_landmark_cells_tracked": float(np.median(map_cells)) if map_cells else None,
        "bridge_median_ms": float(np.median(durations)),
        "bridge_p95_ms": float(np.percentile(durations, 95)),
        "end_to_end_frames_per_second": len(durations) / elapsed,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", help="Constant-frame-rate monocular RGB clip")
    parser.add_argument("--intrinsics", type=float, required=True, nargs=4,
                        metavar=("FX", "FY", "CX", "CY"))
    parser.add_argument("--distortion", type=float, nargs=5, default=(0.0,) * 5,
                        metavar=("K1", "K2", "P1", "P2", "K3"))
    parser.add_argument("--fps", type=float, help="Override the constant frame rate from the video header")
    parser.add_argument("--camera-pitch-deg", type=float, default=0.0,
                        help="Fixed camera elevation relative to a level launch, negative points down")
    parser.add_argument("--max-frames", type=int, default=0, help="Process at most this many frames")
    args = parser.parse_args()
    if args.max_frames < 0:
        parser.error("--max-frames must be nonnegative")
    result = run(args.video, args.intrinsics, args.distortion, max_frames=args.max_frames,
                 fps=args.fps, camera_pitch_deg=args.camera_pitch_deg)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
