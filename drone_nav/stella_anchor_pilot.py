"""Compare initialization anchors on matched prefixes of recorded simulator JPEG clips.

Run with python -m drone_nav.stella_anchor_pilot MANIFEST --route DIR
--bridge PATH --vocabulary PATH --output JSON. Repeat --route to include more
routes. As an alternative, pass a directory of previously extracted clips
in place of MANIFEST and its --route arguments. Each clip contains jpeg.bin
and clip.json with camera, mapper_config, offsets, timestamps, physics_xyz,
route, family and scenario. No simulator state reaches Stella.
"""
import argparse
import hashlib
from contextlib import contextmanager
from io import BytesIO
import json
import os
from pathlib import Path
import sys
import tempfile
import time

import numpy as np
from PIL import Image

from .visual_slam import StellaVisualSlam


def radial_errors(samples):
    """Estimate scale on early motion and test later radial displacement per lineage."""
    errors = []
    for lineage in {row[0] for row in samples}:
        rows = [row for row in samples if row[0] == lineage]
        if len(rows) < 12:
            continue
        positions = np.asarray([row[1] for row in rows])
        truth = np.asarray([row[2] for row in rows])
        radius = np.linalg.norm(positions - positions[0], axis=1)
        metres = np.linalg.norm(truth - truth[0], axis=1)
        split = len(rows) // 2
        early = radius[:split]
        if metres[:split].max() < .1 or np.dot(early, early) < 1e-10:
            continue
        scale = np.dot(early, metres[:split]) / np.dot(early, early)
        errors.extend(abs(radius[split:] * scale - metres[split:]).tolist())
    return errors


@contextmanager
def feature_bridge(bridge, min_size):
    """Append the opt-in research setting to the adapter's private per-run YAML."""
    if min_size is None:
        yield bridge
        return
    if type(min_size) is not int or min_size < 1:
        raise ValueError('ORB node min_size must be a positive integer')
    with tempfile.TemporaryDirectory() as temp:
        wrapper = Path(temp) / 'research-bridge'
        binary = str(Path(bridge).resolve())
        # macOS strips DYLD_LIBRARY_PATH when launching system /bin/sh.
        # Use the same local Python runtime that launches the baseline bridge.
        wrapper.write_text(
            f'#!{sys.executable}\n'
            'import os, sys\n'
            'with open(sys.argv[1], "a", encoding="utf-8") as config:\n'
            f'    config.write("\\nPreprocessing:\\n  min_size: {min_size}\\n")\n'
            f'os.execv({binary!r}, [{binary!r}, *sys.argv[1:]])\n'
        )
        wrapper.chmod(0o700)
        yield str(wrapper)


def replay(directory, bridge, vocabulary, candidate):
    meta = json.loads((directory / 'clip.json').read_text())
    packed = (directory / 'jpeg.bin').read_bytes()
    camera = meta['camera']
    offsets = meta['offsets']
    timestamps = meta['timestamps']
    if (len(offsets) != len(timestamps) + 1 or len(meta['physics_xyz']) != len(timestamps)
            or offsets[0] != 0 or offsets[-1] != len(packed) or np.any(np.diff(offsets) <= 0)
            or not len(timestamps) or not np.allclose(np.diff(timestamps), 1 / camera['fps'])):
        raise ValueError('Clip timing or byte offsets disagree')
    anchor = camera['initialization_anchor_seconds'] if candidate is None else candidate
    samples, latency, late = [], [], []
    first = None
    with StellaVisualSlam(camera['matrix'], bridge=bridge, vocabulary=vocabulary,
                          image_size=(camera['height'], camera['width']), fps=camera['fps'],
                          camera_pitch_deg=camera['pitch_deg'], initialization_anchor_seconds=anchor,
                          **meta['mapper_config']) as slam:
        start = None
        for index, stamp in enumerate(timestamps):
            with Image.open(BytesIO(packed[offsets[index]:offsets[index + 1]])) as im:
                rgb = np.asarray(im.convert('RGB'))
            if start is None:
                start = time.monotonic() - stamp
            due = start + stamp
            time.sleep(max(0, due - time.monotonic()))
            response = slam.update(rgb, stamp)
            late.append(1000 * (time.monotonic() - due))
            latency.append(response.processing_ms)
            if response.status == 'tracked':
                samples.append((response.map_lineage, response.position, meta['physics_xyz'][index]))
                if first is None:
                    first = stamp - timestamps[0]
    errors = radial_errors(samples)
    return dict(route=meta['route'], family=meta['family'], scenario=meta['scenario'],
                source_frames=meta['source_frames'], frames=len(timestamps), anchor_seconds=anchor,
                tracked=len(samples), first_tracked_seconds=first,
                bridge_p50_ms=float(np.median(latency)), bridge_p95_ms=float(np.percentile(latency, 95)),
                completion_over_period=sum(v > 1000 / camera['fps'] for v in late),
                heldout_radial_frames=len(errors),
                heldout_radial_mae_m=float(np.mean(errors)) if errors else None)


def extract_prefixes(manifest, requested, max_frames, destination):
    """Build private matched clips from a frozen local train or validation collection."""
    source = json.loads(manifest.read_text())
    if source['split'] not in ('train', 'validation') or len(set(requested)) != len(requested) or max_frames < 1:
        raise ValueError('Supply unique training or validation route directories and a positive prefix length')
    by_directory = {row['directory']: row for row in source['episodes']}
    for route in requested:
        row = by_directory[route]
        directory = (manifest.parent / route).resolve()
        if directory.parent != manifest.parent.resolve():
            raise ValueError('Expected a route directly under the selected split')
        for name, field in [('data.npz', 'sha256'), ('qa.npz', 'qa_sha256')]:
            with (directory / name).open('rb') as stream:
                checksum = hashlib.sha256()
                for block in iter(lambda: stream.read(1024 * 1024), b''):
                    checksum.update(block)
            if checksum.hexdigest() != row[field]:
                raise ValueError(f'Archive checksum mismatch for {route}/{name}')
        with np.load(directory / 'data.npz', allow_pickle=False) as archive:
            n = min(max_frames, row['n'])
            offsets = archive['slam_frame_jpeg_offsets'][:n + 1]
            packed = archive['slam_frame_jpeg_bytes'][:offsets[-1]].tobytes()
            stamps = archive['timestamps'][:n]
        with np.load(directory / 'qa.npz', allow_pickle=False) as qa:
            physics = qa['physics_state']
            stride, remainder = divmod(len(physics) - 1, row['n'])
            if remainder or stride < 1 or not np.array_equal(qa['timestamps'][:n], stamps):
                raise ValueError('Physics trace does not align with recorded frame timestamps')
            xyz = physics[:n * stride:stride, :3]
        clip = destination / route
        clip.mkdir()
        (clip / 'jpeg.bin').write_bytes(packed)
        metadata = dict(route=route, family=row['family'], scenario=row['scenario'],
                        source_frames=row['n'], camera=source['camera'],
                        mapper_config=source['mapper_config'], offsets=offsets.tolist(),
                        timestamps=stamps.tolist(), physics_xyz=xyz.tolist())
        (clip / 'clip.json').write_text(json.dumps(metadata))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path, help='Prefix directory or frozen train/validation manifest.json')
    parser.add_argument('--route', action='append', help='Route directory to replay from manifest, repeatable')
    parser.add_argument('--max-frames', type=int, default=120)
    parser.add_argument('--bridge', required=True)
    parser.add_argument('--vocabulary', required=True)
    parser.add_argument('--candidate-first', action='store_true',
                        help='Reverse the alternating order for a repeat')
    overrides = parser.add_mutually_exclusive_group()
    overrides.add_argument('--candidate-seconds', type=float, help='Initialization anchor, default 4 s')
    overrides.add_argument('--candidate-min-size', type=int,
                           help='ORB feature node size, keeps the production initialization anchor')
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    with tempfile.TemporaryDirectory() as temp:
        source = args.source
        if source.is_file():
            if not args.route:
                parser.error('Specify --route for each training route')
            extract_prefixes(source, args.route, args.max_frames, Path(temp))
            source = Path(temp)
        elif args.route:
            parser.error('--route is only supported when reading a manifest')
        run_pairs(args, sorted(source.glob('*/clip.json')))


def run_pairs(args, clips):
    rows = []
    if not clips:
        raise ValueError('No clip.json files found')
    for index, path in enumerate(clips):
        arms = [False, True]
        if bool(index % 2) != args.candidate_first:
            arms.reverse()
        for candidate in arms:
            min_size = args.candidate_min_size if candidate else None
            anchor = None
            if candidate and min_size is None:
                anchor = args.candidate_seconds if args.candidate_seconds is not None else 4.
            with feature_bridge(args.bridge, min_size) as bridge:
                row = replay(path.parent, bridge, args.vocabulary, anchor)
            row['candidate'] = candidate
            row['orb_min_size_override'] = min_size
            rows.append(row)
            print(json.dumps(row), flush=True)
    write_results(args.output, rows)


def write_results(path, rows):
    """Publish complete JSON atomically, preserving prior or concurrent runs."""
    with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent) as pending:
        json.dump(rows, pending, indent=2, allow_nan=False)
        pending.write('\n')
        pending.flush()
        os.link(pending.name, path)


if __name__ == '__main__':
    main()
