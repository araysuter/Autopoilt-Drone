#!/usr/bin/env python3
"""Validate and opt in to archiving the goal-hold v2 simulator dataset."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import sys

spec = importlib.util.spec_from_file_location('approved_slam_archive', Path(__file__).with_name('archive-approved-slam.py'))
shared = importlib.util.module_from_spec(spec)
spec.loader.exec_module(shared)
base = shared.base
SUITE = 'approved363-visualslam-v2'
COUNTS = shared.COUNTS
SOURCE_ROOT = Path(__file__).resolve().parents[1]


def validate(catalog, roots, native_runtime=None):
    return shared.validate(catalog, roots, native_runtime, profile='v2', source_root=SOURCE_ROOT)


def prepare(splits, catalog, catalog_hash, staging, native_runtime=None):
    return shared.prepare(splits, catalog, catalog_hash, staging, native_runtime, profile='v2', source_root=SOURCE_ROOT)


def upload(staging, prefix, manifest):
    return shared.upload(staging, prefix, manifest, profile='v2')


def main():
    global SOURCE_ROOT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-root', type=Path, required=True)
    parser.add_argument('--catalog', type=Path, required=True)
    for split in COUNTS:
        parser.add_argument('--'+split, type=Path, required=True)
    parser.add_argument('--staging', type=Path)
    parser.add_argument('--native-runtime', type=Path, required=True)
    parser.add_argument('--hf-site-packages', type=Path)
    parser.add_argument('--prepare', action='store_true')
    parser.add_argument('--publish-nas', action='store_true')
    parser.add_argument('--upload', action='store_true')
    args = parser.parse_args()
    if (args.prepare or args.publish_nas or args.upload) and not args.staging:
        parser.error('Publication requires --staging')
    try:
        SOURCE_ROOT = args.source_root.resolve(strict=True)
        splits, catalog_hash = validate(args.catalog, {k:getattr(args,k) for k in COUNTS}, args.native_runtime)
        result = {'action':'validated', 'episodes':COUNTS, 'coverage':{k:v['coverage'] for k,v in splits.items()}, 'catalog_sha256':catalog_hash}
        if args.prepare or args.publish_nas or args.upload:
            prefix, manifest = prepare(splits, args.catalog, catalog_hash, args.staging, args.native_runtime)
            result.update(action='prepared', prefix=prefix, bytes=manifest['upload_bytes'])
            if args.publish_nas:
                shared.require(os.path.ismount('/Volumes/ML_Checkpoints'), 'Expected NAS volume is not mounted')
                result['nas'] = base.publish_nas(args.staging, Path('/Volumes/ML_Checkpoints/drone-model'), prefix, manifest)
            if args.upload:
                if args.hf_site_packages:
                    sys.path.append(str(args.hf_site_packages.resolve(strict=True)))
                result['hf'] = upload(args.staging, prefix, manifest)
        print(json.dumps(result, sort_keys=True))
    except ValueError as exc:
        print('Validation failed: '+str(exc), file=sys.stderr)
        return 1
    except Exception:
        print('Validation or publication failed; check source, mount and authentication. Credentials withheld.', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
