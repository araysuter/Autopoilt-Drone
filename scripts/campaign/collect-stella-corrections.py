"""Collect a signed-bearing set of matched train routes in isolated simulator workers."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from drone_nav.attitude_collection import atomic_json, file_hash
from drone_nav.catalog_collection import load_catalog
from drone_nav.real_slam_corrections import verify_correction_evidence

# Eight distinct registered training layout families; four from either side
# of the training launch-frame mission-bearing distribution.
CASES = (0, 11, 39, 13, 37, 5, 28, 16)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('output','catalog','checkpoint','bridge','vocabulary'):
        parser.add_argument('--'+key,required=True,type=Path)
    parser.add_argument('--checkpoint-sha256',required=True)
    parser.add_argument('--kind',choices=('jitter','recovery'),required=True)
    parser.add_argument('--workers',type=int,choices=(1,2,3,4),default=2)
    parser.add_argument('--cases',nargs='+',type=int,default=CASES)
    args=parser.parse_args()
    if len(set(args.cases)) != len(args.cases) or any(i not in range(40) for i in args.cases):
        raise ValueError('Expected unique registered training baseline indices')
    if args.output.exists():
        raise ValueError('Canonical corpus already published')
    shard_root=args.output.with_name(args.output.name+'-shards')
    shard_root.mkdir(exist_ok=True)
    _,routes=load_catalog(args.catalog)
    by_id={r['id']:r for r in routes if r['split']=='train'}
    ids=[f'base_train-{1840000+i}-train-{i:02d}-baseline' for i in args.cases]

    def collect_one(route_id):
        root=shard_root/route_id
        manifest=root/'manifest.json'
        if not manifest.exists() or json.loads(manifest.read_text())['status'] != 'complete':
            argv=[sys.executable,'-u','-m','drone_nav.real_slam_corrections',
                  '--kind',args.kind,'--catalog',args.catalog,'--checkpoint',args.checkpoint,
                  '--checkpoint-sha256',args.checkpoint_sha256,'--bridge',args.bridge,
                  '--vocabulary',args.vocabulary,'--output',root,'--route-id',route_id,
                  '--max-routes','1','--max-wall-seconds','1800']
            if manifest.exists():
                argv.append('--resume')
            with (shard_root/(route_id+'.log')).open('a') as log:
                subprocess.run(argv,stdout=log,stderr=subprocess.STDOUT,check=True)
        record=json.loads(manifest.read_text())
        if record['status'] != 'complete' or len(record['plan']) != 1 or record['plan'][0]['route_id'] != route_id:
            raise ValueError('Shard did not finish its registered flight')
        for row in record['episodes']:
            directory=root/row['directory']
            for name,key in [('data.npz','sha256'),('qa.npz','qa_sha256')]:
                if file_hash(directory/name) != row[key]:
                    raise ValueError('Flight checksum differs from shard receipt')
            verify_correction_evidence({**row,'path':directory/'data.npz','qa_path':directory/'qa.npz'},by_id[route_id])
        print(route_id, {k:len(record[k]) for k in ('episodes','skipped','failures')},flush=True)
        return record

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        records=list(pool.map(collect_one,ids))
    mutable=('plan','episodes','skipped','failures')
    config={k:v for k,v in records[0].items() if k not in mutable}
    merged={**config,**{k:[] for k in mutable},'assembly_shards':[]}
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        stage=Path(tmp)/'corpus'
        stage.mkdir()
        for rid,record in zip(ids,records):
            if {k:v for k,v in record.items() if k not in mutable} != config:
                raise ValueError('Shard identities differ')
            shard=shard_root/rid
            merged['assembly_shards'].append(dict(route_id=rid,sha256=file_hash(shard/'manifest.json')))
            for field in mutable:
                merged[field].extend(record[field])
            directory=stage/rid
            directory.mkdir()
            for source in (shard/rid).iterdir():
                if not source.is_file() or source.is_symlink():
                    raise ValueError('Unexpected flight payload')
                os.link(source,directory/source.name)
        atomic_json(stage/'manifest.json',merged)
        stage.rename(args.output)
    print('canonical manifest',args.output/'manifest.json',flush=True)


if __name__=='__main__':
    main()
