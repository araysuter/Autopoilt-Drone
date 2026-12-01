import argparse, concurrent.futures, json, sys
from hashlib import sha256
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import long_courses
from long_courses import make_course, SPLIT_SEEDS, ISLAND_SEEDS, environment_class
from route_teacher import ProgressAwareTeacher
from drone_nav.catalog_collection import smooth_route

def run(item):
 split,seed=item
 try:
  scene,route=make_course(split,seed)
  with environment_class()(slam_size=448,max_steps=5000) as env:
   env.reset_route(route); env._goal_hold_steps=0
   teacher=ProgressAwareTeacher(env,smooth_route(route,env.scene)); env._camera=lambda:None
   for i in range(env.max_steps):
    _,_,done,cut,info=env.step(teacher.action())
    if done or cut: break
   outcome=next(k for k,v in [('collision',info['collision']),('exit',info['out_of_bounds']),('hold',info['success']),('timeout',cut)] if v)
   return {'split':split,'seed':seed,'outcome':outcome,'steps':i+1,'duration_s':info['simulation_time'],'assisted_steps':teacher.assisted_steps}
 except Exception as e: return {'split':split,'seed':seed,'error':repr(e)}

if __name__=='__main__':
 parser=argparse.ArgumentParser(description='Full-launch privileged teacher simulator qualification; reserved test excluded.')
 parser.add_argument('--out',type=Path,required=True,help='New output directory')
 parser.add_argument('--family',choices=('gates','islands'),required=True)
 parser.add_argument('--workers',type=int,default=4)
 args=parser.parse_args()
 seeds=SPLIT_SEEDS if args.family=='gates' else ISLAND_SEEDS
 jobs=[(split,seed) for split in ('train','development') for seed in seeds[split]]
 out=args.out; out.mkdir(parents=True,exist_ok=False)
 (out/'config.json').write_text(json.dumps({'family':args.family,'splits':['train','development'],'reserved_flown':False,'max_steps':5000,'teacher':'ProgressAwareTeacher','long_courses_sha256':sha256(Path(long_courses.__file__).read_bytes()).hexdigest()},indent=2)+'\n')
 failures=0
 with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool, (out/'rows.jsonl').open('w') as f:
  for row in pool.map(run,jobs):
   f.write(json.dumps(row)+'\n'); f.flush(); print(json.dumps(row),flush=True)
   failures += row.get('outcome') != 'hold'
 if failures:
  raise SystemExit(f'{failures} flights failed or did not hold; see rows.jsonl')
