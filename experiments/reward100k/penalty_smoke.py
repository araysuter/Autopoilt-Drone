"""Run matched short PPO learners and deterministic boundary probes for each exit cost.

The diagnostic catalog must be physically qualified, train-only, and disjoint from
held-out development. The probe deadline measures immediate reactions at launch.
"""
import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys
from drone_nav.attitude_collection import atomic_json, file_hash

HERE = Path(__file__).resolve().parent


def execute(script, opts, log):
    with log.open('xb') as output:
        subprocess.run([sys.executable,str(HERE/script),*(str(v) for v in opts)],
                       stdout=output,stderr=subprocess.STDOUT,check=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',required=True,type=Path)
    p.add_argument('--routes',required=True,type=Path)
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--device',choices=['cuda','mps','cpu'],required=True)
    p.add_argument('--bridge',required=True,type=Path)
    p.add_argument('--vocabulary',required=True,type=Path)
    p.add_argument('--costs',nargs='+',type=int,default=[5,10,25,50,100])
    p.add_argument('--collision-cost',type=int,default=10)
    p.add_argument('--streams',type=int,default=12)
    p.add_argument('--cycles',type=int,default=3)
    p.add_argument('--rollout',type=int,default=32)
    p.add_argument('--probe-steps',type=int,default=80)
    p.add_argument('--probe-workers',type=int,default=2)
    p.add_argument('--seed',type=int,default=415)
    a=p.parse_args()
    if not a.costs or len(a.costs)!=len(set(a.costs)) or min(*a.costs,a.cycles,a.streams,a.rollout,a.probe_steps,a.probe_workers,a.collision_cost)<=0:
        p.error('Positive budgets and distinct exit costs required')
    routes=json.loads(a.routes.read_text())['routes']
    if not routes or any(r['split']!='train' or not r['trainingEligible'] or not r['scenario'].startswith('terminal-smoke') for r in routes):
        p.error('Expected a qualified training-only terminal-smoke catalog')
    a.output.mkdir(parents=True, exist_ok=False)
    inputs=['--routes',a.routes,'--bridge',a.bridge,'--vocabulary',a.vocabulary]
    atomic_json(a.output/'plan.json',dict(checkpoint_sha256=file_hash(a.checkpoint),routes_sha256=file_hash(a.routes),
        collision_cost=a.collision_cost,exit_costs=a.costs,cycles=a.cycles,rollout=a.rollout,streams=a.streams,
        seed=a.seed,probe_steps=a.probe_steps,device=a.device))

    def probe(label,path):
        dest=a.output/(label+'-probe')
        execute('evaluate_v3.py',['--checkpoint',path,'--output',dest,'--device','cpu','--launch','historical',
                '--diagnostic-routes',a.routes,'--full-limit',a.probe_steps,'--workers',a.probe_workers,
                '--bridge',a.bridge,'--vocabulary',a.vocabulary], a.output/(label+'-probe.log'))
        report=json.loads((dest/'summary.json').read_text())
        return dict(flights=len(report['flights']),outcomes=dict(Counter(f['status'] for f in report['flights'])),groups=report['groups'])

    with ThreadPoolExecutor(max_workers=1) as evaluator:
        pending={'initializer':evaluator.submit(probe,'initializer',a.checkpoint)}
        outcome={}
        for cost in a.costs:
            label=f'exit-{cost}'
            dest=a.output/label
            execute('ppo_v3.py',[*inputs,'--checkpoint',a.checkpoint,'--device',a.device,'--starts','fixed',
                    '--output',dest,'--exit-cost',cost,'--collision-cost',a.collision_cost,'--seed',a.seed,
                    '--streams',a.streams,'--rollout',a.rollout,'--cycles',a.cycles,'--passes',2], a.output/(label+'.log'))
            cycles=[json.loads(s) for s in (dest/'cycles.jsonl').read_text().splitlines()]
            counts=Counter()
            for c in cycles:counts.update(c['end_counts'])
            final=json.loads((dest/'final.json').read_text())
            if final['training_steps']!=a.streams*a.rollout*a.cycles or len(cycles)!=a.cycles:
                raise ValueError('Incomplete learner arm')
            outcome[label]=dict(cycles=len(cycles),transitions=final['training_steps'],outcomes=dict(counts),sha256=final['sha256'])
            pending[label]=evaluator.submit(probe,label,dest/'latest.pt')
            atomic_json(a.output/'training-progress.json',outcome)
        probes={k:f.result() for k,f in pending.items()}
    atomic_json(a.output/'results.json',dict(training=outcome,paired_training_probes=probes,
        probe_limit_steps=a.probe_steps,seed=a.seed))


if __name__=='__main__':main()
