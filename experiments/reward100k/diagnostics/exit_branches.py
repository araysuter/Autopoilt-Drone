"""Compare continuing a recorded exit and a privileged recovery from the very same state."""
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from drone_nav.real_slam_evaluation import Full60Env
from drone_nav.recovery96_env import RecoveryExpert
from replay_reward import OrderedRoute, GAMMA


def components(scored, outcome):
    """Break down exactly the scalar received by PPO, including terminal timing."""
    reward, _, error, clearance, aligned = np.asarray(scored, dtype=float).T
    n = len(reward)
    discount = GAMMA ** np.arange(n)
    terminal = np.zeros(n)
    terminal[-1] = {'exit': -5., 'success': 10., 'collision': -10., 'timeout': 0.}[outcome]
    wall = -.05 * np.clip(1. - clearance / .25, 0., 1.)
    path = -.05 * np.clip((error - 1.5) / 1.5, 0., 1.)
    direction = -.015 * np.clip(-aligned, 0., 1.)
    progress = reward - (wall + path + direction + terminal)
    assert progress.min() > -1e-9 and progress.max() <= .05 + 1e-9
    terms = {key: float(discount @ value) for key, value in
             [('progress', progress), ('wall', wall), ('path', path), ('wrong_way', direction), ('terminal', terminal)]}
    assert abs(sum(terms.values()) - discount @ reward) < 1e-8
    return terms


def run(job):
    ref,early,out=job
    root=Path('ppo-class-evaluation-1100/development/final')
    flight=json.loads((root/(ref['episode_id']+'.json')).read_text())
    cut=len(flight['trace'])-early
    assert cut>0 and flight['status']=='exit'
    exact=np.load(out.parent/'rewards'/f'final-{ref["family"]}.npz')['data']
    with Full60Env(slam_size=448,max_steps=3600) as env:
        env.reset_case(flight)
        env._camera=lambda:None
        reward=OrderedRoute(ref['teacher'],env.raw[:2])
        expert=RecoveryExpert(env)
        branch=[]
        for i in range(env.max_steps):
            if i==cut:
                assert np.linalg.norm(env.raw[:3]-exact[i-1,5:8])<1e-6
                fork_pos=env.raw[:3].tolist()
            try:
                action=flight['trace'][i]['action'] if i<cut else expert.action()[0]
            except ValueError as e:
                return dict(family=ref['family'],lead_s=early/20,outcome='teacher unavailable',error=str(e))
            _,_,done,trunc,info=env.step(action)
            reason=next((k for k,v in [('collision',info['collision']),('exit',info['out_of_bounds']),
                                        ('success',info['success']),('timeout',trunc)] if v),None)
            scored=reward.score(env,reason)
            if i<cut: assert abs(scored[0]-exact[i,0])<1e-9
            else: branch.append(scored)
            if done or trunc:break
        actual=exact[cut:,0]
        recorded_terms=components(exact[cut:,:5], 'exit')
        recovery_terms=components(branch, reason)
        branch=np.asarray(branch)[:,0]
        def ret(x,g):return float((g**np.arange(len(x)))@x)
        return dict(family=ref['family'],lead_s=early/20,fork_pos=fork_pos,outcome=reason,took_s=len(branch)/20,
                    recorded_exit=ret(actual,GAMMA),recovery=ret(branch,GAMMA),
                    exit_undiscounted=ret(actual,1.),recovery_undiscounted=ret(branch,1.),
                    exit_long_discount=ret(actual,.9995),recovery_long_discount=ret(branch,.9995),
                    equal_terminal_exit=ret(actual,GAMMA)-5*GAMMA**(len(actual)-1),
                    recorded_terms=recorded_terms,recovery_terms=recovery_terms)


if __name__=='__main__':
    out=Path('ppo-audit-dec1/forks')
    out.mkdir(exist_ok=True)
    refs=[r for r in json.load(open('heatmap-report/data.json'))['cycle50']
          if r['scenario']=='baseline' and json.load(open(out.parent/'rewards'/f'final-{r["family"]}.json'))['outcome']=='exit']
    with ProcessPoolExecutor(max_workers=3) as pool:
        for result in pool.map(run,[(r,early,out) for early in (80,160) for r in refs]):
            (out/f"{result['family']}-{result['lead_s']}.json").write_text(json.dumps(result))
            print(json.dumps(result),flush=True)
