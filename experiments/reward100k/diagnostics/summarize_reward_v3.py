"""Summarize the branch smoke test into a human-readable simulation report."""
import argparse
import json
from pathlib import Path


def score(rows, gamma, cost, key='matched_cost_return'):
    return next(r[key] for r in rows if r['gamma']==gamma and r['cost']==cost)


def report(data, historical):
    training={}
    for row in data['training']:
        training.setdefault(row['family'],{})[row['mode']]=row
    assert len(training)==4
    expected={'teacher':'success','exit':'exit','aim_at_obstacle':'collision','hover':'timeout'}
    for flights in training.values():
        assert {k:v['outcome'] for k,v in flights.items()}==expected
    branches=[r for r in data['development'] if r.get('outcome')=='success']
    unavailable=[r for r in data['development'] if 'unavailable' in r]
    assert len(branches)+len(unavailable)==len(data['development'])
    text=['# Reward sweep on matched simulator flights','',
          f"Reward contract `{data['contract']}` (SHA-256 `{data['reward_sha256']}`).",'',
          'The four training starts each used four controllers from the identical saved launch. A geometric teacher followed the approved route, a second controller flew to the rear boundary, a third steered toward the nearest obstacle, and a fourth held zero horizontal velocity for the 180-second cutoff. We checked that hover had reached steady state, then included its discounted continuation value.',
          '', 'The development comparison used the eight recorded cycle-538 exits. Four and eight seconds before each exit, a geometry-aware recovery teacher took over at the exact replayed state. These comparisons use held-out layouts with known failures. They measure how candidate rewards rank the same physical decisions. They do not measure the performance of a retrained policy.',
          '', '## Training controls at the proposed discount','',
          '| Training layout | Teacher hold | Obstacle impact | Boundary exit | Hover cutoff | Teacher return | Impact return | Exit return | Hover return |',
          '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    modes=('teacher','aim_at_obstacle','exit','hover')
    for family, flights in sorted(training.items()):
        times=' | '.join(f"{flights[m]['steps']/20:.1f} s" for m in modes)
        returns=' | '.join(f"{score(flights[m]['scores'],.9995,10.):+.2f}" for m in modes)
        text.append(f"| {family.replace('_',' ').title()} | {times} | {returns} |")
    text+=['','All returns above include the initial state’s potential offset. Within each row, a higher return is better. The default simulator discount is 0.9995 per 0.05-second decision and the default collision and exit costs are both 10.',
           '','## Terminal cost sweep','',
           '| Discount | Exit cost | Teacher preferred to all three training alternatives | Recovery preferred to continuing the same exit | Smallest recovery advantage | Worst exit vs. collision difference¹ |',
           '|---:|---:|---:|---:|---:|---:|']
    for gamma in (.997,.9995):
        for cost in (5.,10.,20.,50.,100.):
            winner=sum(score(f['teacher']['scores'],gamma,cost)>max(score(f[m]['scores'],gamma,cost) for m in modes[1:]) for f in training.values())
            margins=[score(r['expert'],gamma,cost)-score(r['exit'],gamma,cost) for r in branches]
            relative=min(score(f['exit']['scores'],gamma,cost,'fixed_crash_return')-score(f['aim_at_obstacle']['scores'],gamma,cost,'fixed_crash_return') for f in training.values())
            text.append(f'| {gamma} | −{cost:g} | {winner} / {len(training)} | {sum(m>0 for m in margins)} / {len(margins)} | {min(margins):+.2f} | {relative:+.2f} |')
    text+=['','¹ The last column holds the collision cost at −10 and varies only the exit cost. Each value is the smallest exit return minus collision return among the four training launches. A negative value means an impact beat an exit on at least one launch. The other columns vary the two failure costs together. Episode duration can distinguish two failures with the same terminal cost.',
           '', '## Matched development decisions four seconds before the boundary','',
           '| Layout | Original −5 exit | Original hold | Revised −10 exit | Revised hold |',
           '|---|---:|---:|---:|---:|']
    for row in sorted(data['development'],key=lambda r:r['family']):
        if row['lead_s']!=4.:continue
        old=json.loads((historical/(row['family']+'-4.0.json')).read_text())
        if row.get('outcome')!='success':
            text.append(f"| {row['family'].replace('_',' ').title()} | — | Teacher unavailable | — | Teacher unavailable |")
        else:
            text.append(f"| {row['family'].replace('_',' ').title()} | {old['recorded_exit']:+.2f} | {old['recovery']:+.2f} | {score(row['exit'],.9995,10.):+.2f} | {score(row['expert'],.9995,10.):+.2f} |")
    text+=['','The original columns use the overnight reward and discount of 0.997. The sweep above separates the discount and terminal-cost changes under the revised shaping. Our criterion is to favor goal holds over exits, impacts and hovering, and keep equivalent terminal failure costs. An exit cost of −10 matches the existing collision cost. Larger costs increased the recovery margin in this fixed set. Fresh policy flights measure whether a trained model responds to these differences.',
           '', '## Scoring details', '',
           'State potential combines ordered route progress (up to 5), re-entry to the 1.5 m path corridor (up to 1.5), obstacle clearance up to 25 cm (up to 0.5), and horizontal room-edge clearance up to 50 cm (up to 0.5). A route-segment switch can otherwise assign metres of apparent progress for centimetres of movement. The internal route coordinate can change in either direction by at most 1.25 times actual horizontal travel per step. Cross-track offset can change by at most actual travel. A stationary drone cannot catch up to a distant projected point. The step reward adds the discounted next potential minus the current potential. Real terminal states have zero potential. Moving out and back cancels in a discounted completed trajectory, so there is no accumulating off-path fee. The safety cost is at most 0.05 per second and the time cost is 0.02 per second. Terminal holds earn +10. An artificial time limit uses the value of continuing from the final observation.',
           '', 'Policy-invariant potential shaping follows [Ng, Harada and Russell](https://ai.stanford.edu/~ang/papers/shaping-icml99.pdf). Time-limit treatment follows [Pardo et al.](https://proceedings.mlr.press/v80/pardo18a.html).']
    return '\n'.join(text)+'\n'


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('evidence',type=Path)
    parser.add_argument('historical_forks',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    args.output.write_text(report(json.loads(args.evidence.read_text()),args.historical_forks))
