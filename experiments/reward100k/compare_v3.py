"""Compare completed v3 simulator evaluations with identical physical starts.

Run with two summary.json files emitted by evaluate_v3.py. Historical indices
remain available in the original evaluator. This comparison awards a point
only for a completed physical goal hold.
"""
import argparse
from collections import Counter
import json
from math import dist, isfinite
from pathlib import Path
from statistics import median


OUTCOMES = ('success', 'collision', 'exit', 'timeout')
GROUP_WEIGHTS = {'baseline': .70, 'cross-track-late-correction': .15, 'near-goal-overshoot': .15}
RECEIPT_FIELDS = ('split', 'catalog_sha256', 'launch', 'device', 'full_limit', 'recovery_limit',
                  'bridge_sha256', 'vocabulary_sha256', 'evaluation_sha256')


def rows_by_id(summary):
    rows = {row['episode_id']: row for row in summary['flights']}
    planned = summary['plan']
    if (not rows or len(planned) != len(set(planned)) or len(rows) != len(summary['flights'])
            or set(planned) != set(rows)):
        raise ValueError("Evaluation needs one completed flight per planned episode")
    for row in rows.values():
        if row['status'] not in OUTCOMES or not isfinite(row['before_contact_or_end_goal_closure_m']):
            raise ValueError("Unknown outcome or invalid goal-closure measurement")
        for key in ('start','goal'):
            if len(row[key]) != 3 or not all(isfinite(x) for x in row[key]):
                raise ValueError("Invalid evaluation geometry")
    return rows


def compare(before, after):
    for key in ('bridge_runtime_image', 'bridge_client_sha256', 'host_id'):
        if before.get(key) != after.get(key):
            raise ValueError(f"Evaluation receipts differ in {key}")
    for key in RECEIPT_FIELDS:
        if before[key] != after[key]:
            raise ValueError(f"Evaluation receipts differ in {key}")
    initial, final = rows_by_id(before), rows_by_id(after)
    if set(initial) != set(final):
        raise ValueError("Evaluation case sets differ")
    groups = {}
    for key, old in initial.items():
        new = final[key]
        if any(old[k] != new[k] for k in ('family', 'seed', 'scenario')):
            raise ValueError(f"Case identity changed for {key}")
        if dist(old['start'],new['start'])>1e-6 or dist(old['goal'],new['goal'])>1e-6:
            raise ValueError(f"Physical start or goal changed for {key}")
        groups.setdefault(old['scenario'], []).append((old,new))

    score = {}
    for group, pairs in groups.items():
        table=Counter((old['status'],new['status']) for old,new in pairs)
        result={'flights':len(pairs),'transitions':{f'{a}_to_{b}':n for (a,b),n in sorted(table.items())}}
        for name, rows in zip(('before','after'),zip(*pairs)):
            counts=Counter(r['status'] for r in rows)
            result[name]=dict(outcomes={k:counts[k] for k in OUTCOMES},success_rate=counts['success']/len(rows),
                              median_goal_closure_m=median(r['before_contact_or_end_goal_closure_m'] for r in rows))
        score[group]=result
    combined=None
    if set(GROUP_WEIGHTS)==set(groups):
        combined={when:100*sum(w*score[g][when]['success_rate'] for g,w in GROUP_WEIGHTS.items())
                  for when in ('before','after')}
    full_delta=None
    if 'baseline' in score:
        b=score['baseline']
        full_delta=b['after']['outcomes']['success']-b['before']['outcomes']['success']
    return dict(contract='matched-physical-success-v3', split=before['split'], launch=before['launch'],
                initial_sha256=before['checkpoint_sha256'],final_sha256=after['checkpoint_sha256'],
                groups=score,full_finish_delta=full_delta,success_only_index_percent=combined)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('initial', type=Path)
    p.add_argument('final', type=Path)
    args=p.parse_args()
    print(json.dumps(compare(json.loads(args.initial.read_text()),json.loads(args.final.read_text())),indent=2))
