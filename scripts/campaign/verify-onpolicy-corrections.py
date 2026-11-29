"""Check actual simulator kinematics, policy controls and causal inputs in a sealed corpus."""
import argparse
import json
from pathlib import Path

import numpy as np

from drone_nav.attitude_collection import atomic_json
from drone_nav.improved_correction_collect import geometry
from drone_nav.improved_correction_data import SEED_BASE, records
from drone_nav.prepare_gps_dataset import digest
from drone_nav.simulator_goal_history import ExposureHistory
from drone_nav.velocity_control import normalized_velocity_action, physical_velocity_action


def audit(config, root):
    paths = {k: Path(v) for k, v in json.loads(config.read_bytes())['inputs'].items()}
    ingredients = {k + '_sha256': digest(paths[k]) for k in ('parent', 'bridge', 'vocabulary')}
    forbidden = {r['seed'] for r in json.loads(paths['catalog'].read_bytes())['routes']}
    rows, manifest_sha = records(root, **ingredients, forbidden_seeds=forbidden)
    verified = []
    for row in rows:
        with np.load(row['path'], allow_pickle=False) as archive:
            pre, post, requested, applied, state, times, expert, mask, tracking, packed = (
                archive[k] for k in ('pre_xyz', 'post_xyz', 'policy_actions', 'applied_actions', 'state',
                                     'timestamps', 'expert_actions', 'expert_mask', 'tracking', 'packed_maps'))
        n = row['n']
        route, _ = geometry(row['seed'] - SEED_BASE)
        goal = np.r_[route['goal'], 1.]
        launch = np.r_[route['start'], 1.]
        expected = np.stack([normalized_velocity_action(physical_velocity_action(a)) for a in requested])
        history = ExposureHistory()
        rates = np.stack([history.update(t, s[[0, 1, 2, 8, 12]]) for t, s in zip(times, state, strict=True)])
        if (pre.shape != (n, 3) or post.shape != (n, 3) or not np.isfinite([pre,post]).all()
                or not np.array_equal(pre[1:], post[:-1]) or not np.allclose(pre[0], launch, rtol=0, atol=1e-7)
                or not np.array_equal(expected, applied) or not np.array_equal(state[:,15:], rates)
                or not np.allclose(state[:,12], np.linalg.norm(goal-pre, axis=1), rtol=0, atol=2e-6)
                or not np.array_equal(mask, np.arange(n)>=row['takeover_step'])
                or not np.isfinite(expert).all() or np.max(abs(expert))>1.000001
                or np.any(packed[tracking!='tracked'])):
            raise ValueError(f'Actual physics, action, mapping or exposure history mismatch: {row["route_id"]}')
        loss = (tracking=='lost') & np.maximum.accumulate(tracking=='tracked')
        if row['supervised_post_acquisition_loss_frames'] != int((mask & loss).sum()):
            raise ValueError('Post-acquisition tracking loss differs from receipt')
        verified.append(dict(route_id=row['route_id'], controls=n, supervised=int(mask.sum()),
                             observed_policy_expert_disagreement_controls=int((np.max(abs(requested-expert),axis=1)>.22).sum()),
                             supervised_loss_frames=int((mask & loss).sum())))
    return dict(status='verified', manifest_sha256=manifest_sha, routes=verified,
                controls=sum(r['controls'] for r in verified), supervised=sum(r['supervised'] for r in verified))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('config','root','output'):
        parser.add_argument(key,type=Path)
    args=parser.parse_args()
    atomic_json(args.output,audit(args.config,args.root))
