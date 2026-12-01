"""Track full-course outcomes across training on four fixed development layouts."""
import json
import time
from pathlib import Path

from overnight_evaluation import RUN, evaluate, evaluation_plan, initialize


def main():
    cases = [c for c in evaluation_plan('full') if c['scenario'] == 'baseline'][:4]
    initialize()
    snapshots = [('probe-initial', Path('studio-improved150/epoch-020.pt'))]
    snapshots.extend((f'probe-{i:03}', RUN/f'cycle-{i:03}.pt') for i in (75, 150, 225, 300, 375, 450))
    for label, path in snapshots:
        while not path.exists():
            if (RUN/'final.json').exists():
                return
            time.sleep(30)
        for case in cases:
            if (RUN/'final.json').exists():
                return
            _, _, historical, extended = evaluate((label, str(path), case))
            with (RUN/'full-course-probes.jsonl').open('a') as f:
                print(json.dumps(dict(snapshot=label, episode=case['episode_id'],
                                      historical=historical, extended=extended)), file=f)


if __name__ == '__main__':
    main()
