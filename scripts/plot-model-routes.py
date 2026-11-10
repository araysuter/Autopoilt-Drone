#!/usr/bin/env python3
"""Plot all 20 development baseline learned routes against matching expert traces."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--evaluation', required=True, type=Path)
    p.add_argument('--summary', required=True, type=Path)
    p.add_argument('--teacher', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    args = p.parse_args()
    raw, summary, teacher = [json.loads(x.read_text()) for x in
                            [args.evaluation, args.summary, args.teacher]]
    require(raw['complete'] and summary['complete'] and summary['valid'] and teacher['complete'],
            'Evaluation or teacher reference incomplete')
    require(raw['epoch'] == summary['epoch'], 'Evaluation epoch mismatch')
    require(raw['checkpoint_sha256'] == summary['checkpoint_sha256'], 'Checkpoint mismatch')
    require(teacher['teacher_used'] is True and teacher['student_autonomous'] is False,
            'Reference must be a privileged teacher, not autonomous policy')
    require(teacher['source_hashes']['recovery96_evaluation.py'] == raw['evaluation_source_sha256'],
            'Evaluation source mismatch')
    for name, fingerprint in teacher['source_hashes'].items():
        if name == 'recovery96_evaluation.py':
            continue
        require(raw['source_hashes'][name] == fingerprint, f'Source differs: {name}')
    learned = [r for r in raw['flights'] if r['scenario'] == 'baseline']
    refs = teacher['flights']
    require(len(learned) == len(refs) == 20
            and len({r['episode_id'] for r in learned}) == 20, 'Expected 20 distinct baseline scenes')
    require(args.teacher.resolve().parent == args.output.resolve().parent,
            'Teacher JSON must be alongside output/manifest')
    keys = ['episode_id', 'seed', 'family', 'layout_id', 'scenario']
    for row, ref in zip(learned, refs):
        require(all(row[k] == ref[k] for k in keys), 'Teacher case identity mismatch')
        require(ref['teacher_used'] is True and ref['student_autonomous'] is False,
                'Teacher flight label mismatch')
        require(row['trace'] and ref['trace'] and ref['geometry'], 'Missing trace or geometry')
        require(ref['status'] in ('success', 'collision', 'exit', 'timeout'), 'Teacher flight incomplete')
        for trace in [row['trace'], ref['trace']]:
            require(trace[0]['timestamp'] == 0, 'Trace does not start at zero')
            for entry in trace:
                actual = entry['post_action_privileged_diagnostic']
                require(len(actual['actual_goal']) == len(ref['geometry']['goal']) == 3
                        and all(abs(a-b) < 1e-9 for a, b in zip(actual['actual_goal'], ref['geometry']['goal'])),
                        'Teacher/evaluation goal mismatch')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Rectangle
    import numpy as np
    plt.rcParams.update({'font.size': 9, 'axes.spines.top': False,
                         'axes.spines.right': False, 'figure.facecolor': 'white'})
    fig, axes = plt.subplots(5, 4, figsize=(17, 18))
    fig.subplots_adjust(left=.04, right=.99, top=.93, bottom=.11, hspace=.34, wspace=.2)
    colors = {'success': '#198574', 'collision': '#d64a45', 'timeout': '#d59c24',
              'exit': '#9e5db2', 'invalid': '#555555', 'wall-budget': '#555555'}
    short = {'success': 'S', 'collision': 'C', 'timeout': 'T', 'exit': 'E',
             'invalid': 'I', 'wall-budget': 'W'}
    coverage = []
    for ax, row, ref in zip(axes.flat, learned, refs):
        geo = ref['geometry']
        for obstacle in geo['obstacles']:
            ax.add_patch(Rectangle((obstacle['x']-obstacle['half_x'], obstacle['y']-obstacle['half_y']),
                2*obstacle['half_x'], 2*obstacle['half_y'], facecolor='#e2e5e9',
                edgecolor='#bcc3ca', linewidth=.5))
        for flight, color, style, alpha, zorder in [
                (ref, '#526a90', '--', .52, 2),
                (row, colors[row['status']], '-', 1., 3)]:
            xy = np.array([geo['start'][:2]] + [
                t['post_action_privileged_diagnostic']['world_position'][:2] for t in flight['trace']])
            ax.plot(xy[:, 0], xy[:, 1], color=color, linestyle=style,
                    linewidth=1.8, alpha=alpha, zorder=zorder)
            if flight is row:
                marker = 'x' if row['status'] == 'collision' else 's' if row['status'] == 'timeout' else 'o'
                ax.scatter(*xy[-1], color=color, marker=marker, s=28, zorder=5)
        ax.scatter(*geo['goal'][:2], marker='*', s=65, color='#198574', zorder=6)
        ax.scatter(*geo['start'][:2], s=18, color='#384656', zorder=6)
        xmin, xmax, ymin, ymax = geo['bounds']
        ax.set(xlim=(xmin, xmax), ylim=(ymin, ymax), aspect='equal',
               title=row['family'].replace('_', ' ').title() +
                     f"\nLearned {short[row['status']]} · Teacher {short[ref['status']]}")
        ax.grid(alpha=.12)
        coverage.append({**{k: row[k] for k in keys}, 'learned_status': row['status'],
                         'teacher_status': ref['status']})
    def counts(rows):
        c = Counter(r['status'] for r in rows)
        return ' / '.join(f"{label} {c.get(status, 0)}" for status, label in
                          [('success', 'S'), ('collision', 'C'), ('timeout', 'T'), ('exit', 'E')])
    fig.suptitle(f"Epoch {raw['epoch']}: learned routes and privileged teacher references\n"
                 f"Learned: {counts(learned)}    |    Teacher: {counts(refs)}",
                 fontsize=18, fontweight='bold')
    handles = [Line2D([0], [0], color='#198574', lw=2, label='Learned success (solid)'),
               Line2D([0], [0], color='#d64a45', lw=2, label='Learned collision (solid)'),
               Line2D([0], [0], color='#d59c24', lw=2, label='Learned timeout (solid)'),
               Line2D([0], [0], color='#526a90', lw=2, ls='--', alpha=.52,
                      label='Privileged teacher (dashed/faded)'),
               Line2D([0], [0], color='#198574', marker='*', ls='', label='Goal')]
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(.5, .004), ncol=3, frameon=False)
    fig.supxlabel('Position in metres · same 20 consumed DEVELOPMENT baseline scenes · simulator only\n'
                  'Grey = obstacle footprint. Teacher uses privileged geometry; learned policy receives no teacher route.\n'
                  'S = success; C = collision; T = timeout; E = exit. This plate is not an untouched generalization test.', fontsize=10, y=.045)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=170, bbox_inches='tight')
    plt.close(fig)
    manifest = dict(schema='private-model-route-plate-v1', checkpoint_sha256=raw['checkpoint_sha256'],
        epoch=raw['epoch'], source_commit=teacher['source_commit'],
        evaluation_sha256=digest(args.evaluation), evaluation_summary_sha256=digest(args.summary),
        plot_file=args.output.name, plot_sha256=digest(args.output),
        baseline_episode_ids=[r['episode_id'] for r in learned], learned_style='solid',
        teacher_reference=dict(kind='privileged-expert-development-reference', same_scenes=True,
            style='dashed-faded', file=args.teacher.name, sha256=digest(args.teacher)),
        coverage=coverage, learned_status_counts=dict(Counter(r['status'] for r in learned)),
        teacher_status_counts=dict(Counter(r['status'] for r in refs)),
        scoring_label='60-case weighted composite; baseline plate shows 20 cases only',
        purpose='consumed-development-plot-reference-only-never-training', simulator_only=True)
    args.output.with_suffix('.manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    print(args.output)


if __name__ == '__main__':
    main()
