"""Read-only run dashboard. Serve on loopback or an explicit Tailscale address."""
from __future__ import annotations

import argparse
import ipaddress
import json
import math
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

MAX_BYTES = 2_000_000
METRIC_KEYS = ('epoch', 'train_mse', 'eval_mse', 'best_eval_mse', 'epoch_seconds',
               'samples_per_second', 'cumulative_wall_seconds')
TERMINAL = {'complete', 'failed', 'interrupted', 'timed_out', 'time_budget', 'memory_guard', 'epoch_budget', 'update_budget'}
PLANNER_CONTRACT = 'mobilenetv3large224-state13-world-waypoints3-v1'
TEMPORAL_CONTRACT = 'mobilenetv3large224-state13-context16-gru256-waypoints3-v1'
ACTION_TEMPORAL_CONTRACTS = {f'mobilenetv3large224-state13-action9-context{length}-gru256-waypoints3-v1'
                             for length in (64, 128)}
PLANNER_CONTRACTS = {PLANNER_CONTRACT, TEMPORAL_CONTRACT} | ACTION_TEMPORAL_CONTRACTS
RECOVERY_EVALUATION_KIND = 'simulator_learned_action_temporal_policy_replay'
CANDIDATE_NAMES = ('parent', 'memory', 'edited', 'followon', 'memory_reset')
EVALUATION_ROLES = ('development', 'held_out')
NOVEL_SUITE = 'novel48-layout-color-v1'
NOVEL_FAMILIES = ('orchard_rows', 'staggered_poles', 'crate_yard', 'alternating_gates',
                  'wide_slalom', 'offset_corridor', 'central_islands', 'paired_boulders',
                  'cross_streets', 'warehouse_aisles', 'sparse_forest', 'dense_forest',
                  'diagonal_posts', 'double_chicane', 'mixed_columns', 'crate_maze',
                  'funnel_gates', 'side_switch', 'stepped_walls', 'mixed_orchard')
NOVEL_PALETTES = ('cool_bright', 'warm_bright', 'light_ground_dark_obstacles')


def novel_development(report):
    """Small, explicitly named development result; never replace legacy scores."""
    if (report.get('schema') != 'novel48-development-comparison-v1'
            or report.get('scene_suite') != NOVEL_SUITE
            or report.get('evaluation_role') != 'development'
            or report.get('status') not in ('complete', 'partial')
            or report.get('verification_status') != 'verified'
            or type(report.get('requested_episodes')) is not int or report['requested_episodes'] != 48
            or any(report.get(key) is not True for key in
                   ('checkpoint_unchanged', 'source_unchanged', 'frozen_parent_unchanged'))):
        return None

    def scores(value):
        if not isinstance(value, dict):
            return None
        keys = ('completed_episodes', 'success', 'collision', 'out_of_bounds', 'timeout')
        result = numbers(value, keys)
        count = result.get('completed_episodes', 0)
        if (set(result) != set(keys) or not 1 <= count <= 48 or int(count) != count
                or any(not 0 <= result[key] <= 1 for key in keys[1:])):
            return None
        return result

    def policy_identity(value):
        epoch, checkpoint = value.get('epoch'), value.get('checkpoint_sha256')
        if (type(epoch) is not int or not 1 <= epoch <= 10000
                or not isinstance(checkpoint, str) or len(checkpoint) != 64
                or any(char not in '0123456789abcdef' for char in checkpoint)):
            return None
        return {'epoch': epoch, 'sha256_short': checkpoint[:12]}

    candidate, parent = scores(report.get('candidate')), scores(report.get('parent'))
    if candidate is None or parent is None:
        return None
    raw = report['candidate']
    identity = policy_identity(raw)
    if identity is None:
        return None
    if report['status'] == 'complete' and any(row['completed_episodes'] != 48 for row in (candidate, parent)):
        return None
    result = {'scene_suite': NOVEL_SUITE, 'evaluation_role': 'development', 'status': report['status'],
              'requested_episodes': 48, 'candidate_epoch': identity['epoch'], 'candidate_sha256_short': identity['sha256_short'],
              'candidate': candidate, 'parent': parent}
    if 'validation_best' in report:
        best = scores(report['validation_best'])
        best_identity = policy_identity(report['validation_best']) if best is not None else None
        if (best_identity is None or (report['status'] == 'complete' and best['completed_episodes'] != 48)):
            return None
        result['validation_best'] = {**best_identity, **best}
    for field, allowed in (('by_family', NOVEL_FAMILIES), ('by_palette', NOVEL_PALETTES)):
        groups = report.get(field)
        if not isinstance(groups, dict):
            continue
        rows = []
        for name in allowed:
            group = groups.get(name)
            if not isinstance(group, dict):
                continue
            child, control = scores(group.get('candidate')), scores(group.get('parent'))
            if (child is not None and control is not None
                    and child['completed_episodes'] <= candidate['completed_episodes']
                    and control['completed_episodes'] <= parent['completed_episodes']):
                rows.append({'name': name, 'candidate': child, 'parent': control})
        if rows:
            result[field] = rows
    return result


def recovery_metrics(record):
    """Keep teacher agreement, parent retention, and the mixed objective distinct."""
    result = numbers(record, ('epoch', 'epoch_seconds', 'samples_per_second', 'cumulative_wall_seconds'))
    sources = {}
    for prefix, field in (('train', 'training_sources'), ('eval', 'validation_sources')):
        container = record.get(field)
        if not isinstance(container, dict):
            continue
        sources[prefix] = {name: numbers(values, ('samples', 'objective', 'supervision_mse', 'parent_deviation_mse'))
                           for name, values in container.items() if name in ('anchor', 'retention', 'dagger') and isinstance(values, dict)}
        for name, source_field, output_field in (
                ('dagger', 'supervision_mse', 'dagger_waypoint_rmse_cm'),
                ('anchor', 'parent_deviation_mse', 'anchor_drift_cm'),
                ('dagger', 'parent_deviation_mse', 'dagger_parent_drift_cm'),
                ('retention', 'parent_deviation_mse', 'retention_drift_cm')):
            if name == 'retention' and prefix != 'train':
                continue  # Retention is a training objective, not a validation split.
            mse = sources[prefix].get(name, {}).get(source_field)
            if mse is not None and 0 <= mse <= 1e300:
                result[prefix + '_' + output_field] = 100 * math.sqrt(3 * mse)
    for prefix, field in (('train', 'training_objective'), ('eval', 'validation_objective')):
        objective = numbers(record, (field,)).get(field)
        if objective is not None and 0 <= objective <= 1e300:
            result[prefix + '_objective'] = objective
    # Earlier recovery records have no top-level training objective. Derive the
    # actual average from observed per-source objectives and sample counts.
    known_train = set(record.get('training_sources', {})) & {'anchor', 'retention', 'dagger'} if isinstance(record.get('training_sources'), dict) else set()
    if ('train_objective' not in result and {'anchor', 'dagger'} <= known_train
            and set(sources.get('train', {})) == known_train):
        values = sources['train'].values()
        if all(0 <= value.get('objective', -1) <= 1e300 and 1 <= value.get('samples', 0) <= 1e300
               and int(value['samples']) == value['samples'] for value in values):
            total = sum(value['samples'] for value in values)
            result['train_objective'] = sum(value['objective'] * (value['samples'] / total) for value in values)
    return result


def planner_metrics(record, is_planner, is_recovery=False):
    if is_recovery:
        return recovery_metrics(record)
    result = numbers(record, METRIC_KEYS)
    if is_planner:
        # Training MSE averages all XYZ coordinates across all three waypoints.
        # 3D positional RMSE = sqrt(mean(||prediction - target||^2)).
        for prefix in ('train', 'eval'):
            mse = result.get(prefix + '_mse')
            if mse is not None and 0 <= mse <= 1e300:
                result[prefix + '_waypoint_rmse_cm'] = 100 * math.sqrt(3 * mse)
    return result


def flight_scores(report, is_planner):
    contract, kind = report.get('model_contract'), report.get('evaluation_kind')
    if (not is_planner or not isinstance(contract, str) or contract not in PLANNER_CONTRACTS
            or not isinstance(kind, str) or report.get('status') != 'complete'):
        return None
    if contract in ACTION_TEMPORAL_CONTRACTS:
        if (kind != RECOVERY_EVALUATION_KIND or report.get('verification_status') != 'verified'
                or any(report.get(key) is not True for key in ('checkpoint_unchanged', 'source_unchanged', 'frozen_parent_unchanged'))):
            return None
    elif kind not in {'simulator_learned_policy_replay', 'simulator_learned_temporal_policy_replay'}:
        return None
    summary = report.get('summary', {})
    normal = summary.get('normal', {}) if isinstance(summary, dict) else {}
    if not isinstance(normal, dict):
        return None
    values = numbers(normal, ('success', 'collision', 'completed_episodes'))
    count = values.get('completed_episodes', 0)
    if count < 1 or int(count) != count or any(not 0 <= values.get(k, -1) <= 1 for k in ('success', 'collision')):
        return None
    return values


def flight_evaluation_identity(report):
    """Describe the evaluated artifact without reading a checkpoint or metrics."""
    checkpoint = report.get('checkpoint_sha256')
    short = (checkpoint[:12] if isinstance(checkpoint, str) and len(checkpoint) == 64
             and all(char in '0123456789abcdef' for char in checkpoint) else None)
    suite = report.get('scene_suite')
    return {'scene_suite': suite if isinstance(suite, str) and suite in ('diverse20-v1', NOVEL_SUITE) else 'unspecified',
            'checkpoint_sha256_short': short}


def candidate_comparisons(report):
    """Expose only named candidates and valid rates, never artifact locations."""
    evaluations = report.get('evaluations', [])
    if not isinstance(evaluations, list):
        return []
    groups = {role: {} for role in EVALUATION_ROLES}
    required = ('completed_episodes', 'success', 'collision', 'out_of_bounds')
    for evaluation in evaluations:
        if not isinstance(evaluation, dict):
            continue
        role = evaluation.get('evaluation_role')
        candidates = evaluation.get('candidates')
        if not isinstance(role, str) or role not in groups or not isinstance(candidates, list):
            continue
        for candidate in candidates:
            if not isinstance(candidate, dict):
                continue
            name = candidate.get('name')
            if not isinstance(name, str) or name not in CANDIDATE_NAMES or name in groups[role]:
                continue
            values = numbers(candidate, required + ('timeout',))
            if any(key not in values for key in required):
                continue
            count = values['completed_episodes']
            if count < 1 or int(count) != count:
                continue
            if any(not 0 <= values[key] <= 1 for key in required[1:]):
                continue
            if 'timeout' in candidate and ('timeout' not in values or not 0 <= values['timeout'] <= 1):
                continue
            if name == 'edited':
                scale = numbers(candidate, ('residual_scale',)).get('residual_scale')
                if scale is not None and 0 <= scale <= 1:
                    values['residual_scale'] = scale
            groups[role][name] = {'name': name, **values}
    return [{'evaluation_role': role,
             'candidates': [groups[role][name] for name in CANDIDATE_NAMES if name in groups[role]]}
            for role in EVALUATION_ROLES if groups[role]]


def safe_file(root: Path, relative: str) -> Path:
    """Accept only regular files resolving inside the configured run root."""
    root = root.resolve(strict=True)
    candidate = root / relative
    if Path(relative).is_absolute() or '..' in Path(relative).parts:
        raise ValueError('Invalid relative path')
    resolved = candidate.resolve(strict=True)
    if not resolved.is_relative_to(root) or not resolved.is_file():
        raise ValueError('File outside run root')
    return resolved


def read_record(root: Path, relative: str, lines=False):
    try:
        path = safe_file(root, relative)
        with path.open('rb') as stream:
            data = stream.read(MAX_BYTES + 1)
        if len(data) > MAX_BYTES:
            if not lines:
                return None
            # Read the most recent complete metric lines, with a fixed memory bound.
            with path.open('rb') as stream:
                stream.seek(max(0, path.stat().st_size - MAX_BYTES))
                stream.readline()
                data = stream.read(MAX_BYTES)
        text = data.decode('utf-8')
        if lines:
            result = []
            for line in text.splitlines():
                try:
                    value = json.loads(line)
                    if isinstance(value, dict):
                        result.append(value)
                except ValueError:
                    pass  # A writer may currently be appending its last line.
            return result[-1000:]
        value = json.loads(text)
        return value if isinstance(value, dict) else None
    except (OSError, ValueError, UnicodeError):
        return None


def numbers(record, keys):
    result = {}
    for key in keys:
        value = record.get(key)
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            continue
        try:
            if math.isfinite(value):
                result[key] = value
        except OverflowError:
            pass  # Oversized JSON integers cannot be represented by the chart.
    return result


def snapshot(root: Path, now=None):
    root = root.resolve(strict=True)
    now = time.time() if now is None else now
    runs = []
    # Training runs may be the root, its children, or experiment stage children.
    candidates = [root]
    for child in sorted(root.iterdir()):
        if child.is_dir() and not child.is_symlink():
            candidates.append(child)
            candidates.extend(p for p in sorted(child.iterdir()) if p.is_dir() and not p.is_symlink())
        if len(candidates) >= 500:
            break
    for directory in candidates[:500]:
        relative = directory.relative_to(root)
        def read(name, lines=False):
            return read_record(root, str(relative / name), lines)
        heartbeat, experiment = read('heartbeat.json') or {}, read('experiment.json') or {}
        config = read('config.json') or {}
        progress = numbers(experiment, ('completed_epochs', 'requested_epochs'))
        ceiling, stop = progress.get('requested_epochs'), config.get('stop_after_epochs')
        if type(stop) is int and stop > 0 and isinstance(ceiling, (int, float)) and stop < ceiling:
            progress['configured_epoch_ceiling'] = ceiling
            progress['requested_epochs'] = stop
        novel = novel_development(read('novel-development.json') or {}) if experiment.get('model_contract') in ACTION_TEMPORAL_CONTRACTS else None
        metrics = read('metrics.jsonl', True) or []
        contract = experiment.get('model_contract')
        is_planner = isinstance(contract, str) and contract in PLANNER_CONTRACTS
        is_recovery = is_planner and contract in ACTION_TEMPORAL_CONTRACTS
        flight_report = read('evaluation.json') or {}
        flights = flight_scores(flight_report, is_planner and
                                flight_report.get('model_contract') == experiment.get('model_contract'))
        evaluations = {}
        for name in ('evaluation.json', 'warm-development.json', 'final-development.json'):
            result = read(name) or {}
            summary = result.get('summary')
            if isinstance(summary, dict):
                evaluations[name.removesuffix('.json')] = {
                    mode: numbers(values, ('success', 'collision', 'out_of_bounds', 'distance',
                                          'altitude_violation_steps', 'simulation_time'))
                    for mode, values in summary.items() if mode in ('normal', 'blank', 'shuffle', 'teacher', 'short_context16', 'action_zero')
                    and isinstance(values, dict)}
        if not (heartbeat or experiment or metrics or evaluations):
            continue
        ages = []
        for name in ('heartbeat.json', 'experiment.json', 'metrics.jsonl'):
            try:
                ages.append(max(0, now - safe_file(root, str(relative / name)).stat().st_mtime))
            except (OSError, ValueError):
                pass
        status = experiment.get('status')
        status = status if isinstance(status, str) and status in TERMINAL else 'activity recorded; process unverified'
        phases = experiment.get('phases', [])
        runs.append({'name': str(relative) if str(relative) != '.' else root.name,
                     'status': status, 'updated_seconds_ago': min(ages) if ages else None,
                     'heartbeat': numbers(heartbeat, ('epoch', 'batch_offset', 'best_eval_mse', 'cumulative_wall_seconds')),
                     'metrics': [planner_metrics(item, is_planner, is_recovery) for item in metrics],
                     'progress': progress,
                     'is_waypoint_planner': is_planner, 'is_recovery_planner': is_recovery, 'flight_scores': flights,
                     'flight_evaluation_role': flight_report.get('evaluation_role')
                         if flight_report.get('evaluation_role') in ('development', 'held_out') else 'unspecified',
                     'flight_evaluation_identity': flight_evaluation_identity(flight_report) if flights else None,
                     'candidate_comparisons': candidate_comparisons(read('candidate-comparison.json') or {}),
                     'novel_development': novel,
                     'phases': [{'name': p.get('name') if isinstance(p.get('name'), str) and p.get('name') in
                                 ('initial', 'warm', 'corrections', 'merge', 'final', 'evaluation',
                                  'warm-development', 'final-development') else 'stage',
                                 'status': p.get('status') if isinstance(p.get('status'), str) and p.get('status') in TERMINAL | {'running'} else 'unknown'}
                                for p in phases[-30:] if isinstance(p, dict)] if isinstance(phases, list) else [],
                     'evaluations': evaluations})
    return {'runs': runs, 'process_status': 'Not inspected. Recent files do not prove a process is running.'}


HTML = r'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Drone training</title><style>
:root{color-scheme:dark}body{background:#0e1118;color:#e9eef5;font:15px system-ui;margin:32px auto;padding:0 22px;max-width:1080px}h1{font-size:28px;margin-bottom:8px}h2{font-size:20px;margin:0 0 10px}h3{font-size:17px;margin:0}p{line-height:1.6}small,.muted,.caption{color:#a6afc1}.caption{font-size:13px;margin:8px 0 20px}section{margin-top:28px}.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:20px;border-block:1px solid #2c3444;padding:20px 0;margin:20px 0 28px}.card span{color:#a6afc1;font-size:13px}strong{display:block;font-size:26px;font-weight:600;margin-top:4px}.chart-head{display:flex;justify-content:space-between;gap:12px;align-items:center}.legend{display:flex;gap:20px;margin:10px 0;color:#bac5d8;font-size:13px}.dot{display:inline-block;width:16px;height:3px;margin:0 6px 3px 0}.train{background:#65aaff}.validation{background:#ff9b4a}.plot{display:block;width:100%;height:auto;overflow:visible}.plot text{fill:#a6afc1;font:12px system-ui}.plot .grid{stroke:#283142;stroke-width:1}.plot .axis{stroke:#56617a}.plot circle:hover{opacity:1;stroke:#fff;stroke-width:2}button{background:#1c2535;color:#d8e5ff;border:1px solid #39455b;border-radius:7px;padding:6px 10px;cursor:pointer}button[aria-pressed=true]{border-color:#65aaff;color:#8cbcff}progress{width:100%;height:5px;accent-color:#65aaff}.flight-bar{height:10px;background:#273043;border-radius:5px;margin-top:12px;overflow:hidden}.flight-bar div{height:100%;background:#bda6ff}.empty{color:#a6afc1;border:1px dashed #394153;padding:16px;border-radius:8px}details{margin:24px 0;color:#a6afc1}summary{cursor:pointer}pre{white-space:pre-wrap}#error{color:#ffadad}
</style><h1>Drone training</h1><p class="muted">Current run · Mac Studio · refreshes every 10 seconds</p><p id="error" role="alert"></p><main id="runs"></main>
<script>
const el=(tag,text,parent)=>{let n=document.createElement(tag);if(text!==undefined)n.textContent=text;if(parent)parent.append(n);return n};
const fmt=v=>typeof v==='number'?Number(v.toPrecision(4)).toString():'—';
const ns='http://www.w3.org/2000/svg';
const svgEl=(tag,attrs,parent,text)=>{let n=document.createElementNS(ns,tag);for(let [k,v] of Object.entries(attrs))n.setAttribute(k,v);if(text!==undefined)n.textContent=text;parent.append(n);return n};
let logarithmic=false;
function plot(parent,rows,keys,yLabel,log=false){
 const svg=svgEl('svg',{viewBox:'0 0 1000 245',class:'plot',role:'img','aria-label':yLabel+' by epoch, training and validation'},parent);
 const points=rows.filter(r=>Number.isFinite(r.epoch));const values=points.flatMap(r=>keys.map(k=>r[k])).filter(v=>Number.isFinite(v)&&v>=0&&(!log||v>0));
 if(!values.length){svgEl('text',{x:65,y:100},svg,'Waiting for completed epochs');return}
 const xMin=Math.min(...points.map(r=>r.epoch)),xMax=Math.max(xMin+1,...points.map(r=>r.epoch));
 const transform=v=>log?Math.log10(v):v;
 let low=log?Math.floor(Math.log10(Math.min(...values))):0, high=log?Math.ceil(Math.log10(Math.max(...values))):Math.max(...values)*1.08;
 if(high<=low)high=low+1;
 const X=v=>75+(v-xMin)/(xMax-xMin)*905,Y=v=>205-(transform(v)-low)/(high-low)*175;
 for(let i=0;i<=4;i++){let t=low+(high-low)*i/4,y=205-i*175/4;svgEl('line',{x1:75,x2:980,y1:y,y2:y,class:'grid'},svg);svgEl('text',{x:65,y:y+4,'text-anchor':'end'},svg,fmt(log?10**t:t))}
 const ticks=[...new Set(Array.from({length:6},(_,i)=>Math.round(xMin+(xMax-xMin)*i/5)))];
 for(let t of ticks)svgEl('text',{x:X(t),y:223,'text-anchor':'middle'},svg,String(t));
 svgEl('line',{x1:75,x2:980,y1:205,y2:205,class:'axis'},svg);svgEl('text',{x:530,y:243,'text-anchor':'middle'},svg,'Epoch');svgEl('text',{x:75,y:15},svg,yLabel+(log?' · logarithmic scale':''));
 keys.forEach((key,i)=>{let d='',pen=false;const color=['#65aaff','#ff9b4a'][i];for(let row of points){let v=row[key];if(!Number.isFinite(v)||v<0||(log&&v<=0)){pen=false;continue}d+=(pen?' L':' M')+X(row.epoch)+','+Y(v);pen=true}svgEl('path',{d,fill:'none',stroke:color,'stroke-width':2,'stroke-linejoin':'round'},svg);for(let row of points){let v=row[key];if(!Number.isFinite(v)||v<0||(log&&v<=0))continue;let c=svgEl('circle',{cx:X(row.epoch),cy:Y(v),r:4,fill:color,opacity:.15},svg);svgEl('title',{},c,(i?'Validation':'Training')+' · epoch '+row.epoch+' · '+fmt(v)+' '+yLabel)}});
}
function card(parent,label,value){let c=el('div',undefined,parent);c.className='card';el('span',label,c);el('strong',value,c);return c}
function legend(parent,names=['Training','Validation']){let l=el('div',undefined,parent);l.className='legend';for(let name of names){let x=el('span',undefined,l);let dot=el('i',undefined,x);dot.className='dot '+(name==='Training'?'train':'validation');x.append(document.createTextNode(name))}}
function comparisonTables(parent,groups){
 const labels={parent:'Parent',memory:'Memory',edited:'Memory (edited)',followon:'After further training',memory_reset:'Memory reset',validation_best:'Memory (validation best)'};
 for(let group of groups||[]){el('h3',group.evaluation_role==='development'?'Development comparison':'Fresh held-out comparison',parent);let table=el('table',undefined,parent);table.style.width='100%';table.style.margin='12px 0 24px';let header=el('tr',undefined,el('thead',undefined,table));for(let label of ['Candidate','Flights','Success','Collision','Out of bounds','Timeout']){let th=el('th',label,header);th.scope='col';th.style.textAlign='left'}let body=el('tbody',undefined,table);for(let row of group.candidates){let tr=el('tr',undefined,body);let label=row.name==='edited'&&Number.isFinite(row.residual_scale)&&row.residual_scale>=0&&row.residual_scale<=1?'Edited memory ('+fmt(row.residual_scale*100)+'% correction)':labels[row.name];el('td',label,tr);el('td',fmt(row.completed_episodes),tr);for(let key of ['success','collision','out_of_bounds','timeout'])el('td',Number.isFinite(row[key])?fmt(row[key]*100)+'%':'—',tr)}}
}
function novelDevelopment(parent,result){
 if(!result)return;
 let panel=el('section',undefined,parent);el('h3','New scene development',panel);
 let note=el('p',result.scene_suite+' · development evidence · latest memory epoch '+result.candidate_epoch+' · checkpoint '+result.candidate_sha256_short+' · '+(result.status==='complete'?'Complete':'Partial')+' · memory '+result.candidate.completed_episodes+'/48 flights, parent '+result.parent.completed_episodes+'/48. Repeated use informs model selection.',panel);note.className='caption';
 let candidates=[{name:'parent',...result.parent},{name:'memory',...result.candidate}];if(result.validation_best){let best=result.validation_best;el('p','Validation best · epoch '+best.epoch+' · checkpoint '+best.sha256_short+' · '+best.completed_episodes+'/48 flights',panel).className='caption';candidates.push({name:'validation_best',...best})}comparisonTables(panel,[{evaluation_role:'development',candidates}]);
 for(let [field,title] of [['by_palette','Latest memory by appearance'],['by_family','Latest memory by family']]){let rows=result[field];if(!rows?.length)continue;let details=el('details',undefined,panel);el('summary',title,details);let table=el('table',undefined,details);table.style.width='100%';let header=el('tr',undefined,el('thead',undefined,table));for(let label of ['Group','Memory flights','Memory success','Parent flights','Parent success']){let th=el('th',label,header);th.scope='col';th.style.textAlign='left'}let body=el('tbody',undefined,table);for(let row of rows){let tr=el('tr',undefined,body);el('td',row.name.replaceAll('_',' '),tr);el('td',fmt(row.candidate.completed_episodes),tr);el('td',fmt(row.candidate.success*100)+'%',tr);el('td',fmt(row.parent.completed_episodes),tr);el('td',fmt(row.parent.success*100)+'%',tr)}}
}
function recoveryCharts(parent,rows){
 let last=rows.at(-1)||{};
 const charts=[
  ['DAgger teacher waypoint error',['train_dagger_waypoint_rmse_cm','eval_dagger_waypoint_rmse_cm'],'3D waypoint RMSE (cm)','Agreement with the accepted recovery teacher on DAgger examples. Lower is better.'],
  ['Frozen-parent anchor drift',['train_anchor_drift_cm','eval_anchor_drift_cm'],'3D drift from parent (cm)','Deviation from the frozen parent on legacy anchor examples with unavailable action history.']
 ];
 if(rows.some(row=>Number.isFinite(row.train_dagger_parent_drift_cm)||Number.isFinite(row.eval_dagger_parent_drift_cm)))charts.push(['DAgger drift from parent',['train_dagger_parent_drift_cm','eval_dagger_parent_drift_cm'],'3D drift from parent (cm)','Deviation from the frozen parent on DAgger observations with recorded action history. This is separate from agreement with the recovery teacher.']);
 if(rows.some(row=>Number.isFinite(row.train_retention_drift_cm)))charts.push(['Successful-flight retention drift',['train_retention_drift_cm'],'3D drift from parent (cm)','Deviation from the frozen parent on recorded successful parent flights. This is a training-only source; validation remains on legacy anchors and DAgger examples.']);
 for(let [title,keys,unit,note] of charts){el('h3',title,parent);legend(parent,keys.length===1?['Training']:['Training','Validation']);plot(parent,rows,keys,unit);let reading='Training '+fmt(last[keys[0]])+' cm';if(keys.length>1)reading+=' · Validation '+fmt(last[keys[1]])+' cm';let noteEl=el('p',reading+'. '+note,parent);noteEl.className='caption'}
}
function render(data){let main=document.getElementById('runs');main.replaceChildren();if(!data.runs.length)el('p','No run records found.',main);
 for(let run of data.runs){let box=el('section',undefined,main);el('h2',run.name,box);let done=['complete','epoch_budget'].includes(run.status);let label=done?'Training complete':run.status;let p=el('p',label+' · Last training update '+fmt(run.updated_seconds_ago)+' seconds ago',box);p.className='muted';let last=run.metrics.at(-1)||{};let epoch=last.epoch??run.progress.completed_epochs??0;let total=run.progress.requested_epochs;let cards=el('div',undefined,box);cards.className='cards';card(cards,run.progress.configured_epoch_ceiling?'Pilot epochs':'Epoch',fmt(epoch)+(total?' / '+fmt(total):''));if(run.novel_development){let n=run.novel_development;el('p','Flight evaluation '+(n.status==='complete'?'complete':'partial')+' · Model '+n.candidate.completed_episodes+'/48 · Original '+n.parent.completed_episodes+'/48',box).className='muted';}if(run.progress.configured_epoch_ceiling){el('p','Pilot limit: '+total+' epoch(s). Configured training ceiling: '+run.progress.configured_epoch_ceiling+' epochs.',box).className='caption';}
 if(run.is_recovery_planner){card(cards,'Training objective',fmt(last.train_objective));card(cards,'Validation objective',fmt(last.eval_objective))}else if(run.is_waypoint_planner){card(cards,'Training waypoint error',fmt(last.train_waypoint_rmse_cm)+' cm');card(cards,'Validation waypoint error',fmt(last.eval_waypoint_rmse_cm)+' cm')}else{card(cards,'Training loss',fmt(last.train_mse));card(cards,'Validation loss',fmt(last.eval_mse))}
 card(cards,'Epoch time',fmt(last.epoch_seconds)+' s');if(total){let progress=el('progress',undefined,box);progress.max=total;progress.value=epoch;progress.setAttribute('aria-label','Epoch progress')}
 let head=el('div',undefined,box);head.className='chart-head';el('h3',run.is_recovery_planner?'Objective':'Loss',head);let toggle=el('button','Log scale',head);toggle.setAttribute('aria-pressed',String(logarithmic));toggle.onclick=()=>{logarithmic=!logarithmic;render(data)};legend(box);if(run.is_recovery_planner){plot(box,run.metrics,['train_objective','eval_objective'],'Objective',logarithmic)}else{plot(box,run.metrics,['train_mse','eval_mse'],'MSE (m²)',logarithmic)}let cap=el('p',run.is_recovery_planner?'Lower is better. DAgger examples follow the recovery teacher; anchor examples preserve frozen-parent behavior. The objective also includes any configured residual penalty.':'Lower is better. Validation uses separate simulated scenes that are not used for gradient updates.',box);cap.className='caption';
 if(run.is_recovery_planner){recoveryCharts(box,run.metrics)}else if(run.is_waypoint_planner){el('h3','Waypoint error',box);legend(box);plot(box,run.metrics,['train_waypoint_rmse_cm','eval_waypoint_rmse_cm'],'3D waypoint RMSE (cm)');let note=el('p','Lower is better. This is the same loss expressed as a 3D distance: 100 × √(3 × MSE). It measures agreement with expert waypoints, not distance from an obstacle.',box);note.className='caption'}
 el('h3','Last completed evaluation',box);let flight=run.flight_scores;let fc=el('div',undefined,box);fc.className='cards';for(let [label,key] of [['Success rate','success'],['Collision rate','collision']]){let c=card(fc,label,flight?fmt(flight[key]*100)+'%':'Not evaluated yet');if(flight){let b=el('div',undefined,c);b.className='flight-bar';let f=el('div',undefined,b);f.style.width=flight[key]*100+'%';if(key==='collision')f.style.background='#ff9b4a'}}
 let evaluationIdentity=run.flight_evaluation_identity||{};let evaluationLabel='Suite '+(evaluationIdentity.scene_suite||'unspecified')+' · checkpoint '+(evaluationIdentity.checkpoint_sha256_short||'unspecified');let role=run.flight_evaluation_role==='development'?'development':run.flight_evaluation_role==='held_out'?'held-out':'evaluation';let fn=el('p',flight?'Measured on '+flight.completed_episodes+' completed '+role+' flights. '+evaluationLabel+'. Success: higher is better. Collisions: lower is better. Other outcomes, such as timeouts, mean these rates need not sum to 100%.':'These rates require completed test flights with the learned model. They are not inferred from loss and are not available per epoch for this run.',box);fn.className='caption';
 comparisonTables(box,run.candidate_comparisons);
 novelDevelopment(box,run.novel_development);
 let details=el('details',undefined,box);el('summary','How to read these metrics',details);el('p','Training loss is collected while weights are updating; validation is measured after each epoch. Watch validation error as well as training error. Low waypoint error alone does not prove the drone can finish a flight. Simulator results do not certify real-world flight.',details);el('p',data.process_status,details);
 }}
async function refresh(){try{let response=await fetch('/api/runs',{cache:'no-store'});if(!response.ok)throw Error();render(await response.json());document.getElementById('error').textContent=''}catch(e){document.getElementById('error').textContent='Refresh failed; displayed data may be stale.'}}
refresh();setInterval(refresh,10000);
</script></html>'''


def handler_for(root):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            path = urlsplit(self.path).path
            if path not in ('/', '/api/runs'):
                self.send_error(404)
                return
            try:
                body = HTML.encode() if path == '/' else json.dumps(snapshot(root), allow_nan=False).encode()
            except OSError:
                self.send_error(503, 'Run directory unavailable')
                return
            self.send_response(200)
            self.send_header('Content-Type', 'text/html; charset=utf-8' if path == '/' else 'application/json')
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.send_header('X-Frame-Options', 'DENY')
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format, *args):
            pass
    return Handler


def validate_host(value):
    """Restrict this unauthenticated read-only server to IPv4 loopback/tailnet."""
    try:
        address = ipaddress.IPv4Address(value)
    except ipaddress.AddressValueError:
        raise argparse.ArgumentTypeError('host must be a literal IPv4 loopback or Tailscale address') from None
    if not address.is_loopback and address not in ipaddress.IPv4Network('100.64.0.0/10'):
        raise argparse.ArgumentTypeError('host must be an IPv4 loopback or Tailscale address')
    return str(address)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-root', required=True, type=Path)
    parser.add_argument('--host', default='127.0.0.1', type=validate_host, help='Explicit bind address; use the Studio Tailscale IP for tailnet access')
    parser.add_argument('--port', default=8765, type=int)
    args = parser.parse_args(argv)
    if not args.run_root.is_dir():
        parser.error('--run-root must be an existing directory')
    with ThreadingHTTPServer((args.host, args.port), handler_for(args.run_root.resolve())) as server:
        print(f'Drone dashboard listening on http://{args.host}:{args.port}', flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == '__main__':
    main()
