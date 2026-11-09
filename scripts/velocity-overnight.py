"""Bounded simulator-only continuation, corrective data and curriculum campaign."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from drone_nav.attitude_collection import atomic_json, file_hash
from drone_nav.levit_training import mount_check

DEV_SUITE = 'velocity-diagnostic-physical-disturbance-v2'
FINAL_SUITE = 'velocity-confirmation-fresh-v1'
STAGES = ('continuation', 'corrective', 'expanded')


def evaluation_summary(results):
    expected = {'training': 8, 'navigation': 8, 'recovery': 24}
    for name, count in expected.items():
        r = results[name]
        if not r.get('complete') or r.get('expected') != count or len(r.get('flights', [])) != count:
            raise ValueError('Incomplete development coverage')
        if r.get('evaluation_suite') != DEV_SUITE:
            raise ValueError('Development suite identity mismatch')
    invalid = sum(r['outcomes'].get('invalid-expert-or-disturbance', 0) for r in results.values())
    n, r = results['navigation']['outcomes'], results['recovery']['outcomes']
    def points(o, count):
        return (100*o.get('success',0)+10*o.get('exit',0)+5*o.get('timeout',0))/count
    score = None if invalid else .7*points(n,8)+.3*points(r,24)
    return dict(training_success=results['training']['outcomes'].get('success',0),
        navigation=n, recovery=r, invalid=invalid, score=score,
        recovery_applied=results['recovery'].get('disturbances_applied',0),
        rank=[n.get('success',0), r.get('success',0),
              -sum(o.get('collision',0) for o in (n,r)), -sum(o.get('exit',0) for o in (n,r)),
              results['training']['outcomes'].get('success',0)])


def improves(candidate, incumbent):
    return candidate['invalid']==0 and (incumbent['invalid']>0 or tuple(candidate['rank'])>tuple(incumbent['rank']))


def ready_for_growth(summary, original):
    return summary['invalid']==0 and summary['training_success']>=6 and summary['navigation']['success']>=original['navigation']['success']


def strong(summary):
    return summary['invalid']==0 and summary['training_success']>=6 and summary['navigation']['success']>=7 and summary['recovery']['success']>=20


def training_seconds(epoch_seconds):
    return max(600, int(5*epoch_seconds*1.5+120))


def block_seconds(epoch_seconds):
    # Three evaluation processes may each consume their full 700 s envelope.
    return training_seconds(epoch_seconds)+2100+120


class Campaign:
    def __init__(self, args):
        self.args=args
        self.root=args.output.resolve()
        if self.root.exists(): raise ValueError('New campaign output required; preserve previous run')
        if not 0 < args.hours <= 10: raise ValueError('Campaign permits at most ten hours')
        if not args.initial_policy.is_file() or file_hash(args.initial_policy)!=args.initial_policy_sha256:
            raise ValueError('Initial policy identity mismatch')
        mount_check()
        self.nas=args.nas.resolve()
        if not self.nas.is_relative_to(Path('/Volumes/ML_Checkpoints/drone-model').resolve()):
            raise ValueError('NAS path outside mounted project root')
        if '[Excluded]' not in subprocess.check_output(['tmutil','isexcluded',str(self.root.parent)],text=True):
            raise ValueError('Bulk output parent must be Time Machine excluded')
        self.source=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
        if self.source!=args.source_commit: raise ValueError('Pinned checkout changed')
        if subprocess.check_output(['git','status','--porcelain','--untracked-files=no'],text=True).strip():
            raise ValueError('Tracked source edits are forbidden during a campaign')
        self.root.mkdir()
        for name in ('logs','stages','evaluations'): (self.root/name).mkdir()
        self.started=time.time();self.deadline=time.monotonic()+args.hours*3600
        self.state=dict(contract='velocity-staged-overnight-v1',source_commit=self.source,
            started=self.started,deadline_unix=self.started+args.hours*3600,phase='preparing',
            active_stage=None,evaluations=[],decisions=[],best=None,confirmation=None,
            score_definition='70% navigation + 30% recovery; each trial success100, exit10, timeout5, collision0. Invalid trials withhold score. Selection prioritizes safe goals.',
            stage_epoch_limit=30,block_epochs=5,simulator_only=True)
        self.children=[]
        self.save()

    def save(self, phase=None):
        if phase:self.state['phase']=phase
        self.state['updated']=time.time()
        atomic_json(self.root/'campaign.json',self.state)

    def remaining(self): return self.deadline-time.monotonic()

    def run(self,label,module,arguments,maximum,allowed=(0,)):
        if self.remaining()<30: raise TimeoutError('Campaign deadline reached')
        self.save(label)
        env=dict(os.environ,PYTORCH_ENABLE_MPS_FALLBACK='0')
        with (self.root/'logs'/(label+'.log')).open('x') as log:
            process=subprocess.Popen([sys.executable,'-m',module,*map(str,arguments)],stdout=log,stderr=subprocess.STDOUT,env=env)
            try: code=process.wait(timeout=min(maximum,self.remaining()))
            except subprocess.TimeoutExpired:
                process.kill();process.wait();raise TimeoutError(label+' wall budget exhausted')
        if code not in allowed: raise RuntimeError(label+' failed with exit '+str(code))
        return code

    def mirror(self,folder):
        mount_check()
        for p in folder.rglob('*'):
            if not p.is_file() or p.name.endswith(('.tmp','.partial','.lock')):continue
            if self.remaining()<10: raise TimeoutError('NAS archival deferred at deadline')
            target=self.nas/p.relative_to(self.root)
            mount_check();target.parent.mkdir(parents=True,exist_ok=True)
            sha=file_hash(p)
            if target.exists() and file_hash(target)==sha:continue
            partial=target.with_suffix(target.suffix+'.partial')
            shutil.copyfile(p,partial)
            if file_hash(partial)!=sha:raise RuntimeError('NAS content mismatch')
            partial.replace(target)

    def evaluate(self,checkpoint,label):
        results={};checksum=file_hash(checkpoint)
        for name,split,recovery in [('training','training',False),('navigation','development',False),('recovery','development',True)]:
            output=self.root/'evaluations'/(label+'-'+name+'.json')
            args=['--checkpoint',checkpoint,'--output',output,'--split',split,'--suite',DEV_SUITE,'--wall-seconds',650]
            if recovery:args+=['--recovery']
            self.run(label+'-'+name,'drone_nav.velocity_evaluate',args,700,allowed=(0,2))
            results[name]=json.loads(output.read_text())
            if results[name]['checkpoint_sha256']!=checksum:raise RuntimeError('Evaluated checkpoint changed')
        summary=evaluation_summary(results)
        row=dict(label=label,checkpoint=str(checkpoint),sha256=checksum,**summary)
        self.state['evaluations'].append(row)
        self.mirror(self.root/'evaluations');self.save()
        return row

    def verify_epoch(self,folder,epoch):
        p=folder/f'epoch-{epoch:03d}.pt';r=json.loads(p.with_suffix('.json').read_text())
        mount_check()
        if not r['nas_verified'] or r['new_swapouts']!=0:raise RuntimeError('Epoch memory or NAS acceptance failed')
        sha=file_hash(p)
        if sha!=r['checkpoint_sha256'] or sha!=file_hash(self.nas/p.relative_to(self.root)):
            raise RuntimeError('Epoch checkpoint identity or mirror differs')
        for split in ('train','validation'):
            import math
            if not math.isfinite(r['metrics'][split]['mse']):raise RuntimeError('Nonfinite epoch metric')
        return p,r

    def train_stage(self,name,parent,extra=()):
        stage=self.root/'stages'/name;self.state['active_stage']=name
        fixed=['--run-kind','continuation','--data',self.root/'dataset','--output',stage,
            '--nas',self.nas/'stages'/name,
            '--initial-policy',parent['checkpoint'],'--initial-policy-sha256',parent['sha256'],*extra]
        latest=None;plateau=0;epoch_seconds=120 if name=='continuation' else 165 if name=='corrective' else 600
        for epoch in range(5,31,5):
            reserve=3100 if strong(self.state['best']) else 0
            if self.remaining()<block_seconds(epoch_seconds)+reserve:
                self.state['decisions'].append(dict(stage=name,reason='insufficient budget for complete next block'));break
            args=[*fixed,'--epochs',epoch,'--wall-seconds',36000]
            if latest:args+=['--resume',latest]
            self.run(name+'-epoch'+str(epoch),'drone_nav.velocity_training',args,training_seconds(epoch_seconds))
            for number in range(epoch-4,epoch+1):latest,receipt=self.verify_epoch(stage,number)
            epoch_seconds=receipt['epoch_seconds']
            candidate=self.evaluate(latest,name+'-epoch'+str(epoch))
            if improves(candidate,self.state['best']):self.state['best']=candidate;plateau=0
            else:plateau+=1
            self.save()
            if strong(self.state['best']):
                self.state['decisions'].append(dict(stage=name,reason='strong development candidate; freeze for fresh confirmation'));break
            if plateau>=2:
                self.state['decisions'].append(dict(stage=name,reason='two blocks without better flight performance; change data next'));break
        self.mirror(stage)

    def confirm(self):
        if not strong(self.state['best']) or self.remaining()<3100:return
        frozen=dict(candidate=self.state['best'],original=self.original,suite=FINAL_SUITE,
            frozen_at=time.time(),source_commit=self.source,feedback_used_for_training=False)
        atomic_json(self.root/'frozen-confirmation.json',frozen)
        results=[]
        for who,parent in [('candidate',self.state['best']),('original',self.original)]:
            for recovery in (False,True):
                label='confirmation-'+who+('-recovery' if recovery else '-navigation')
                output=self.root/'evaluations'/(label+'.json')
                args=['--checkpoint',parent['checkpoint'],'--output',output,'--split','development',
                    '--suite',FINAL_SUITE,'--wall-seconds',700]
                if recovery:args+=['--recovery']
                self.run(label,'drone_nav.velocity_evaluate',args,750,allowed=(0,2))
                value=json.loads(output.read_text())
                results.append(dict(label=label,complete=value['complete'],expected=value['expected'],outcomes=value['outcomes']))
        self.state['confirmation']=results
        self.mirror(self.root/'evaluations')

    def execute(self):
        self.original=self.evaluate(self.args.initial_policy,'original-epoch005')
        self.state['best']=self.original;self.save()
        for split in ('train','validation'):
            self.run('collect-base-'+split,'drone_nav.velocity_collection',
                ['--output',self.root/'dataset'/split,'--split',split,'--wall-seconds',1200],1250)
        # Each trainer independently validates causal data and source identities.
        self.train_stage('continuation',self.state['best'])
        self.mirror(self.root/'dataset')
        if not strong(self.state['best']) and self.remaining()>2400:
            corrections=self.root/'corrective-data'
            self.run('collect-corrections','drone_nav.velocity_dagger',
                ['--output',corrections,'--learner-checkpoint',self.state['best']['checkpoint'],
                 '--profile','registered-windows-v2','--wall-seconds',1800],1850,allowed=(0,1))
            from drone_nav.velocity_dagger import validated_eligible_records
            try:
                validated_eligible_records(corrections)
            except ValueError as exc:
                self.state['decisions'].append(dict(stage='corrective',reason='Dataset not qualified: '+str(exc)))
            else:self.train_stage('corrective',self.state['best'],['--dagger-data',corrections])
            self.mirror(corrections)
        if not strong(self.state['best']) and ready_for_growth(self.state['best'],self.original) and self.remaining()>6000:
            expanded=self.root/'expanded-data'
            self.run('collect-expanded','drone_nav.velocity_curriculum',
                ['--output',expanded,'--wall-seconds',1800],1850)
            self.train_stage('expanded',self.state['best'],['--expanded-data',expanded])
            self.mirror(expanded)
        elif not strong(self.state['best']):
            self.state['decisions'].append(dict(stage='expanded',reason='Learnability gate or remaining time did not qualify expansion'))
        self.confirm()
        self.save('complete-review-required')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('output','nas','initial-policy'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--initial-policy-sha256',required=True);p.add_argument('--source-commit',required=True)
    p.add_argument('--hours',type=float,default=10)
    a=p.parse_args();c=Campaign(a)
    try:c.execute()
    except Exception as exc:
        c.state['error']=str(exc);c.save('stopped-review-required');raise
    finally:
        mount_check();c.nas.mkdir(parents=True,exist_ok=True)
        for name in ('campaign.json','frozen-confirmation.json'):
            if (c.root/name).exists():shutil.copyfile(c.root/name,c.nas/name)


if __name__=='__main__':main()
