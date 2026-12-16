"""Offline audit of both native traces, source mutations and raw stage timings."""
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from engine import BITS, THREADS, cm, np, prompt_ids, summary
from mutants import sources

check=cm.check
RESULTS=cm.RESULTS


def report(name):
    data=json.loads((RESULTS/(name+'.json')).read_text())
    check(0<data['rss_kib']<2**21,name+' peak RSS')
    if 'methods' in data:
        check(data['checkpoint_sha256']==cm.SHA and set(data['methods'])==set(BITS),name)
        check(data['prompt']==prompt_ids().tolist(),name+' prompt')
    return data


def verify_traces():
    plain,san=report('engine'),report('engine_san')
    check(plain['asan_ubsan'] is False and san['asan_ubsan'] is True,'sanitizers')
    check(plain['methods']==san['methods'],'instrumented trace parity')
    counts=dict(raw=466560,rotated=293760,ticks=293760,step=360,logits=147456,ids=3)
    for name,row in plain['methods'].items():
        check(cm.sha(cm.path(name))==row['sha256'],name+' payload')
        check(row['steps']==3 and row['projections']==210 and row['threads']==[1,8],name)
        check(row['compared_per_thread']==counts and set(row['hashes'])==set(counts),name)
        check(all(len(bytes.fromhex(x))==32 for x in row['hashes'].values()),name+' trace')
        check(row['max_ulp']==row['mismatches']==0,name+' parity')
    check((RESULTS/'sanity.txt').read_text()==
          'Codewords 65536, widths 576/1536, groups 32/64, 23040 dots, 0 mismatches\n',
          'sanitized C harness')
    return plain['methods']


def verify_mutants():
    path=RESULTS/'engine_mutants.json'
    data=json.loads(path.read_text())
    check(data['method']=='p64' and data['sha256']==cm.sha(cm.path('p64')),'mutated payload')
    check(data['steps']==2 and data['threads']==[1,8],'mutant coverage')
    labels={name for name,_ in sources()}
    check(labels==set(data['killed']) and len(labels)==data['total']>=20,'mutant inventory')
    for label,outcome in data['killed'].items():
        check(set(outcome)=={'1','8'} and outcome['1']==outcome['8'],label)
        if label=='lost_publication':
            check(outcome['1']=='rejected unowned tile',label)
        else:
            check(outcome['1'] in ('raw','rotated','ticks','step','logits','ids'),label)
    modes=['-I -B','-I -O -B','-I -B -W error']
    lines=[f'{m} Native mutants killed {len(labels)} at 1T and 8T {cm.sha(path)}' for m in modes]
    check((RESULTS/'mutation_modes.txt').read_text().splitlines()==lines,'mutant modes')


def verify_time(traces):
    data=report('engine_time')
    rounds=data['measured_trials']
    tokens=data['measured_tokens']
    check(rounds==7 and tokens==12 and data['warmup_trials']==1,'trials')
    rng=np.random.default_rng(20261211)
    cases=[[m,t] for m in BITS for t in THREADS]
    check(len(data['rounds'])==rounds+1 and data['seed']==20261211,'order')
    for r in data['rounds']:
        check(r['order']==[cases[i] for i in rng.permutation(len(cases))],'case schedule')
    for name,row in data['methods'].items():
        check(row['sha256']==traces[name]['sha256'],name+' timed bytes')
        check(row['prefix3_sha256']==traces[name]['hashes']['logits'],name+' timed logits')
        check(len(row['ids'])==tokens+2 and set(row['threads'])=={'1','4','8'},name)
        for count,trial in row['threads'].items():
            raw=np.asarray(trial['ns'])
            check(raw.shape==(rounds,5) and (raw>0).all(),name+' timer')
            linear,full,act,dispatch,head=raw.T
            check((linear>=act+dispatch).all() and (full>=linear+head).all(),name+' nesting')
            tiles=np.asarray(trial['rescue_and_worker_tiles'])
            check(tiles.shape==(rounds,int(count)+1) and (tiles>=0).all(),name+' workers')
            check((tiles[:,1:].sum(axis=1)-tiles[:,0]==(tokens+2)*2892).all(),name+' ownership')
            for metric,vals in zip(('linear','full','activation','dispatch','head'),raw.T):
                check(trial[metric]==summary(vals/tokens),name+' '+count+' '+metric)
    for name,profile in report('kernel_profile')['results'].items():
        check((profile['rows'],profile['k'])==cm.SHAPES[name],name+' profile')
        for method,times in profile['trials_ns'].items():
            check(len(times)==9 and min(times)>0,method+' profile')
            ns=np.median(times)/(profile['rows']*profile['k']*profile['repeat'])
            check(ns==profile['median_ns_weight'][method],method+' median')


if __name__=='__main__':
    traces=verify_traces()
    verify_mutants()
    verify_time(traces)
    from native_report import DEST, render
    check(DEST.read_text()==render(),"native report")
    print('Verified native traces, mutations, timer arithmetic and replay consistency')
