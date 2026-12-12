"""Rebuild every comparison from saved per-window and per-projection observations."""
import csv, io, json, sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
from protocol import ROOT, RESULTS, BASE, LADDER, CONTROLS, DIAGNOSTICS, load, check
from common import SHAPES, writejson, sha
from measure import count

ARM=['fp32']+LADDER+CONTROLS
SPLITS=['val','test']
DRAW=np.random.default_rng(812).integers(32,size=(10000,32))

def obs(split,name):
    if name=='fp32':
        return load(RESULTS/('val.teacher.json' if split=='val' else 'eval.teacher.json'))
    if split=='test':
        return load(RESULTS/'test'/(name+'.json'))
    if name.endswith('.a8'):
        return load(RESULTS/'val-a8'/(name[:-3]+'.json'))
    return load(RESULTS/'validation'/(name+'.json'))

def error(split,name):
    if name=='fp32':
        return dict(ood_mse=0.,f_mse=0.)
    if split=='test':
        return load(RESULTS/'test'/(name+'.ood.json'))
    return load(RESULTS/'val-ood'/(name+'.json'))

def pair(a,b):
    d=np.array(a['seq_nll'])-np.array(b['seq_nll'])
    lo,hi=np.exp(np.percentile(d[DRAW].mean(axis=1),[2.5,97.5]))
    return dict(wins=int((d<0).sum()),ties=int((d==0).sum()),ratio=float(np.exp(d.mean())),
                lower=float(lo),upper=float(hi))

def paired(split):
    scores={k:obs(split,k) for k in ARM+[n+'.a8' for n in LADDER]}
    return {n:{key:pair(a,b) for key,b in scores.items()} for n,a in scores.items()}

def rows():
    for split in SPLITS:
        for n in ARM+(['.diagnostic'] if split=='val' else []):
            group=DIAGNOSTICS if n=='.diagnostic' else [n]
            for name in group:
                obsrow=obs(split,name)
                data=error(split,name)
                size=count(name)
                a8=obs(split,name+'.a8') if name in LADDER+['p-tuned-32'] else {}
                yield dict(split=split,method=name,**size,ppl=obsrow['ppl'],a8_ppl=a8.get('ppl',''),
                    kl=obsrow.get('kl',''),f_mse=data['f_mse'],ood_mse=data['ood_mse'],
                    wins_e15=pair(obsrow,obs(split,BASE))['wins'],
                    wins_q2k=pair(obsrow,obs(split,'q2k'))['wins'],
                    wins_fp32=pair(obsrow,obs(split,'fp32'))['wins'])

def attribution():
    joint=obs('val',BASE)
    ref=obs('val','fp32')
    data={}
    for group,keys in [('projection',list(SHAPES)),('band',['early','middle','late'])]:
        pieces={}
        for key in keys:
            row=obs('val','only-'+key)
            pieces[key]={k:row[k] for k in ['ppl','delta_ppl','delta_nll','kl']}
        delta=np.array(joint['seq_nll'])-ref['seq_nll']
        for key in keys:
            delta-=np.array(obs('val','only-'+key)['seq_nll'])-ref['seq_nll']
        res={'parts':pieces,'joint_ppl':joint['ppl'],'joint_kl':joint['kl'],
             'joint_nll_increase':joint['delta_nll'],'window_interactions':delta.tolist()}
        for k in ('kl','delta_nll'):
            total=sum(r[k] for r in pieces.values())
            res[k+'_sum']=total
            res[k+'_interaction']=joint[k]-total
        check(abs(delta.mean()-res['delta_nll_interaction'])<1e-12,'interaction decomposition')
        res['interaction_multiplier']=np.exp(delta.mean())
        res['interaction_ci']=np.percentile(delta[DRAW].mean(axis=1),[2.5,97.5]).tolist()
        data[group]=res
    return data

def csv_text():
    buf=io.StringIO()
    records=list(rows())
    out=csv.DictWriter(buf,fieldnames=list(records[0]),lineterminator='\n')
    out.writeheader()
    out.writerows(records)
    return buf.getvalue()

def table(pairs):
    text=['# Locked accuracy results','',
          'The FP32 and compressed rows use the same 4,064 labels per split. All compressed rows cover all 210 matrices. '
          'Wins count strictly lower mean negative log likelihood in 32 paired windows. Equal models tie. '
          'The [CSV](results/accuracy.csv) contains full precision, [all pairings](results/paired.json) include ties and interval endpoints, and the [registration](registration.json) records the decision rule.','',
          '## Storage','',
          'Bytes include all rank, sign, shift, scale, padding, minimum and index bytes. Total includes the shared FP32 table and normalization parameters. See [wire definitions](METHODS.md).','',
          '| Stream | Code and sign B | Scale and minimum B | Linear B | Total B | bpw |','|---|---:|---:|---:|---:|---:|']
    for name in ARM:
        s=count(name)
        text.append(f"| {name} | {s['code_with_signs']:,} | {s['scale']:,} | {s['linear']:,} | {s['total']:,} | {s['bpw']} |")
    for split in ['test','val']:
        title='Test' if split=='test' else 'Validation'
        text+=['','## '+title,'','All projection inputs use FP32 in this table. The final column is the ratio of model PPL to E15 G PPL with a paired percentile interval.','',
            '| Stream | PPL | Teacher MSE | Wins vs E15 | vs Q2_K | vs FP32 | Ratio [95%] |',
            '|---|---:|---:|---:|---:|---:|---:|']
        for name in ARM:
            a=obs(split,name)
            e=error(split,name)
            pairs_for_name=pairs[split][name]
            p=pairs_for_name[BASE]
            ratio=f"{p['ratio']:.4g} [{p['lower']:.4g}, {p['upper']:.4g}]" if name!=BASE else '—'
            wins=' | '.join('—' if name==j else str(pairs_for_name[j]['wins']) for j in (BASE,'q2k','fp32'))
            text.append(f"| {name} | {a['ppl']:,.6f} | {e['ood_mse']:.8f} | {wins} | {ratio} |")
        text+=['','### '+title+' lattice details','',
            'For A8, the E15 comparison also uses A8. The two matched-budget comparisons use FP32 activations on both sides. Each pair of controls appears in the storage table in RTN, feedback order.','',
            '| Stream | A8 PPL | A8 wins vs E15 | A8 wins vs Q2_K FP32 | FP32 wins vs matched RTN | vs matched feedback |',
            '|---|---:|---:|---:|---:|---:|']
        for i,name in enumerate(LADDER):
            row=obs(split,name+'.a8')
            p=pairs[split][name+'.a8']
            wins=p[BASE+'.a8']['wins'] if name!=BASE else '—'
            offset=2*[0,1,2,2,3,3][i]
            eq=[pairs[split][name][j]['wins'] for j in CONTROLS[offset:offset+2]]
            text.append(f"| {name} | {row['ppl']:.6f} | {wins} | {p['q2k']['wins']} | {eq[0]} | {eq[1]} |")
    text+=['','## Validation-only ablations','',
        '| Stream | bpw | PPL | KL, nats | Teacher MSE |',
        '|---|---:|---:|---:|---:|']
    for name in [BASE]+DIAGNOSTICS+LADDER[1:]:
        a=obs('val',name)
        e=error('val',name)
        text.append(f"| {name} | {count(name)['bpw']:.6f} | {a['ppl']:.6f} | {a['kl']:.6f} | {e['ood_mse']:.8f} |")
    text+=['','The larger learning rate for 32-weight groups also produced '
           +f"{obs('val','p-tuned-32.a8')['ppl']:.6f} A8 PPL on validation. "
           'It was excluded from test during registration. Each interval uses 10,000 paired window resamples with seed 812. Validation intervals are descriptive after selection. Small samples and dependence within the corpus limit extrapolation.']
    return '\n'.join(text)+'\n'

if __name__=='__main__':
    writejson(RESULTS/'attribution.json',attribution())
    if '--attribution' not in sys.argv:
        pairs={s:paired(s) for s in SPLITS}
        writejson(RESULTS/'paired.json',pairs)
        (RESULTS/'accuracy.csv').write_text(csv_text())
        (ROOT/'ACCURACY.md').write_text(table(pairs))
