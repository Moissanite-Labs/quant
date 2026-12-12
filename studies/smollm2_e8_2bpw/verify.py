"""Audit without any new test inference. Failure checks survive optimized Python."""
import ast,hashlib,json,math,sys,subprocess
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
from common import CACHE, ROOT, RESULTS, check, rss, sha, path, SHAPES
from prepare import check_windows
from protocol import BASE, LADDER, CONTROLS, DIAGNOSTICS, load, locked, LOCK
from measure import count, ROWS, N, SHARED
from figure import chart
from report import obs, error, ARM, SPLITS, paired, attribution, csv_text, table
import polar

def close(a,b,name):
    check(math.isclose(a,b,rel_tol=2e-12,abs_tol=2e-13),name)

def check_nll(a):
    seq=np.array(a['seq_nll'])
    check(seq.shape==(32,) and a['tokens']==4064 and (seq>=0).all(),'coverage')
    close(seq.mean(),a['nll'],'nll')
    close(math.exp(a['nll']),a['ppl'],'ppl')
    check(len(bytes.fromhex(a['token_loss_sha256']))==32,'loss hash')

def check_inputs():
    pin=load(RESULTS/'inputs.json')
    windows,n=check_windows({k:np.load(CACHE/(k+'.npy')) for k in ['cal','val','eval']})
    check(windows==pin['window_sha256'] and n==pin['distinct_16_token_spans']==10845,'window hashes')
    check(min(np.diff(sorted(sum(pin['starts'].values(),[]))))>=128,'intervals')
    for key,digest in pin['packs'].items():
        check(sha(path(key))==digest,('input',key))
    for split in ('cal','val','eval'):
        teacher=load(RESULTS/(split+'.teacher.json'))
        if split!='cal':
            check_nll(teacher)
        check(len(bytes.fromhex(teacher['grams_sha256']))==32,'gram hash')
    check(load(RESULTS/'eval.teacher.json')['grams_sha256']=='85ec0e816f1d113212c57634a50fb88b87050e3da1ac36563db27f8763c5f2fb','teacher Gram')
    check(obs('test',BASE)['token_loss_sha256']=='cfd9b6e00374c5e8a38935477433e480c495b5b13a33f486bae61a4a213e1f6a','reference E15')
    check(obs('test',BASE+'.a8')['logits_sha256']=='0bd7d4cad30d4f190ce3356e5738d4bebeb074c3ae496afd59f14653982a7ffd','reference A8')
    for method,value in [('fp32',37.89682215830476),(BASE,179.56603675725714),('q2k',9050.777607799102)]:
        close(obs('test',method)['ppl'],value,method)

def wire():
    check((ROWS,N,SHARED)==(155520,106168320,113386752),'weight count')
    for file in RESULTS.glob('*.fit.json'):
        method=file.name.split('.')[0]
        rec=load(file)
        check(rec['size']==count(method)['linear'] and rec['sha256']==sha(path(method)),method)
        if 'calibration_kl' in rec:
            check(len(rec['calibration_kl'])==32 and np.isfinite(rec['calibration_kl']).all(),'distillation')
            changed=0
            for l in range(30):
                for n in SHAPES:
                    data,steps=polar.read(method,l,n,True)
                    raw,base=polar.read('p'+method.split('-')[-1],l,n,True)
                    check(np.array_equal(data,raw),'changed code')
                    check(np.max(abs(steps.astype('f4')/base-1))<.121,'step bound')
                    changed+=int(np.sum(steps!=base))
            check(changed>0,'empty update')
    spectra=load(RESULTS/'condition.json')
    check(len(spectra)==120 and {(r['layer'],r['source']) for r in spectra}==
          {(l,n) for l in range(30) for n in ('q','o','gate','down')},'spectra')
    for r in spectra:
        a,b,t=r['low'],r['high'],r['ridge']
        close(t,max((b-131072*a)/131071,b*2**-24),'ridge')
        check(a+t>0 and (b+t)/(a+t)<131072.0001,'condition number')

def results():
    reg,commit=locked()
    test=RESULTS/'test'
    check(load(test/'seal.json')==dict(commit=commit,registration=sha(LOCK)),'registration identity')
    expected={'seal.json'}|{n+ext for n in reg['arms'] for ext in ('.json','.ood.json')}|{n+'.a8.json' for n in LADDER}
    check({p.name for p in test.iterdir()}==expected,'extra or missing test record')
    check(reg['fp32']==ARM and reg['a8']==LADDER and reg['primary']=='p-tuned-64','scope')
    expected_order=[(i,n) for i in range(30) for n in SHAPES]
    for split in SPLITS:
        modes=LADDER+CONTROLS+(DIAGNOSTICS if split=='val' else [])
        for n in modes:
            a=obs(split,n)
            check_nll(a)
            e=error(split,n)
            check(a['method']==n and e['sha256']==a['sha256']==sha(path(n)),('stream',split,n))
            check(e['bytes']==count(n),'cost')
            p=e['projections']
            check([(r[0],r[1]) for r in p]==expected_order,'matrix coverage')
            close(e['ood_mse'],math.fsum(r[3] for r in p)/ROWS,'activation')
            close(e['f_mse'],math.fsum(r[2] for r in p)/N,'weight')
            if n in LADDER or n=='p-tuned-32':
                x=obs(split,n+'.a8')
                check_nll(x)
                check(x['sha256']==a['sha256'],'A8 payload')
    for key in ['early','middle','late',*SHAPES]:
        a=obs('val','only-'+key)
        check_nll(a)
        check(a['sha256']==reg['arms'][BASE]['sha256'] and a['kl']>0,'intervention')
        close(a['ppl']-obs('val','fp32')['ppl'],a['delta_ppl'],'ppl difference')
    geo=load(RESULTS/'geometry.json')
    check(len(geo['layers'])==30 and set(geo['projections'])==set(SHAPES),'geometry')
    for r in geo['layers']+list(geo['projections'].values())+[geo['total']]:
        C=np.array(r['validation_cross'])
        check(np.allclose(C,C.T,atol=1e-8) and np.all(np.diff(r['weight_sse'])>=0),'nested geometry')
        for j,energy in enumerate(r['validation_sse'],1):
            close(C[:j,:j].sum(),energy,'cross terms')
    check(abs(geo['total']['validation_sse'][-1]/ROWS-error('val',BASE)['ood_mse'])<2e-6,'teacher energy')
    check(attribution()==load(RESULTS/'attribution.json'),'attribution')
    pairs={s:paired(s) for s in SPLITS}
    check(pairs==load(RESULTS/'paired.json'),'paired bootstrap')
    check(csv_text()==(RESULTS/'accuracy.csv').read_text(),'ledger')
    check(table(pairs)==(ROOT/'ACCURACY.md').read_text(),'accuracy document')
    check(chart()==(RESULTS/"comparison.svg").read_text(),"figure")
    check(load(RESULTS/'batch.json')['hashes']==load(RESULTS/'batch_san.json')['hashes'],'batch parity')
    check(set(load(RESULTS/'batch.json')['hashes'])==set(LADDER)-{'p-half'},'batch coverage')
    return commit

def main():
    check_inputs()
    wire()
    commit=results()
    for name in subprocess.check_output(['git','ls-files'],text=True,cwd=ROOT).splitlines():
        if name.endswith('.py'):
            tree=ast.parse((ROOT/name).read_text())
            check(not any(isinstance(t,ast.Assert) for t in ast.walk(tree)),name)
        check(not name.endswith(('.safetensors','.bin','.gguf','.npy','.npz','.so')),'binary payload')
    peak=max(row.get('rss_kib',0) for row in map(load,RESULTS.rglob('*.json')) if isinstance(row,dict))
    check(0<peak<2**21 and rss()<2**21,'memory')
    print('Registration',commit)
    print('96 disjoint windows, 210 matrices, 4064 labels per split, 16 packed streams, 6 A8 evaluations')
    print('Teacher energies, exact bytes, validation interventions, intervals and all ledger entries verified')
    print('Recorded peak KiB',peak)

if __name__=='__main__':
    main()
