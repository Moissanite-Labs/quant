"""Freeze candidates by content, then make a single complete test traversal per arm."""
import hashlib,json,os,subprocess,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import ROOT, CACHE, MODEL, SHA, RESULTS, check, np, path, weight, sha, rss, writejson
from model import forward, score, capture
from measure import count, eight, ood, BASE

LADDER=[BASE,'p-half','p64','p-tuned-64','p32','p-small-32']
CONTROLS=['mix15_r128P','mix15_r128G','s-rtn-half','s-half','s-rtn-64','s64','s-rtn-32','s32','int2ws','q2k']
DIAGNOSTICS=['e15zero_r128D','e15zero_r128P','e15zero_d128G','protect','residual',
             'p-tuned-32','p-row','p-one-64','p-b64-64','p-cap-64']
LOCK=ROOT/'registration.json'
SCORE_FILES=['common.py','polar.py','codec.py','model.py','measure.py','a8.py','q2.py','protocol.py',
             'rotation.py','lattice.c','e8.h','encode.c','rotate.c','teacher.c',
             'native/planes.h','native/controls.h','native/decode.c']
def load(p):
    return json.loads(p.read_text())

def manifest():
    inputs=load(RESULTS/'inputs.json')
    check(sha(MODEL)==inputs['weights']==SHA,'checkpoint')
    for name,digest in inputs['npy_sha256'].items():
        check(sha(CACHE/(name+'.npy'))==digest,'input')
    arms={}
    for name in LADDER+CONTROLS:
        digest=sha(path(name))
        obs=load(RESULTS/'validation'/(name+'.json'))
        check(obs['sha256']==digest and obs['tokens']==4064,name)
        arms[name]=dict(sha256=digest,bytes=count(name),validation_ppl=obs['ppl'])
        if name in LADDER:
            a8=load(RESULTS/'val-a8'/(name+'.json'))
            check(a8['sha256']==digest and a8['tokens']==4064,name)
            arms[name]['validation_a8']=a8['ppl']
    for i,j in enumerate([0,1,2,4]):
        for ctrl in CONTROLS[2*i:2*i+2]:
            check(arms[ctrl]['bytes']['linear']==arms[LADDER[j]]['bytes']['linear'],'match')
    return dict(arms=arms,fp32=['fp32']+LADDER+CONTROLS,a8=LADDER,
                selection='Minimum validation FP32-activation PPL in the ladder at or below 2.30 bpw.',
                primary=min((k for k in LADDER if arms[k]['bytes']['bpw']<=2.3),key=lambda k:arms[k]['validation_ppl']),
                comparators=[BASE,'q2k','fp32'],statistic='Strictly lower mean NLL per 127-label window. Ties separate. Bootstrap paired windows 10000 draws, seed 812.',
                score_code={n:sha(ROOT/n) for n in SCORE_FILES},inputs=sha(RESULTS/'inputs.json'))

def freeze():
    check(not LOCK.exists() and not (RESULTS/'eval.teacher.json').exists(),'already frozen')
    for name in DIAGNOSTICS:
        check(load(RESULTS/'validation'/(name+'.json'))['sha256']==sha(path(name)),name)
    registration=manifest()
    writejson(LOCK,registration)
    print('Primary',registration['primary'],sha(LOCK))

def git(*args):
    return subprocess.check_output(['git','-C',str(ROOT),*args])

def locked():
    registration=load(LOCK)
    check(registration==manifest(),'protocol drift')
    commit=git('log','-1','--format=%H','--','registration.json').decode().strip()
    for name in SCORE_FILES+['registration.json']:
        check(git('show',commit+':'+name)==(ROOT/name).read_bytes(),('uncommitted',name))
    return registration,commit

def test():
    registration,commit=locked()
    dest=RESULTS/'test'
    dest.mkdir(exist_ok=False)
    check(not (RESULTS/'eval.teacher.json').exists(),'test already opened')
    writejson(dest/'seal.json',dict(registration=sha(LOCK),commit=commit))
    ids=np.load(CACHE/'eval.npy')
    emb=weight('model.embed_tokens.weight')
    _,teacher=capture('eval',ids,emb)
    check(round(teacher['ppl'],5)==37.89682,'reference')
    print('teacher',teacher['ppl'],rss(),flush=True)
    # Run interleaved by arm. A8 and FP32 activations are distinct protocols.
    for name in registration['fp32'][1:]:
        t=time.monotonic()
        arm=registration['arms'][name]
        check(sha(path(name))==arm['sha256'],'changed wire')
        obs=score(forward(ids,emb,name),ids,emb)
        obs.pop('kl')  # KL belongs to validation attribution only.
        obs.update(method=name,sha256=arm['sha256'],rss_kib=rss())
        writejson(dest/(name+'.json'),obs)
        print(name,obs['ppl'],rss(),round(time.monotonic()-t,2),flush=True)
        if name in registration['a8']:
            a8=eight(name,ids,emb,dest/(name+'.a8.json'))
            print(name,'a8',a8['ppl'],rss(),round(time.monotonic()-t,2),flush=True)
        energy=ood(name,'eval')
        energy.update(bytes=count(name),sha256=arm['sha256'],rss_kib=rss())
        writejson(dest/(name+'.ood.json'),energy)
    print('complete',rss())

if __name__=='__main__':
    {'freeze':freeze,'test':test}[sys.argv[1]]()
