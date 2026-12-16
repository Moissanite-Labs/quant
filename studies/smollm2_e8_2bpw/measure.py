"""Actual wire bytes, teacher-input error and batched A8 scoring."""
import sys, time, json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import np, check, CACHE, RESULTS, SHAPES, MODEL, original, path, weight, sha, rss, writejson
from rotation import SOURCES, basis
from model import unpack, axes
import polar

N=30*sum(m*k for m,k in SHAPES.values())
ROWS=30*sum(m for m,k in SHAPES.values())
SHARED=4*(49152*576+61*576)
BASE='e15zero_r128G'
def count(method):
    index=value=0
    if method=='fp32':
        code,scale=4*N,0
    elif method=='q2k':
        # 64 bytes of 2-bit codes, 16 scale/min bytes and two FP16 factors.
        blocks=30*sum(m*((k+255)//256) for m,k in SHAPES.values())
        code,scale=64*blocks,20*blocks
    elif method.startswith(('e15','mix')) or method in ('residual','protect'):
        if method.startswith('mix'):
            code=30*((4608-3138)*116+3138*144+(576-390)*308+390*384)
        else:
            code=15*N//64
        scale=4*ROWS
        if method in ('residual','protect'):
            from corrections import count as columns
            index=60*sum(columns(n) for n in SHAPES)
            value=60*sum(columns(n)*m for n,(m,k) in SHAPES.items())
    elif method=='int2ws':
        code,scale=N//4,4*ROWS
    else:
        code=N//4
        scale=60*sum(m*(k//polar.group(method,k)) for m,k in SHAPES.values())
    length=code+scale+index+value
    if method!='fp32':
        check(length==path(method).stat().st_size,(method,'wire bytes'))
    return dict(code_with_signs=code,scale=scale,column_ids=index,column_values=value,header=0,
                linear=length,total=length+SHARED,bpw=length*8/N,shared=SHARED)

def ood(method,split):
    side,b=axes(method)
    rows=[]
    for l in range(30):
        last=None
        for n in SHAPES:
            if last!=SOURCES[n]:
                last=SOURCES[n]
                h=np.load(CACHE/'grams'/f'{split}.{l}.{last}.npy')[:-1]
            err=original(l,n)-basis(unpack(method,l,n),l,n,side,b,True)
            f=float(np.sum(err*err,dtype='f8'))
            a=float(np.sum((err@h)*err,dtype='f8'))
            check(np.isfinite([a,f]).all() and min(a,f)>=0,'energy')
            rows.append([l,n,f,a])
    return dict(f_mse=sum(r[2] for r in rows)/N,ood_mse=sum(r[3] for r in rows)/ROWS,projections=rows)

def eight(method,ids,emb,dest):
    import a8
    obs=a8.evaluate(method,emb,ids)
    obs.update(method=method,sha256=sha(path(method)),rss_kib=rss())
    writejson(dest,obs)
    return obs

if __name__=='__main__':
    mode=sys.argv[1]
    check(mode in ('a8','ood'),'mode')
    dest=RESULTS/('val-'+mode)
    dest.mkdir(exist_ok=True)
    if mode=='a8':
        e=weight('model.embed_tokens.weight')
        ids=np.load(CACHE/'val.npy')
    for name in sys.argv[2:]:
        t=time.monotonic()
        file=dest/(name+'.json')
        if mode=='a8':
            result=eight(name,ids,e,file)
        else:
            result=ood(name,'val')
            result.update(bytes=count(name),sha256=sha(path(name)),rss_kib=rss())
            writejson(file,result)
        print(name,result.get('ppl',result.get('ood_mse')),rss(),round(time.monotonic()-t,1),flush=True)
