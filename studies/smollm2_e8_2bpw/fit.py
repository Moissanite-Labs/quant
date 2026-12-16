"""Fit fixed-rate code streams from calibration statistics only."""
import sys, time, functools, ctypes as ct
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import CACHE, SHAPES, RESULTS, path, ptr, lib, np, check, rss, original, writejson, sha
from rotation import basis, gram, SOURCES
import polar
from codec import pack

@functools.cache
def dll():
    check(lib().init_p(ptr(polar.table()))==1,'LUT')
    return lib()

def factors(h,block=8,conditional=False):
    k=len(h)
    c=h if conditional else np.linalg.cholesky(h)
    idx=np.arange(k//block)
    v=c.reshape(k//block,block,k//block,block)
    diag=v[idx,:,idx,:]
    inv=np.linalg.inv(diag)
    f=np.empty((k//8,k,8),'f4')
    for j in idx:
        sl=slice(j*block,(j+1)*block)
        tile=c[:,sl]@inv[j]
        tile[sl]=0
        f[j*block//8:(j+1)*block//8]=tile.reshape(k,-1,8).transpose(1,0,2)
    return f

def encode(w,s,f,scalar=False,block=8,revisit=None):
    m,k=w.shape
    h=None
    if revisit is not None:
        y,ids,h=revisit
    else:
        y=np.empty_like(w,dtype='i1')
        ids=np.empty((m,k//8),'u2')
    check(w.dtype==s.dtype==np.float32 and s.min()>0 and m==len(s),'types')
    check(dll().encode(m,k,k//s.shape[1],int(scalar),ptr(w),ptr(s),ptr(f) if f is not None else None,
                       block,ptr(y),ptr(ids),ptr(h) if h is not None else None)==1,'encode')
    return y,ids

def scale_fit(w,y,h,wh,initial):
    m,k=w.shape
    n=initial.shape[1]
    g=k//n
    lhs=np.empty((n,n,m),'f4')
    yt=np.ascontiguousarray(y.T,'f4')
    dll().normal(m,k,g,ptr(h),ptr(yt),ptr(lhs))
    lhs=np.ascontiguousarray(lhs.transpose(2,0,1),'f8')
    rhs=(wh*y).reshape(m,n,g).sum(axis=2,dtype='f8')
    # Small proximal term protects near-singular scale directions.
    idx=np.arange(n)
    eps=1e-5*lhs[:,idx,idx].mean(axis=1,keepdims=True)
    lhs[:,idx,idx]+=eps
    opt=np.linalg.solve(lhs,(rhs+eps*initial)[:,:,None])[:,:,0]
    opt=np.clip(opt,initial*.25,initial*2)
    prev=initial.astype('f8')
    delta=np.einsum('ij,ij->i',opt-prev,np.einsum('ijk,ik->ij',lhs,opt+prev)-2*(rhs+eps*prev))
    return np.where((delta<0)[:,None],opt,prev).astype('f4')

def init(w,g,factor):
    rms=np.sqrt(np.mean(w.reshape(len(w),-1,g)**2,axis=-1,dtype='f8'))
    return np.maximum(rms*factor,2.**-28).astype('f4')

def solve(method,w,get):
    m,k=w.shape
    scalar=method[0]=='s'
    g=polar.group(method,k)
    block=64 if 'b64-' in method else 8
    h,wh,f,cond=get(block,'cap-' in method)
    s=init(w,g,.5 if scalar else .26)
    rtn='rtn-' in method
    y,ids=encode(w,s,None if rtn else f,scalar,block)
    if not rtn and 'fixed-' not in method:
        s=scale_fit(w,y,h,wh,s)
        if 'one-' not in method and block==8:
            y,ids=encode(w,s,cond(),scalar,revisit=(y,ids,h))
            s=scale_fit(w,y,h,wh,s)
    buf=pack(2,y,ids) if scalar else polar.packets(ids)
    check(np.array_equal(y,polar.decode(buf,scalar)),'encode roundtrip')
    sc=(s*32).astype('<f2')
    check(np.isfinite(sc).all() and sc.min()>0,'scale range')
    return buf,sc

def fit(methods):
    tmp={key:path(key).with_suffix('.part') for key in methods}
    files={key:file.open('wb') for key,file in tmp.items()}
    records=[]
    start=time.monotonic()
    for l in range(30):
        last=None
        for n,(m,k) in SHAPES.items():
            w=basis(original(l,n),l,n,'r',128)
            if last!=SOURCES[n]:
                last=SOURCES[n]
                g=np.load(CACHE/'grams'/f'cal.{l}.{last}.npy')[:-1].astype('f8')
                base=gram(g,l,n,'r',128)
                base=(base+base.T)*.5
                @functools.cache
                def metric(cap):
                    a=1e-4
                    if cap:
                        from scipy.linalg import eigvalsh
                        lo,hi=[float(eigvalsh(base,subset_by_index=[i,i],check_finite=False)[0]) for i in (0,k-1)]
                        # Cap kappa so FP32 roundoff times kappa is <= 1/64.
                        limit=2**17
                        a=max((hi-limit*lo)/(limit-1),hi*2**-24)
                        records.append(dict(layer=l,source=last,low=lo,high=hi,ridge=a))
                    h=base.copy()
                    h.flat[::k+1]+=a
                    return h
                @functools.cache
                def fact(block,cap,cond=False):
                    return factors(metric(cap),block,cond)
            @functools.cache
            def get(block,cap):
                h=metric(cap).astype('f4')
                return h,w@h,fact(block,cap),lambda:fact(8,cap,True)
            for method,out in files.items():
                data,sc=solve(method,w,get)
                data.tofile(out)
                sc.tofile(out)
        print(l,round(time.monotonic()-start,1),rss(),flush=True)
    for method,file in files.items():
        file.close()
        dest=path(method)
        check(not dest.is_symlink() and tmp[method].stat().st_size==30*sum(polar.size(method,n) for n in SHAPES),'length')
        tmp[method].replace(dest)
        writejson(RESULTS/(method+'.fit.json'),dict(sha256=sha(dest),size=dest.stat().st_size,rss_kib=rss()))
    if records:
        writejson(RESULTS/'condition.json',records)

if __name__=='__main__':
    fit(sys.argv[1:])
