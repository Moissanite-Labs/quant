"""One-thread cache controls. Report medians for matched rows and activations."""
import ctypes as ct
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import engine as e
from engine import cm, np
import polar


def bench():
    libs={key:e.native(key+'.so') for key in ['decode','scalar','gather']}
    for dll in libs.values():
        dll.probe.argtypes=[ct.POINTER(e.Matrix),e.P,e.I,e.P]
        dll.probe.restype=ct.c_uint64
    rng=np.random.default_rng(4192)
    results={}
    for name in ['q','down']:
        m,k=cm.SHAPES[name]
        q=rng.integers(-127,128,k,dtype='i1')
        q=np.pad(q,(0,-k%256))
        jobs={}
        for method,bits in e.BITS.items():
            if bits in (32,64) and method not in ("p64","p32"):
                continue
            if bits in (32,64):
                data,sc=polar.read(method,12,name,raw=True)
                y,scale=polar.read(method,12,name)
                truth=(y.reshape(*scale.shape,-1).astype('f8')*scale[:,:,None]).reshape(m,k)@(q[:k].astype('f8')/32)
                for key in libs:
                    if key=='decode':
                        x=e.transpose(data)
                        st=sc.reshape(m//16,16,-1).transpose(0,2,1).copy()
                    else:
                        x=data.reshape(m//8,8,-1,2,8).transpose(0,2,4,3,1).copy()
                        st=sc.reshape(m//8,8,-1).transpose(0,2,1).copy()
                    jobs[method+'_'+key]=(key,bits,x,st,truth)
            else:
                p,sc,_=cm.projection(method,12,name)
                if bits==2:
                    p=np.column_stack((p,sc.view('u1').reshape(m,4)))
                if bits==15:
                    idx=e.ranks(p,k)
                    raw=(idx[:,:,None]>>np.arange(15,dtype='u4'))&1
                    raw[:,:,8:]=0
                    tiny=np.packbits(raw.reshape(m,-1).astype('u1'),axis=1,bitorder='little')
                    cm.check(np.array_equal(e.ranks(tiny,k),idx&255),'tiny rank')
                    jobs['low8']=('decode',bits,tiny,sc,None)
                jobs[method]=('decode',bits,p,sc,None)
        out=np.empty(m,'f8')
        times={key:[] for key in jobs}
        repeat=120 if name=='q' else 45
        for i in range(10):
            for key in rng.permutation(list(jobs)):
                lib,bits,p,s,truth=jobs[key]
                mat=e.Matrix(m,k,bits,cm.ptr(p),cm.ptr(s))
                t=libs[lib].probe(ct.byref(mat),cm.ptr(q),repeat,cm.ptr(out))
                if truth is not None:
                    e.identical(out,truth,key)
                if i: times[key].append(t)
        ns={key:np.median(v)/(m*k*repeat) for key,v in times.items()}
        results[name]=dict(rows=m,k=k,repeat=repeat,trials_ns=times,median_ns_weight=ns)
        print(name,ns,flush=True)
    cm.writejson(cm.RESULTS/'kernel_profile.json',dict(results=results,rss_kib=cm.rss()))


if __name__=='__main__':
    bench()
