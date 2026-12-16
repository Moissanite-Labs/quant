"""Residual columns selected by conditional activation error on calibration."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import shutil
from common import CACHE, RESULTS, SHAPES, np, path, check, original, writejson, sha, rss
from rotation import basis, SOURCES
from model import unpack

BASE='e15zero_r128G'
def count(n):
    return round(SHAPES[n][1]/100)

def size(n):
    return 2*count(n)*(SHAPES[n][0]+1)

def read(method,l,n):
    m,k=SHAPES[n]
    a=count(n)
    lengths=[size(key) for key in SHAPES]
    with path(method).open('rb') as f:
        f.seek(path(BASE).stat().st_size+l*sum(lengths)+sum(lengths[:list(SHAPES).index(n)]))
        j=np.fromfile(f,'<u2',a)
        values=np.fromfile(f,'<f2',m*a).reshape(m,a).astype('f4')
    check(len(np.unique(j))==a and j.max()<k and np.isfinite(values).all(),'correction')
    w=basis(unpack(BASE,l,n),l,n,'r',128,True)
    if method=='residual':
        w[:,j]+=values
    else:
        w[:,j]=values
    return w

def fit():
    methods=['residual','protect']
    for method in methods:
        check(not path(method).is_symlink(),'linked output')
        shutil.copyfile(path(BASE),path(method))
    files={key:path(key).open('ab') for key in methods}
    for l in range(30):
        for n in SHAPES:
            h=np.load(CACHE/'grams'/f'cal.{l}.{SOURCES[n]}.npy')[:-1].copy()
            h.flat[::len(h)+1]+=1e-4
            w=original(l,n)
            err=w-basis(unpack(BASE,l,n),l,n,'r',128,True)
            eh=err@h
            # Exact one-column improvement ||(E H)_j||^2 / H_jj.
            pick=np.argsort(-np.sum(eh**2,axis=0)/np.diag(h))[:count(n)]
            adj=np.linalg.solve(h[np.ix_(pick,pick)].astype('f8'),eh[:,pick].T).T
            # Also keep the most energetic columns in the original basis.
            keep=np.argsort(-np.sum(w*w,axis=0)*np.diag(h))[:count(n)]
            for key,j,v in [('residual',pick,adj),('protect',keep,w[:,keep])]:
                j.astype('<u2').tofile(files[key])
                v.astype('<f2').tofile(files[key])
    for method,f in files.items():
        f.close()
        dest=path(method)
        check(dest.stat().st_size==path(BASE).stat().st_size+30*sum(size(n) for n in SHAPES),'residual length')
        writejson(RESULTS/(method+'.fit.json'),dict(sha256=sha(dest),size=dest.stat().st_size,rss_kib=rss()))

if __name__=='__main__':
    fit()
