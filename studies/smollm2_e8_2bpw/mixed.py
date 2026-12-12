"""Byte-matched scalar RTN and full-row feedback controls for E15."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import CACHE, RESULTS, SHAPES, path, np, original, check, writejson, sha, rss
from rotation import SOURCES, basis, gram
from fit import encode, scale_fit, factors
from codec import pack, formats, unpack_codes

def fit():
    keys=['mix15_r128G','mix15_r128P']
    files={key:path(key).open('wb') for key in keys}
    for l in range(30):
        last=None
        for n,(m,k) in SHAPES.items():
            w=basis(original(l,n),l,n,'r',128)
            if last!=SOURCES[n]:
                last=SOURCES[n]
                h=gram(np.load(CACHE/'grams'/f'cal.{l}.{last}.npy')[:-1].astype('f8'),l,n,'r',128)
                h=(h+h.T)/2
                h.flat[::k+1]+=1.e-4
                f=factors(h)
                h=h.astype('f4')
            wh=w@h
            bits=formats('mix15',n)
            rms=np.sqrt((w*w).mean(axis=1,dtype='f8'))
            for key,file in files.items():
                s=(rms*np.where(bits==3,1.22,.50)).astype('f4')[:,None].repeat(2,1)
                y=np.empty((m,k),'i1')
                for b in (3,2):
                    mask=bits==b
                    # A complete tile is required by the vectorized fitter.
                    wp=np.ascontiguousarray(w[mask])
                    pad=(-len(wp))%16
                    wp=np.pad(wp,((0,pad),(0,0)))
                    sp=np.pad(s[mask],((0,pad),(0,0)),mode='edge')
                    yc,_=encode(wp,sp,f if key.endswith('G') else None,b-1)
                    y[mask]=yc[:len(wp)-pad]
                sc=scale_fit(w,y,h,wh,s) if key.endswith('G') else s
                for b in (3,2):
                    mask=bits==b
                    data=pack(b,y[mask],None)
                    check(np.array_equal(y[mask],unpack_codes(b,data,k)),'mix')
                    data.tofile(file)
                    (sc[mask]*32).astype('<f2').tofile(file)
    for key,file in files.items():
        file.close()
        check(path(key).stat().st_size==25505280,'matched bytes')
        writejson(RESULTS/(key+'.fit.json'),dict(size=25505280,sha256=sha(path(key)),rss_kib=rss()))

if __name__=='__main__':
    fit()
