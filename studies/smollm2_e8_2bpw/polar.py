"""A 16-bit shifted E8 dictionary and the groupwise wire format."""
from functools import cache
from itertools import product
from common import np, SHAPES, check, path, projection

@cache
def table():
    # Sorted lexicographically. Include all permutations of nine orbits.
    rows=[]
    for u in product((1,3,5),repeat=8):
        t,f=u.count(3),u.count(5)
        if (f==0 and (t<=4 or t==8)) or (f==1 and t<=1) or (f==2 and t==0):
            a=list(u)
            if sum(a)%4:
                a[-1]*=-1
            rows.append(a)
    v=np.array(rows,'i1')*2
    check(v.shape==(256,8) and np.all(v.sum(axis=1)%8==0),'table parity')
    v.setflags(write=False)
    return v

@cache
def dictionary():
    b=np.arange(256,dtype='u1')
    s=np.unpackbits(b[:,None],axis=1,bitorder='little').astype('i1')
    shift=(s.sum(axis=1,dtype='i1')%2)[:,None]
    s[:,-1]^=shift[:,0]
    v=table()[None,:,:]*(1-2*s[:,None,:])+(2*shift-1)[:,None,:]
    return v.reshape(65536,8)

def group(method,k):
    if method.endswith('row'):
        return k
    if method.endswith('half'):
        return k//2
    return int(method.split('-')[-1].lstrip('psh'))

def size(method,n):
    m,k=SHAPES[n]
    return m*k//4+2*m*(k//group(method,k))

def packets(ids):
    return ids.reshape(len(ids),-1,8).astype('<u2').view('u1').reshape(len(ids),-1,8,2).transpose(0,1,3,2).copy()

def decode(buf,scalar=False):
    m=len(buf)
    if scalar:
        shift=np.arange(4,dtype='u1')*2
        return ((buf.reshape(m,-1,1)>>shift)&3).reshape(m,-1).astype('i1')*2-3
    b=buf.reshape(m,-1,2,8)
    return dictionary()[b[:,:,0].astype('u2')+256*b[:,:,1].astype('u2')].reshape(m,-1)

def read(method,l,n,raw=False):
    m,k=SHAPES[n]
    lengths=[size(method,key) for key in SHAPES]
    with path(method).open('rb') as f:
        f.seek(l*sum(lengths)+sum(lengths[:list(SHAPES).index(n)]))
        buf=np.fromfile(f,'u1',m*k//4).reshape(m,k//4)
        scales=np.fromfile(f,'<f2',m*(k//group(method,k))).reshape(m,-1)
    check(np.isfinite(scales).all() and scales.min()>0,'decoded scales')
    if raw:
        return buf,scales
    return decode(buf,method.startswith('s')),scales.astype('f4')

def weights(method,l,n):
    y,s=read(method,l,n)
    return (y.reshape(*s.shape,-1)*(s[:,:,None]/32)).reshape(y.shape)
