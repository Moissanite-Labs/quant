"""FP32 transformer with streaming weights, full Gram capture and selective interventions."""
import sys, hashlib, time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import (np, CACHE, SHAPES, weight, original, check, rss, sha, writejson,
                    RESULTS, book, projection, path, MODEL, SHA)
from codec import read, settings
from rotation import signs, SOURCES
from common import ptr, ROOT
import ctypes as ct

def unpack(method,layer,n):
    if method in ('protect','residual'):
        from corrections import read as corrected
        return corrected(method,layer,n)
    if method=='q2k':
        from q2 import unpack as decode
        return decode(projection(method,layer,n)[0],SHAPES[n][1])
    if method.startswith(('p','s','h')):
        from polar import weights
        return weights(method,layer,n)
    y,s,c=read(method,layer,n)
    w=y*(s[:,None]/32) if s.ndim==1 else (y.reshape(len(y),2,-1)*(s[:,:,None]/32)).reshape(y.shape)
    if len(c):
        w.flat[c['pos']]=c['value']/32
    return w

def transform(lib,x,s,b,inverse=False):
    out=np.empty(x.shape,'f4')
    x=np.ascontiguousarray(x)
    lib.transform(*x.shape,b,ptr(x),ptr(s),int(inverse),ptr(out))
    return out

def norm(x,w):
    return (x/np.sqrt(np.mean(x*x,axis=1,keepdims=True)+1e-5))*w

def attention(q,k,v,length):
    theta=1/(np.float32(100000.)**(np.arange(0,64,2,dtype='f4')/64))
    theta=np.arange(length,dtype='f4')[:,None]*theta
    c,s=np.cos(theta),np.sin(theta)
    def heads(x,h):
        return x.reshape(-1,length,h,64).transpose(0,2,1,3)
    def rope(x):
        a,b=x[:,:,:,:32],x[:,:,:,32:]
        return np.concatenate([a*c-b*s,b*c+a*s],axis=-1)
    q=rope(heads(q,9))
    k=np.repeat(rope(heads(k,3)),3,axis=1)
    v=np.repeat(heads(v,3),3,axis=1)
    z=q@k.swapaxes(-1,-2)
    z*=0.125
    z+=np.triu(np.full((length,length),-np.inf,'f4'),1)
    z-=z.max(axis=-1,keepdims=True)
    np.exp(z,out=z)
    z/=z.sum(axis=-1,keepdims=True)
    return (z@v).transpose(0,2,1,3).reshape(-1,576)

def gram_file(split,l,n):
    return CACHE/'grams'/f'{split}.{l}.{n}.npy'

def save_gram(x,split,l,n):
    # Last row is the training or held-out mean. No evaluation input is read by the fitter.
    g=x.T@x/len(x)
    g=(g+g.T)*.5
    np.save(gram_file(split,l,n),np.vstack([g,x.mean(axis=0,dtype='f8').astype('f4')]))

def axes(method):
    if method in ('protect','residual'):
        return 'i',0
    if method.startswith(('p','s','h')):
        return 'r',128
    return settings(method)[1:3]

def forward(ids,embedding,method='fp32',capture=None,select=None):
    length=ids.shape[1]
    x=embedding[ids.reshape(-1)]
    side,b=axes(method)
    if side!='i':
        lib=ct.CDLL(str(ROOT/'build/batch.so'))
    def linear(u,n):

        if capture and n in ('q','o','gate','down'):
            save_gram(u,capture,l,n)
        if method=='fp32' or (select is not None and not select(l,n)):
            return u@original(l,n).T
        w=unpack(method,l,n)
        if side!='i':
            u=transform(lib,u,signs(l,n),b)
        z=u@w.T
        return transform(lib,z,signs(l,n,True),b,True) if side=='d' else z
    for l in range(30):
        key=f'model.layers.{l}.'
        h=norm(x,weight(key+'input_layernorm.weight'))
        a=attention(linear(h,'q'),linear(h,'k'),linear(h,'v'),length)
        x+=linear(a,'o')
        h=norm(x,weight(key+'post_attention_layernorm.weight'))
        g=linear(h,'gate')
        with np.errstate(over='ignore'):
            g/=1+np.exp(-g)
        g*=linear(h,'up')
        x+=linear(g,'down')
        check(np.isfinite(x).all(),f'nonfinite state {l}')
    return norm(x,weight('model.norm.weight'))

def score(h,ids,embedding,teacher=None):
    losses=[]
    kl=[]
    for i,row in enumerate(ids):
        sl=slice(i*len(row),(i+1)*len(row))
        logits=h[sl]@embedding.T
        z=logits[:-1]
        z-=z.max(axis=1,keepdims=True)
        true=z[np.arange(len(row)-1),row[1:]].astype('f8')
        if teacher is not None:
            t=(teacher[sl]@embedding.T)[:-1]
            t-=t.max(axis=1,keepdims=True)
            # KL(P||Q) = E_P[t-z] + log Z_q - log Z_p.
            delta=t-z
            np.exp(t,out=t)
            norm_t=t.sum(axis=1,dtype='f8')
            part=(delta*t).sum(axis=1,dtype='f8')/norm_t-np.log(norm_t)
        np.exp(z,out=z)
        lz=np.log(z.sum(axis=1,dtype='f8'))
        losses.append(lz-true)
        if teacher is not None:
            kl.append(part+lz)
    loss=np.array(losses)
    check(np.isfinite(loss).all() and loss.shape==(32,127),'nll')
    return dict(nll=loss.mean(),ppl=np.exp(loss.mean()),tokens=loss.size,
                kl=float(np.mean(kl)) if kl else 0.,
                seq_nll=loss.mean(axis=1).tolist(),token_loss_sha256=hashlib.sha256(loss).hexdigest())

def capture(split,ids,e):
    h=forward(ids,e,capture=split)
    np.save(CACHE/(split+'.teacher.npy'),h)
    digest=hashlib.sha256()
    for file in sorted((CACHE/'grams').glob(split+'.*.npy')):
        digest.update(file.read_bytes())
    row=dict(grams_sha256=digest.hexdigest(),rss_kib=rss())
    if split!='cal':
        row.update(score(h,ids,e))
    else:
        check(row['grams_sha256']=='5f1de4903ba8f7d9d7744a942db829c4b91d7b7f27f8f2ff8a72c62c0ea070fb','calibration drift')
    writejson(RESULTS/(split+'.teacher.json'),row)
    return h,row

if __name__=='__main__':
    check(sha(MODEL)==SHA,'weights')
    (CACHE/'grams').mkdir(exist_ok=True)
    e=weight('model.embed_tokens.weight')
    for split in ['cal','val']:
        start=time.monotonic()
        _,row=capture(split,np.load(CACHE/(split+'.npy')),e)
        print(split,row.get('ppl'),rss(),time.monotonic()-start,flush=True)
