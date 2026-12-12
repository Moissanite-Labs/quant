"""One calibration pass. Only the existing half-precision scale slots change."""
import sys, ctypes as ct, time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import np, CACHE, RESULTS, ROOT, SHAPES, check, weight, sha, path, writejson, rss
import polar
from rotation import signs
from model import transform
import torch

ROT=ct.CDLL(str(ROOT/'build/batch.so'))

def rotate(x,s,reverse=False):
    return torch.from_numpy(transform(ROT,x.detach().numpy(),s,128,reverse))

class Project(torch.autograd.Function):
    """Reconstruct one matrix at a time, even in the backward pass."""
    @staticmethod
    def forward(ctx,x,step,y,s):
        u=rotate(x,s)
        ctx.save_for_backward(u,step,y)
        ctx.s=s
        return u@(y*step[:,:,None]).flatten(1).T

    @staticmethod
    def backward(ctx,dz):
        u,step,y=ctx.saved_tensors
        dx=rotate(dz@(y*step[:,:,None]).flatten(1),ctx.s,True)
        ds=((dz.T@u).reshape_as(y)*y).sum(-1)
        return dx,ds,None,None

def norm(x,w):
    return x*torch.rsqrt(x.square().mean(1,True)+1e-5)*w

def attend(q,k,v,c,s):
    def rope(x):
        a,b=x.view(len(x),-1,64).chunk(2,-1)
        return torch.cat((a*c-b*s,a*s+b*c),dim=-1).transpose(0,1)
    q=rope(q)
    k=rope(k).repeat_interleave(3,0)
    v=v.view(len(v),3,64).transpose(0,1).repeat_interleave(3,0)
    a=torch.nn.functional.scaled_dot_product_attention(q[None],k[None],v[None],is_causal=True)
    return a[0].transpose(0,1).reshape(len(q[0]),576)

def run(g,small=False):
    check(g in (32,64),'width')
    source=f'p{g}'
    tuned=f'p-small-{g}' if small else f'p-tuned-{g}'
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    ids=torch.from_numpy(np.load(CACHE/'cal.npy').astype('i8'))
    targets=torch.from_numpy(np.load(CACHE/'cal.teacher.npy').reshape(32,128,576))
    emb=torch.from_numpy(weight('model.embed_tokens.weight'))
    inv=100000.**(-torch.arange(32)/32)
    angle=(torch.arange(128)[:,None]*inv)[:,None,:]
    c,s=angle.cos(),angle.sin()
    initial={}
    codes={}
    changes={}
    norms={}
    for l in range(30):
        for name in ['input_layernorm','post_attention_layernorm']:
            norms[l,name]=torch.from_numpy(weight(f'model.layers.{l}.{name}.weight'))
        for n in SHAPES:
            y,scale=polar.read(source,l,n)
            codes[l,n]=torch.from_numpy(y.reshape(*scale.shape,g))
            initial[l,n]=torch.from_numpy(scale/32)
            changes[l,n]=torch.zeros_like(initial[l,n],requires_grad=True)
    last=torch.from_numpy(weight('model.norm.weight'))
    start=time.monotonic()
    losses=[]
    momentum={k:torch.zeros_like(v) for k,v in initial.items()}
    variance={k:torch.zeros_like(v) for k,v in initial.items()}
    for t,j in enumerate(np.random.default_rng(37).permutation(len(ids)),1):
        h=emb[ids[j]]
        for l in range(30):
            def linear(n,x):
                step=initial[l,n]*(1+changes[l,n])
                return Project.apply(x,step,codes[l,n],signs(l,n))
            u=norm(h,norms[l,'input_layernorm'])
            a=attend(linear('q',u),linear('k',u),linear('v',u),c,s)
            h=h+linear('o',a)
            u=norm(h,norms[l,'post_attention_layernorm'])
            g=torch.nn.functional.silu(linear('gate',u))*linear('up',u)
            h=h+linear('down',g)
        student=(norm(h,last)@emb.T).log_softmax(-1)
        teacher=(targets[j]@emb.T).softmax(-1)
        loss=torch.nn.functional.kl_div(student,teacher,reduction='batchmean')
        losses.append(float(loss.detach()))
        loss.backward()
        rate=(.0015 if small else .006)*(.1+.9*(1+np.cos(np.pi*(t-1)/32))*.5)
        with torch.no_grad():
            for key,v in changes.items():
                grad=v.grad
                a=momentum[key].lerp_(grad,.1)
                b=variance[key].mul_(.98).addcmul_(grad,grad,value=.02)
                v.addcdiv_(a/(1-.9**t),(b/(1-.98**t)).sqrt()+1e-8,value=-float(rate))
                v.clamp_(-.12,.12)
                v.grad=None
        del student,teacher,loss
        print(t,round(losses[-1],5),rss(),round(time.monotonic()-start,1),flush=True)
    dest=path(tuned)
    check(not dest.is_symlink(),'destination')
    with dest.open('wb') as f:
        for key,v in changes.items():
            buf,_=polar.read(source,*key,raw=True)
            buf.tofile(f)
            sc=(32*initial[key]*(1+v.detach())).numpy().astype('<f2')
            check(sc.min()>0 and np.isfinite(sc).all(),'stored scale')
            sc.tofile(f)
    writejson(RESULTS/(tuned+'.fit.json'),dict(size=dest.stat().st_size,sha256=sha(dest),rss_kib=rss(),calibration_kl=losses))

if __name__=='__main__':
    run(int(sys.argv[1]),'--small' in sys.argv)
