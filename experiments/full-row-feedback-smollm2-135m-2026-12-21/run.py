"""Does error feedback across the whole row beat feedback inside each block, at equal bytes?

SmolLM2-135M, all 210 projections rounded in the Q4_0 layout: one signed scale per 32 weights,
codes -2^(b-1) .. 2^(b-1)-1. Embedding, head and norms stay FP32. CPU only. Prints one JSON row.

  run.py --dir WORK SPAN RIDGE BITS NTOK SEQ GRID

  SPAN  fp | rtn | diag (weighted scales, no feedback) | 32 | 256 | full (columns the feedback spans)
  RIDGE added to the diagonal of X'X/n, as a share of the projection's mean diagonal
  NTOK  calibration tokens, a multiple of 512
  SEQ   1: calibrate each layer on the output of the layers already rounded; 0: on the FP32 model
  GRID  h: scales fitted with diag(H) | c: with the conditional variances | m: signed peak, no fit

WORK holds config.json, tokenizer.json, model.safetensors and the texts 84.txt, 11.txt, 1342.txt.
README.md says where they come from. Their SHA-256 are checked before anything is run.
"""
import sys, os, json, math, hashlib, torch, torch.nn.functional as F
from safetensors.torch import load_file
from tokenizers import Tokenizer
if len(sys.argv)!=9 or sys.argv[1]!='--dir': sys.exit(__doc__)
S=os.path.join(sys.argv[2],'')
PINS={'config.json':'1d556eab73b69c7f11f64c557a2f9c6f440bd4c6b89bb2584a6b498c92603843',
'tokenizer.json':'9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c',
'model.safetensors':'80521b40281d6ce74e35c9282c22539e75aa0ac8578892b2a59955ef78d55da1',
'84.txt':'2b97b7f8aad508649481d8dd4f6b54f9b965ddb3ba634e9151c815f537b49e42',
'11.txt':'01b38ea4c710a84bc18d0bd41271a5a1a92b94e97b2812f4dece97d4a694725e',
'1342.txt':'3f6bb9d6f78e0293b56acd4714dd68cb7d6d1d293402031ce9d5a216bcaf9d75'}
for f,h in PINS.items():
    with open(S+f,'rb') as fh:
        if hashlib.file_digest(fh,'sha256').hexdigest()!=h: sys.exit('not the pinned file: '+f)
C=json.load(open(S+'config.json')); D=C['hidden_size']; NH=C['num_attention_heads']; NK=C['num_key_value_heads']; HD=D//NH; NL=C['num_hidden_layers']
T={k:v.float() for k,v in load_file(S+'model.safetensors').items()}; E=T['model.embed_tokens.weight']
tok=Tokenizer.from_file(S+'tokenizer.json')
def ids(f,skip=0):
    t=open(S+f'{f}.txt',encoding='utf-8-sig').read(); a=t.index('*** START'); b=t.index('*** END'); t=t[t.index('\n',a):b]
    return torch.tensor(tok.encode(t,add_special_tokens=False).ids[skip:])
def rms(x,w): return x*torch.rsqrt(x.pow(2).mean(-1,keepdim=True)+C['rms_norm_eps'])*w
L=512; inv=C['rope_theta']**(-torch.arange(0,HD,2).float()/HD); ang=torch.outer(torch.arange(L).float(),inv); cs,sn=ang.cos(),ang.sin()
def rot(x): a,b=x[...,:HD//2],x[...,HD//2:]; return torch.cat([a*cs-b*sn,a*sn+b*cs],-1)
P=['self_attn.q_proj','self_attn.k_proj','self_attn.v_proj','self_attn.o_proj','mlp.gate_proj','mlp.up_proj','mlp.down_proj']
def layer(x,i,W,cap=None):
    p=f'model.layers.{i}.'; B,N,_=x.shape
    def lin(z,n):
        if cap is not None: cap[n]=z.reshape(-1,z.shape[-1])
        return z@W[p+n+'.weight'].T
    z=rms(x,T[p+'input_layernorm.weight'])
    q=rot(lin(z,P[0]).view(B,N,NH,HD).transpose(1,2)); k=rot(lin(z,P[1]).view(B,N,NK,HD).transpose(1,2)); v=lin(z,P[2]).view(B,N,NK,HD).transpose(1,2)
    k=k.repeat_interleave(NH//NK,1); v=v.repeat_interleave(NH//NK,1)
    a=F.scaled_dot_product_attention(q,k,v,is_causal=True).transpose(1,2).reshape(B,N,D)
    x=x+lin(a,P[3]); z=rms(x,T[p+'post_attention_layernorm.weight'])
    return x+lin(F.silu(lin(z,P[4]))*lin(z,P[5]),P[6])
def snap(x,d,lo,hi): return (x/d.clamp(min=1e-30).where(d>=0,d.clamp(max=-1e-30))).round().clamp(lo,hi)*d
def fit(x,w,lo,hi,search):
    """best signed scale per row for a 32-group, weights w (32,); returns (rows,1)"""
    pk=x.gather(1,x.abs().argmax(1,keepdim=True)); best=pk/lo
    if not search: return best
    bl=((snap(x,best,lo,hi)-x)**2*w).sum(1,keepdim=True)
    for s in (1,-1):
        for t in torch.linspace(0.45 if hi>1 else .3,1.1,17):
            d=pk*s*t/lo; q=snap(x,d,lo,hi)/d.where(d!=0,torch.ones_like(d))
            den=(q*q*w).sum(1,keepdim=True); d2=torch.where(den>0,(q*x*w).sum(1,keepdim=True)/den.clamp(min=1e-30),d)
            for c in (d,d2):
                l=((snap(x,c,lo,hi)-x)**2*w).sum(1,keepdim=True); m=l<bl; best=torch.where(m,c,best); bl=torch.where(m,l,bl)
    return best
def quant(W,X,span,ridge,bits,grid):
    lo,hi=-(1<<(bits-1)),(1<<(bits-1))-1; K=W.shape[1]; W=W.clone(); Q=torch.empty_like(W); one=torch.ones(32)
    if span in('rtn','diag'):
        w=(X*X).mean(0); w=w+ridge*w.mean()
        for g in range(0,K,32):
            x=W[:,g:g+32]; Q[:,g:g+32]=snap(x,fit(x,w[g:g+32],lo,hi,span=='diag'),lo,hi)
        return Q
    X=X.double(); H=X.T@X/len(X); H.diagonal().add_(ridge*H.diagonal().mean())
    B=K if span=='full' else int(span)
    for s in range(0,K,B):
        e=min(s+B,K); Hb=H[s:e,s:e]; U=torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(Hb)),upper=True)
        dg=U.diagonal(); w=(Hb.diagonal() if grid=='h' else dg**-2).float(); R=(U/dg[:,None]).float()
        for g in range(s,e,32):
            x=W[:,g:g+32]; d=fit(x,w[g-s:g-s+32],lo,hi,grid!='m'); er=torch.empty_like(x)
            for j in range(32):
                q=snap(x[:,j:j+1],d,lo,hi); Q[:,g+j]=q[:,0]; er[:,j]=x[:,j]-q[:,0]
                if j<31: x[:,j+1:]-=er[:,j:j+1]*R[g-s+j,g-s+j+1:g-s+32]
            if g+32<e: W[:,g+32:e]-=er@R[g-s:g-s+32,g-s+32:]
    return Q
def evals():
    out={}
    for f in('11','1342'):
        t=ids(f)[:16*L].view(16,L); out[f]=t
    return out
def hid(t,W):
    x=E[t]
    for i in range(NL): x=layer(x,i,W)
    return rms(x[:,L//2:-1],T['model.norm.weight'])
def ref(f,t):
    p=S+f'ref_{f}.pt'
    if not os.path.exists(p):
        h=torch.cat([hid(t[b:b+1],T) for b in range(16)]); torch.save(h,p+str(os.getpid())); os.replace(p+str(os.getpid()),p)
    return torch.load(p)
def lp(h): return F.log_softmax(h@E.T,-1)
def main():
    span,ridge,bits,ntok,seq,grid=sys.argv[3:9]; ridge=float(ridge);bits=int(bits);ntok=int(ntok);seq=int(seq)
    torch.set_num_threads(1); W=dict(T); r=dict(variant=' '.join(sys.argv[3:9]),span=span,ridge=ridge,bits=bits,ntok=ntok,seq=seq,grid=grid)
    if span!='fp':
        x=E[ids('84')[:ntok].view(-1,L)]
        for i in range(NL):
            p=f'model.layers.{i}.'
            cap={}; y=layer(x,i,T,cap)      # seq=1: x comes from the already-quantised prefix, weights of this layer FP
            for n in P: W[p+n+'.weight']=quant(T[p+n+'.weight'],cap[n],span,ridge,bits,grid)
            x=layer(x,i,W) if seq else y
    for f,t in evals().items():
        kl=[];nll=[]; R=ref(f,t)
        for b in range(16):
            a=lp(R[b]); q=lp(hid(t[b:b+1],W)[0]) if span!='fp' else a; y=t[b,L//2+1:]
            kl.append(float((a.exp()*(a-q)).sum(-1).mean())); nll.append(float(-q.gather(1,y[:,None]).mean()))
        r[f]=dict(kl=sum(kl)/16,ppl=math.exp(sum(nll)/16),kls=kl)
    print(json.dumps(r),flush=True)
with torch.inference_mode(): main()
