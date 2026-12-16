"""Isolated interventions on the validation split and diagnostic scoring."""
import sys, json, time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import CACHE, RESULTS, SHAPES, np, check, path, sha, weight, writejson, rss
from model import forward,score

BASE='e15zero_r128G'
BANDS=dict(early=range(4),middle=range(4,26),late=range(26,30))
def intervention(key):
    if key in SHAPES:
        return lambda l,n:n==key
    if key in BANDS:
        return lambda l,n:l in BANDS[key]
    if key.startswith('layer'):
        return lambda l,n:l==int(key[5:])
    raise ValueError(key)

def run(methods):
    e=weight('model.embed_tokens.weight')
    ids=np.load(CACHE/'val.npy')
    teacher=np.load(CACHE/'val.teacher.npy')
    ref=json.loads((RESULTS/'val.teacher.json').read_text())
    dest=RESULTS/'validation'
    dest.mkdir(exist_ok=True)
    for key in methods:
        partial=key.startswith('only-')
        method=BASE if partial else key
        select=intervention(key[5:]) if partial else None
        t=time.monotonic()
        h=forward(ids,e,method,select=select)
        obs=score(h,ids,e,teacher)
        obs.update(method=method,delta_ppl=obs['ppl']-ref['ppl'],
                   delta_nll=obs['nll']-ref['nll'],sha256=sha(path(method)),rss_kib=rss())
        writejson(dest/(key+'.json'),obs)
        print(key,obs['ppl'],obs['kl'],rss(),round(time.monotonic()-t,2),flush=True)
if __name__=='__main__':
    run(([BASE]+['only-'+n for n in [*SHAPES,*BANDS]]+
        ['e15zero_r128D','e15zero_r128P','e15zero_d128G'])
        if not sys.argv[1:] else sys.argv[1:])
