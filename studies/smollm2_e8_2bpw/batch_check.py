"""Match teacher forcing to batch-one traces on the same calibration prefix."""
import sys,os
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from protocol import load, CACHE, RESULTS, check, weight, np, rss, writejson, LADDER
import a8
from common import ROOT
import ctypes as ct
if '--san' in sys.argv:
    a8.dll=ct.CDLL(str(ROOT/'build/teacher_san.so'))
ids=np.load(CACHE/'cal.npy')[:1]
traces=load(RESULTS/'engine.json')['methods']
e=weight('model.embed_tokens.weight')
hashes={}
for name in LADDER:
    if name in traces:
        obs=a8.evaluate(name,e,ids)
        check(obs['prefix2_sha256']==traces[name]['prefix2_sha256'],('prefix',name))
        hashes[name]=obs['logits_sha256']
        print(name,rss(),flush=True)
if '--san' in sys.argv:
    check(hashes==load(RESULTS/'batch.json')['hashes'],'teacher parity')
writejson(RESULTS/('batch_san.json' if '--san' in sys.argv else 'batch.json'),
          dict(hashes=hashes,rss_kib=rss(),sanitized='--san' in sys.argv))
