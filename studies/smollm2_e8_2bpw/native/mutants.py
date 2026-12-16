"""Compile single-fault C decoders and test them against the same NumPy trace."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from engine import cm, native, constants, read_model, prompt_ids, reference, run, identical

MUTATIONS={
    'signed_input':('_mm512_loadu_ps(s+16*i)','-_mm512_loadu_ps(s+16*i)'),
    'butterfly':('(b[i]-b[i+2])*factor','(b[i]+b[i+2])*factor'),
    'h64_norm':('_mm512_set1_ps(0.125f)','_mm512_set1_ps(0.124f)'),
    'h128_norm':('0.7071067811865475f','0.7021067811865475f'),
    'h128_difference':('(a-b)*norm','(a+b)*norm'),
    'half_tail':('fwht64(y+j,x+j,sign+j)','fwht64(y+j,x+j,sign+(j+64==k?0:j))'),
    'a8_step':('mx/127.0','mx/126.0'),
    'a8_round':('_mm512_cvtpd_epi32','_mm512_cvttpd_epi32'),
    'gate_sign_group':('s ? s+2*D : NULL','s ? s+D : NULL'),
    'rank_half':('(upper,a,b)','(upper,b,a)'),
    'rank_offset':('table+192','table+128'),
    'activation_permutation':('0x1911090118100800','0x1911090118100008'),
    'coset_shift':('_mm512_set1_epi8(3)','_mm512_set1_epi8(2)'),
    'sign_parity':('_mm512_xor_si512(a,signs)','_mm512_xor_si512(b,signs)'),
    'flipped_sign_bit':('_mm512_set1_epi8(1)),7','_mm512_set1_epi8(1)),6'),
    'magnitude_six':('(2-j)&31','(3-j)&31'),
    'magnitude_ten':('(3-j)&31','(2-j)&31'),
    'signed_plane':('(4-j)&31','(5-j)&31'),
    'ternary_sign':('z,0xae','z,0xea'),
    'broadcast':('qt+i*g+t+4*j','qt+i*g+t+4*(7-j)'),
    'activation_bias':('bias[i]+=16*q','bias[i]+=15*q'),
    'half_scale':('(s+16))','(s+8))'),
    'adjacent_rows':('extracti64x4_epi64(total,1)','extracti64x4_epi64(total,0)'),
    'last_output_scale':('y1,_mm512_set1_pd(0x1p-5)','y1,_mm512_set1_pd(0x1p-6)'),
    'grouped_attention':('int off=(h/3)*HD','int off=(h%3)*HD'),
    'rotary':('a*c-b*s','a*c+b*s'),
    'head_row':('job->table+(i+r)*D','job->table+(i+(r^1))*D'),
    'lost_publication':('int unclaimed=0;','int unclaimed=1;'),
}


def sources():
    source=(HERE/'decode.c').read_text().replace('#include "planes.h"',(HERE/'planes.h').read_text())
    for label,(old,new) in MUTATIONS.items():
        cm.check(source.count(old)==1,(label,source.count(old)))
        yield label,source.replace(old,new)


def build():
    libs={}
    for i,(label,source) in enumerate(sources()):
        path=cm.ROOT/'build'/f'mutation{i}.c'
        if not path.exists() or path.read_text()!=source:
            path.write_text(source)
        libs[label]=path.with_suffix('.so')
    subprocess.run(['make','-s',*(str(Path('..')/'build'/x.name) for x in libs.values())],
                   cwd=HERE,check=True)
    return libs


def experiment():
    libs=build()
    method='p64'
    shared=constants()
    dll=native()
    model=read_model(dll,method,shared)
    prompt=prompt_ids()
    expected=reference(method,model,prompt,len(prompt))
    killed={}
    for nth in (1,8):
        actual,_,_=run(dll,model,prompt,nth,len(prompt),True)
        for key in expected:
            identical(actual[key],expected[key],key)
        for label,path in libs.items():
            mutant=native(path.name)
            try:
                actual,_,_=run(mutant,model,prompt,nth,len(prompt),True)
            except ValueError as exc:
                if label!='lost_publication' or exc.args!=(('native error',nth),):
                    raise
                outcome='rejected unowned tile'
            else:
                for key in expected:
                    try:
                        identical(actual[key],expected[key],key)
                    except ArithmeticError:
                        outcome=key
                        break
                else:
                    raise ValueError(('survived',label,nth))
            killed.setdefault(label,{})[str(nth)]=outcome
    cm.check(len(killed)==len(libs)>=20,'mutant count')
    return dict(method=method,sha256=cm.sha(cm.path(method)),steps=len(prompt),
                threads=[1,8],killed=killed,total=len(libs))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--record',action='store_true')
    args=parser.parse_args()
    report=experiment()
    path=cm.RESULTS/'engine_mutants.json'
    if args.record:
        cm.writejson(path,report)
    cm.check(json.loads(path.read_text())==report,'mutant reproducibility')
    print('Native mutants killed',report['total'],'at 1T and 8T',cm.sha(path))
