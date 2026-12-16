"""Render the accuracy and throughput summaries from their unrounded observations."""
from pathlib import Path
import json
from html import escape

ROOT=Path(__file__).resolve().parent

def chart():
    results=ROOT/'results'
    packed=json.loads((results/'engine_time.json').read_text())['methods']
    buf=['<svg xmlns="http://www.w3.org/2000/svg" width="1140" height="448" viewBox="0 0 1140 448" role="img" aria-labelledby="title desc">',
         '<title id="title">Held-out perplexity and full decoding speed</title>',
         '<desc id="desc">Both tuned models halve E15 perplexity. Both are faster than the E15 median. INT2 WS remains faster.</desc>',
         '<rect width="1140" height="448" fill="#f8fafc"/>']
    ink='#152b3c'
    mid='#526576'
    light='#d8e0e7'
    teal='#006f65'
    blue='#1756a0'
    def text(x,y,t,size=14,color=ink,weight=400,align='start'):
        buf.append(f'<text x="{x}" y="{y}" font-family="DejaVu Sans, sans-serif" font-weight="{weight}" font-size="{size}" text-anchor="{align}" fill="{color}">{escape(str(t))}</text>')
    def line(x1,y1,x2,y2,c=light,w=1):
        buf.append(f'<path d="M{x1:.2f} {y1}L{x2:.2f} {y2}" stroke="{c}" stroke-width="{w}" stroke-linecap="round"/>')
    def point(x,y,c,r=5):
        buf.append(f'<circle cx="{x:.2f}" cy="{y}" r="{r}" fill="{c}"/>')
    text(28,38,'Held-out perplexity',21,ink,700)
    text(28,65,'FP32 activations  /  lower is better',14,mid)
    text(606,38,'Full decode at 8 threads',21,ink,700)
    text(606,65,'A8 tokens/s  /  median and middle 50% of seven trials',14,mid)
    line(570,25,570,420)
    for left,lo,hi,ticks,rows in [
        (28,0,200,[0,40,80,120,160,200],
          [('H128 E15 G','e15zero_r128G'),('Two steps per row','p-half'),('Group 64','p64'),
           ('Group 64 tuned','p-tuned-64'),('Group 32','p32'),('Group 32 tuned','p-small-32'),('FP32','fp32')]),
        (606,80,170,[80,100,120,140,160],
          [('H128 E15 G','e15zero_r128G'),('Q2_K','q2k'),('INT2 WS','int2ws'),
           ('Group 64 tuned','p-tuned-64'),('Group 64','p64'),('Group 32 tuned','p-small-32'),('Group 32','p32')])]:
        def pos(x):
            return left+153+295*(x-lo)/(hi-lo)
        for tick in ticks:
            line(pos(tick),110,pos(tick),389)
            text(pos(tick),99,tick,13,mid,align='middle')
        for i,(label,name) in enumerate(rows):
            y=129+i*41
            c={'p-tuned-64':teal,'p-small-32':blue}.get(name,mid)
            wt=700 if c!=mid else 400
            text(left,y+5,label,14,c,wt)
            if left==28:
                source=results/'eval.teacher.json' if name=='fp32' else results/'test'/(name+'.json')
                val=json.loads(source.read_text())['ppl']
                line(pos(lo),y,pos(val),y,c,3)
            else:
                r=packed[name]['threads']['8']['full']['tokens_per_second']
                val=r['median']
                line(pos(r['q1']),y,pos(r['q3']),y,c,3)
                for v in (r['q1'],r['q3']):
                    line(pos(v),y-5,pos(v),y+5,c,1.5)
            point(pos(val),y,c,5.5)
            text(left+512,y+5,f'{val:.2f}',15,c,wt,'end')
    text(28,423,'32 windows with 127 next-token labels each',13,mid)
    text(606,423,'Each trial times 12 greedy steps after two prefix tokens',13,mid)
    return '\n'.join(buf+['</svg>',''])

if __name__=='__main__':
    (ROOT/'results/comparison.svg').write_text(chart())
