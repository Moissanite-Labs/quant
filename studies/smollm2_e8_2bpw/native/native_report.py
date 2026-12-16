"""Regenerate the native report from raw stage durations and probe timings."""
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from engine import BITS, THREADS, cm, np

DEST=Path(__file__).with_name('RESULTS.md')


def render():
    data=json.loads((cm.RESULTS/'engine_time.json').read_text())
    probes=json.loads((cm.RESULTS/'kernel_profile.json').read_text())['results']
    runs=data['methods']
    rounds=data['measured_trials']
    loads=[r['load'][0] for r in data['rounds']]+[data['load_end'][0]]
    lines=[
        '# Interleaved greedy decode',
        '',
        f"Each cell reports median tokens/s [IQR width] over {rounds} shuffled rounds of "
        f"{data['measured_tokens']} timed tokens, after one warmup round. Linear covers "
        "all 210 projections including input conversion. Full also includes attention, "
        "the tied FP32 vocabulary head, greedy selection and remaining transformer work. "
        f"Sampled one-minute loads spanned {min(loads):.2f} to {max(loads):.2f}. "
        "[Protocol](README.md) · [Raw trials](../results/engine_time.json)",
        '',
        '| Pack | 1T linear | 1T full | 4T linear | 4T full | 8T linear | 8T full |',
        '|---|---:|---:|---:|---:|---:|---:|'
    ]

    def row(values):
        lines.append('| '+' | '.join(map(str,values))+' |')

    def trial(name,t=8):
        return runs[name]['threads'][str(t)]

    def cell(name,t,kind):
        values=trial(name,t)[kind]['tokens_per_second']
        return f"{values['median']:.2f} [{values['iqr']:.2f}]"

    for name in BITS:
        row([name]+[cell(name,t,k) for t in THREADS for k in ('linear','full')])
    lines.extend([
        '',
        '## Where the time went at 8T',
        '',
        'Medians in ms/token. Conversion and dispatch are nested within linear. '
        'Dispatch covers decode, dot, queue traffic, any replays and copying the results. '
        'Head includes greedy selection. Stage medians need not add.',
        '',
        '| Pack | Conversion | Dispatch | Linear | Head | Full |',
        '|---|---:|---:|---:|---:|---:|'
    ])

    def ms(name,stage):
        return trial(name)[stage]['ms_per_token']['median']

    for name in BITS:
        row([name]+[f'{ms(name,k):.4f}' for k in ('activation','dispatch','linear','head','full')])
    base='e15zero_r128G'
    lines.extend([
        '',
        f"The E15 minus INT2 median gap was {ms(base,'linear')-ms('int2ws','linear'):+.4f} "
        f"ms/token in linear work, {ms(base,'activation')-ms('int2ws','activation'):+.4f} "
        f"in conversion and {ms(base,'dispatch')-ms('int2ws','dispatch'):+.4f} in dispatch. "
        "The direct activation timer includes the H128 butterfly and dynamic A8 conversion. "
        "These measurements describe this run. They cannot recover causes of fluctuations "
        "in an earlier run on a shared host.",
        '',
        '## Paired 8T full-step wins',
        '',
        f"Each count compares total full nanoseconds against the corresponding control "
        f"in the same round, out of {rounds}. Strict comparisons exclude ties.",
        '',
        '| Pack | vs E15 | vs INT2 WS | vs Q2_K |',
        '|---|---:|---:|---:|'
    ])
    for name in list(BITS)[3:]:
        times=np.array(trial(name)['ns'])[:,1]
        row([name]+[int((times<np.array(trial(m)['ns'])[:,1]).sum()) for m in list(BITS)[:3]])
    lines.extend([
        '',
        '## Repeated matrix kernels',
        '',
        'Single-thread medians in ns/weight on two shapes, without the team, '
        'activation conversion or vocabulary head. The rank span control intentionally '
        'changes weights and has no accuracy claim. [Raw probes](../results/kernel_profile.json)',
        '',
        '| Pack | 576 × 576 | 576 × 1536 |',
        '|---|---:|---:|'
    ])
    short=probes['q']['median_ns_weight']
    wide=probes['down']['median_ns_weight']
    for method in [base,'low8','int2ws','q2k','p64_gather','p64_scalar','p64_decode',
                   'p32_gather','p32_scalar','p32_decode']:
        row([method,f'{short[method]:.5f}',f'{wide[method]:.5f}'])
    lines.extend([
        '',
        'Shrinking E15 lookup coverage from 250,888 to 2,048 bytes while retaining the '
        f"same unpack reduced median time by {100*(1-short['low8']/short[base]):.1f}% "
        f"and {100*(1-wide['low8']/wide[base]):.1f}% respectively. "
        "The register implementation also removes 15-bit rank extraction and changes "
        "row layout. Relative to its own lossless gather variant the group-64 kernel "
        f"ran {short['p64_gather']/short['p64_decode']:.2f}× and "
        f"{wide['p64_gather']/wide['p64_decode']:.2f}× faster. "
        "These controls implicate decoding and indexed loads. A small address span alone "
        "leaves most of the E15 cost in place. The measurements do not distinguish L1 "
        "from L2 stalls or count coherence misses.",
        ''
    ])
    return '\n'.join(lines)


if __name__=='__main__':
    DEST.write_text(render())
