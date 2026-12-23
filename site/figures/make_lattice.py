#!/usr/bin/env python3
"""Draw docs/assets/lattice.svg, the figure at the top of the home page.

The picture is made from real weights. It takes the first 19,456 numbers of
one matrix of Qwen/Qwen2.5-0.5B-Instruct (Apache-2.0), pairs neighbours, and
rounds each pair to the nearest point of the hexagonal lattice A2. A cell is
brighter when more pairs round to it. The dots are the first pairs that fall
in the darker cells, each with a line to the lattice point it moves to.

The weights are not committed. Fetch the slice, then draw:

    python3 site/figures/make_lattice.py --fetch /tmp/slice.bin
    python3 site/figures/make_lattice.py /tmp/slice.bin

Standard library only. Only --fetch uses the network.
"""

import argparse
import collections
import hashlib
import json
import math
import os
import struct
import urllib.request

URL = ("https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/resolve/"
       "main/model.safetensors")
TENSOR = "model.layers.12.mlp.down_proj.weight"
COUNT = 4 * 4864
SHA256 = "34379252dfc236595f04e174daf60d35b28887134492145230ca90cec680f646"

W, H = 1000, 900          # drawing size
CX, CY = 520, 450         # where weight (0, 0) sits
R = 25.0                  # hexagon corner radius
SPREAD = 122.0            # pixels per standard deviation
DOTS = 230


def fetch(path):
    def part(a, b):
        req = urllib.request.Request(URL, headers={"Range": "bytes=%d-%d" % (a, b)})
        return urllib.request.urlopen(req, timeout=60).read()
    n = struct.unpack("<Q", part(0, 7))[0]
    start = json.loads(part(8, 7 + n))[TENSOR]["data_offsets"][0] + 8 + n
    with open(path, "wb") as fh:
        fh.write(part(start, start + COUNT * 2 - 1))


def load(path):
    raw = open(path, "rb").read()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != SHA256:
        raise SystemExit("unexpected slice: SHA-256 %s" % digest)
    # BF16 is the top half of a 32-bit float.
    return [struct.unpack("<f", b"\0\0" + raw[i:i + 2])[0]
            for i in range(0, len(raw), 2)]


def nearest(x, y):
    """Axial coordinates of the pointy-top hexagon that holds (x, y)."""
    q = (math.sqrt(3) / 3 * x - y / 3) / R
    r = (2 / 3 * y) / R
    s = -q - r
    a, b, c = round(q), round(r), round(s)
    da, db, dc = abs(a - q), abs(b - r), abs(c - s)
    if da > db and da > dc:
        a = -b - c
    elif db > dc:
        b = -a - c
    return a, b


def centre(a, b):
    return R * math.sqrt(3) * (a + b / 2), R * 1.5 * b


RAMP = ((0.0, (0x14, 0x17, 0x1b)), (0.35, (0x33, 0x4b, 0x64)),
        (0.7, (0x8d, 0xab, 0xc8)), (1.0, (0xee, 0xf5, 0xfb)))


def mix(t):
    """Dark ground through silicon blue to ice, one hue, darkest for fewest."""
    for (t0, lo), (t1, hi) in zip(RAMP, RAMP[1:]):
        if t <= t1:
            u = (t - t0) / (t1 - t0)
            return "#%02x%02x%02x" % tuple(round(p + (q - p) * u) for p, q in zip(lo, hi))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("slice")
    ap.add_argument("--fetch", action="store_true")
    args = ap.parse_args()
    if args.fetch:
        fetch(args.slice)
        return
    w = load(args.slice)
    sd = math.sqrt(sum(v * v for v in w) / len(w))
    pts = [(w[i] / sd * SPREAD, w[i + 1] / sd * SPREAD) for i in range(0, len(w), 2)]
    count = collections.Counter(nearest(x, y) for x, y in pts)
    top = max(count.values())

    corner = [(R * 0.955 * math.sin(math.pi / 3 * k), R * 0.955 * math.cos(math.pi / 3 * k))
              for k in range(6)]
    step = " ".join("%.1f,%.1f" % p for p in corner)
    out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 %d %d">' % (W, H),
           "<!-- Drawn by site/figures/make_lattice.py from real weights. -->",
           "<style>.p{fill:#f0a35e;transform:var(--m)}.l{stroke:#f0a35e;stroke-width:1.4;stroke-opacity:.75}"
           "@media (prefers-reduced-motion:no-preference){"
           ".p{animation:a 1.5s cubic-bezier(.2,.7,.3,1) .5s both}"
           ".l{animation:b 1.5s ease-out .5s both}}"
           "@keyframes a{from{transform:none}}"
           "@keyframes b{from{stroke-opacity:0}}</style>",
           '<defs><polygon id="h" points="%s"/></defs>' % step]
    shades = collections.defaultdict(list)
    for b in range(-20, 21):
        for a in range(-34, 35):
            x, y = centre(a, b)
            x, y = x + CX, y + CY
            if not (-R < x < W + R and -R < y < H + R):
                continue
            n = count.get((a, b), 0)
            # Square root, so that sparse outer cells stay visible. 24 steps.
            t = round(24 * math.sqrt(n / top)) / 24 if n else 0
            shades[t].append((x, y))
    for t in sorted(shades):
        look = ('fill="%s"' % mix(t) if t
                else 'fill="none" stroke="#2b2824" stroke-width="1"')
        out.append("<g %s>" % look)
        out += ['<use href="#h" x="%.1f" y="%.1f"/>' % p for p in shades[t]]
        out.append("</g>")
    drawn = 0
    for x, y in pts:
        a, b = nearest(x, y)
        u, v = centre(a, b)
        # Dots are drawn where the cells are dark enough to read them.
        if count[(a, b)] > top * 0.17 or not (-CX < x < W - CX and -CY < y < H - CY):
            continue
        out.append('<path class="l" d="M%.1f %.1fL%.1f %.1f"/>'
                   '<circle class="p" cx="%.1f" cy="%.1f" r="3.4" style="--m:translate(%.1fpx,%.1fpx)"/>'
                   % (x + CX, y + CY, u + CX, v + CY, x + CX, y + CY, u - x, v - y))
        drawn += 1
        if drawn == DOTS:
            break
    out.append("</svg>\n")
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "../../docs/assets/lattice.svg")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(out))
    print("%d pairs, %d cells used, fullest cell %d, %d dots, %d bytes"
          % (len(pts), len(count), top, drawn, os.path.getsize(path)))


if __name__ == "__main__":
    main()
