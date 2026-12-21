"""Emit the frozen integer corpus to stdout. Scrambles preserve each block."""

import csv
import hashlib
import json
from pathlib import Path


def generate():
    raw = Path(__file__).with_name("Nile.csv").read_bytes()
    if hashlib.sha256(raw).hexdigest() != "d0452bea38c61e796a4eeb950bf91d20fb5c7f13d5822eadf5990fe54f9c8d07":
        raise ValueError("observations changed")
    flow = [int(row["value"]) for row in csv.DictReader(raw.decode().splitlines())]
    for family in ("tail", "outlier", "rms-proxy", "observed"):
        for seed in (11, 23, 37, 53):
            for trial in range(6):
                key = f"{family}:{seed}:{trial}".encode()
                r = hashlib.shake_256(key).digest(96)
                x = []
                for i in range(16):
                    a, b, c, d, e = r[5*i:5*i+5]
                    sign = 1 if a & 1 else -1
                    if family == "tail":
                        x.append(sign * (256//(1+b)))
                    elif family == "outlier":
                        x.append((r[82+i//4] % 23)-11 + b % 5-2)
                    elif family == "rms-proxy":
                        rank = ((b << 8) + c)*10000//65536
                        lo, hi = next((lo, hi) for edge, lo, hi in (
                            (418, 0, 51), (835, 52, 102), (1658, 103, 204),
                            (10000, 205, 2048)) if rank < edge)
                        x.append(sign * (lo + (((d << 8) + e)*(hi-lo+1)//65536)))
                    else:
                        start = int.from_bytes(r[80:82], "big") % (len(flow)-16)
                        x.append(flow[start+i+1]-flow[start+i])
                if family == "outlier":
                    x[r[80] % 16] = (1 if r[81] & 1 else -1)*(256+r[90])
                order = sorted(range(16), key=lambda i: hashlib.sha256(key+bytes([i])).digest())
                yield [family, seed, trial, x, order]


if __name__ == "__main__":
    for row in generate():
        print(json.dumps(row, separators=(",", ":")))
