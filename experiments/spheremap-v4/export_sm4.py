"""Local, single matrix SM4A exporter. No checkpoint auto-discovery."""
import argparse
import json
import math
import struct
import zlib
from pathlib import Path
import numpy as np
import sphere as sm

HEADER = struct.Struct('<4sBBHIIII')


def encode(p):
    p.validate()
    head = HEADER.pack(b'SM4A', p.bits, p.mixed, 64, *p.shape, p.seed, 0)[:-4]
    body = p.meta.tobytes()+p.data.tobytes()
    return head+struct.pack('<I', zlib.crc32(body, zlib.crc32(head)))+body


def decode(blob):
    sm.require(len(blob) >= HEADER.size, 'short header')
    magic, b, mix, g, n, k, seed, crc = HEADER.unpack_from(blob)
    sm.require(magic == b'SM4A' and b in (2, 3, 4) and mix in (0, 1) and g == 64
               and n and k and k % (128 if mix else 64) == 0, 'invalid header')
    body = memoryview(blob)[HEADER.size:]
    groups = n*k//64
    sm.require(len(body) == (8*b+2)*groups
               and zlib.crc32(body, zlib.crc32(blob[:HEADER.size-4])) == crc, 'length or CRC')
    meta = np.frombuffer(body, '<u2', groups).reshape(n, -1)
    data = np.frombuffer(body, 'u1', offset=2*groups).reshape(n, k//64, 8*b)
    p = sm.Packed(b, seed, bool(mix), meta, data)
    p.validate()
    return p


def projection(path, key, expert=None, rows=256):
    """Read a bounded row prefix of a named floating tensor from a trusted shard."""
    with path.open('rb') as f:
        n, = struct.unpack('<Q', f.read(8))
        sm.require(2 <= n <= 32*1024**2, 'header size')
        header = json.loads(f.read(n))
        sm.require(key in header and key != '__metadata__', 'missing key')
        desc = header[key]
        shape = desc['shape']
        lo, hi = desc['data_offsets']
        dtype = desc['dtype']
        formats = {'BF16': '<u2', 'F16': '<f2', 'F32': '<f4'}
        sm.require(dtype in formats and len(shape) in (2, 3)
                   and all(type(i) is int and i > 0 for i in shape), 'need floating linear weight')
        sm.require((len(shape) == 2 and expert is None) or
                   (len(shape) == 3 and expert is not None and 0 <= expert < shape[0]),
                   'specify an expert only for expert-major 3D arrays')
        size = np.dtype(formats[dtype]).itemsize
        sm.require(type(lo) is int and type(hi) is int and lo >= 0
                   and hi-lo == size*math.prod(shape) and 8+n+hi <= path.stat().st_size,
                   'offsets')
        m, k = shape[-2:]
        take = min(m, rows)
        sm.require(0 < take*k <= 2**24, 'row prefix exceeds fixture budget')
        f.seek(8+n+lo+(expert or 0)*m*k*size)
        data = np.fromfile(f, dtype=formats[dtype], count=take*k).reshape(take, k)
        if dtype == 'BF16':
            return (data.astype('<u4') << 16).view('<f4')
        return data


def main():
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--npy', type=Path)
    group.add_argument('--shard', type=Path)
    parser.add_argument('--key')
    parser.add_argument('--expert', type=int)
    parser.add_argument('--rows', type=int, default=256)
    group.add_argument('--synthetic', nargs=2, type=int, metavar=('ROWS', 'COLS'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--bits', type=int, choices=(2, 3, 4), default=4)
    parser.add_argument('--mixed', action='store_true')
    parser.add_argument('--seed', type=int, default=sm.DEFAULT_SEED)
    args = parser.parse_args()
    if args.shard:
        w = projection(args.shard, args.key, args.expert, args.rows)
    elif args.npy:
        w = np.load(args.npy, mmap_mode='r', allow_pickle=False)
        sm.require(w.size <= 2**24, 'split large matrices into tiles')
    else:
        n, k = args.synthetic
        sm.require(0 < n*k <= 2**24 and min(n, k) > 0, 'fixture size')
        w = np.random.default_rng(41).normal(scale=.02, size=(n, k))
        w[::8, ::109] *= 24
    p = sm.quantize(w, args.bits, seed=args.seed, mixed=args.mixed)
    blob = encode(p)
    x = sm.dequantize(decode(blob))
    with args.out.open('xb') as f:
        f.write(blob)
    print(json.dumps(dict(shape=p.shape, bytes=len(blob), payload_bpw=p.bpw,
                          file_bpw=len(blob)*8/w.size,
                          nmse=np.sum((w-x)**2)/max(1.e-30, np.sum(w.astype(float)**2)))))


if __name__ == '__main__':
    main()
