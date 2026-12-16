"""Verify offline assets and construct a fixed validation split without scoring."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import sys

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / 'cache'
RESULTS = ROOT / 'results'
WEIGHTS = '80521b40281d6ce74e35c9282c22539e75aa0ac8578892b2a59955ef78d55da1'
PARQUET = '204929b7ff9d6184953f867dedb860e40aa69c078fc1e54b3baaa8fb28511c4c'
TOKENIZER = '9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c'
PACKS = {
    'e15zero_r128G': 'f7557fcbf9fff7e9afc835bfc525321004a3b261c2c3debda4eddcc95535851e',
    'e15zero_d128G': '9609eeaacf68d4c5b21d1ec2200380114760ed15bdb87df5161f66ffab32c7b4',
    'e15zero_r128D': '98f21180315daf4f2fc11fa708b18058b7bb629eb187a50d843798f2af53e73e',
    'e15zero_r128P': 'c6c18cecd307317b75fb271c81fb47e3853eaf770a8afa9a040e406ccbe2ede6',
    'int2ws': '88b32531c0e70bc49525656e651c4b48b44a45d6e1614211d3a710cd14112b02',
    'q2k': 'ae6771d67d5337c7f6b29149522fdfbf7a391e57dd8756bc8d841deac25d2ad1',
    'mix15_r64L': 'aa216bcfb9d2d42dc81d004cea7a74f358b885abca646ee1fee6239f6a419842',
    'mix15_r64S': 'ae3ca722a9ca219bfeadc611652e52d1a94bdba47e1b7ee41a0be70a7e975ced',
}
NPY = {
    'cal': '2da41610d7ef274e0f8552407bbe3ff43f9b69539a1ab7d2a737e09c0012c5e5',
    'val': 'dcf2879215a60771a1d478ed275461b2a49b1d399b298e742d6268c290159a2e',
    'eval': '4937d9492636bd4acfd79343539537023a42488b344bd276ece72e761671981b',
}
IDS = {
    'cal': '3ad26b10d6cbc5fd34818a16a10a3be0c6c076e013fb9fc5e7378ead0d06f8ac',
    'val': '327bcc47332e4ac00550f212c15091435d5680ff471c8c7cc63ac2ea311c4512',
    'eval': '1d570a1d9282cf0dcdd8729222353ccca7db3cd50389da054d6b780f0870fc97',
}


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def verify_file(path, expected):
    with path.open('rb') as f:
        require(hashlib.file_digest(f, 'sha256').hexdigest() == expected, path.name)


def link(source, digest):
    verify_file(source, digest)
    dest = CACHE / source.name
    if not dest.exists():
        dest.symlink_to(source.resolve(strict=True))
    require(dest.samefile(source), 'cache collision ' + dest.name)


def sha(ids):
    return hashlib.sha256(ids.astype('<u4', copy=False).tobytes()).hexdigest()


def check_windows(splits):
    """Reject overlap across any two windows, including shorter shared spans."""
    seen = set()
    full = {}
    for split, ids in splits.items():
        require(ids.shape == (32, 128) and ids.dtype == '<u4', split)
        require(sha(ids) == IDS[split], 'token digest ' + split)
        full[split] = [sha(row) for row in ids]
        for row in ids:
            spans = {sha(row[j:j+16]) for j in range(113)}
            require(seen.isdisjoint(spans), 'shared 16-token span')
            seen.update(spans)
    require(len(set().union(*full.values())) == 96, 'duplicate 128-token window')
    return full, len(seen)


def prepare(reference, tokenizer, parquet):
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '' and
            os.environ.get('HF_HUB_OFFLINE') == '1', 'offline CPU mode required')
    require(sys.flags.isolated and sys.dont_write_bytecode, 'use -I -B')
    for directory in (CACHE, RESULTS):
        directory.mkdir(exist_ok=True)
    verify_file(tokenizer, TOKENIZER)
    verify_file(parquet, PARQUET)
    for key in ('cal', 'eval'):
        link(reference / (key + '.npy'), NPY[key])
    link(reference / 'model.safetensors', WEIGHTS)
    for key, digest in PACKS.items():
        link(reference / (key + '.bin'), digest)

    with pq.ParquetFile(parquet) as reader:
        rows = reader.read(columns=['text'], use_threads=False)['text'].to_pylist()
    text = '\n\n'.join(rows)
    tok = Tokenizer.from_file(str(tokenizer))
    stream = np.asarray(tok.encode(text, add_special_tokens=False).ids, dtype='<u4')
    require(len(stream) == 268271, 'unexpected tokenization')
    # Even half-strata reproduce calibration. Odd half-strata define validation.
    starts = {key: [(2*j + offset) * len(stream) // 64 for j in range(32)]
              for offset, key in enumerate(('cal', 'val'))}
    ordered = sorted(starts['cal'] + starts['val'])
    require(min(np.diff(ordered)) >= 128 and ordered[-1]+128 <= len(stream),
            'shared or truncated source interval')
    splits = {key: np.stack([stream[i:i+128] for i in offsets])
              for key, offsets in starts.items()}
    require(np.array_equal(splits['cal'], np.load(CACHE / 'cal.npy')), 'calibration offsets')
    # Test IDs enter only the duplicate and integrity checks, never split selection.
    splits['eval'] = np.load(CACHE / 'eval.npy')
    windows, count = check_windows(splits)
    dest = CACHE / 'val.npy'
    if not dest.exists():
        with dest.open('xb') as f:
            np.save(f, splits['val'], allow_pickle=False)
    verify_file(dest, NPY['val'])
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    require(peak < 2**21, 'memory limit')
    info = dict(weights=WEIGHTS, revision='93efa2f097d58c2a74874c7e644dbc9b0cee75a2',
                corpus_revision='b08601e04326c79dfdd32d625aee71d232d685c3',
                tokenizer_sha256=TOKENIZER, validation_parquet_sha256=PARQUET,
                packs=PACKS, token_hashes=IDS, npy_sha256=NPY, window_sha256=windows,
                starts=starts, stream_tokens=len(stream), distinct_16_token_spans=count)
    (RESULTS / 'inputs.json').write_text(json.dumps(info, indent=2, sort_keys=True)+'\n')
    print('Disjoint windows', 96, 'distinct 16-token spans', count, 'RSS KiB', peak)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reference', type=Path, help='directory of pinned inputs and control packs')
    parser.add_argument('tokenizer', type=Path, help='local tokenizer JSON')
    parser.add_argument('parquet', type=Path, help='local validation corpus')
    prepare(**vars(parser.parse_args()))
