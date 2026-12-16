"""Stream row-major CPU tensors into GGUF without importing a tensor framework."""

from __future__ import annotations

import argparse
from array import array
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import gc
import json
import math
from pathlib import Path
import random
import struct
import sys

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from siliquant.codecs._validation import _reject_dup_keys, load_json_strict, require
from siliquant.gguf.hf_export import RopeSlice, matrix_type, prepare
from siliquant.gguf.q4k import Q40, Q4K, _library, _MODES, pack_q8
from siliquant.gguf.reader import read_metadata
from siliquant.gguf.writer import Tensor, Value, _f32, pack, write_gguf

_SIZE = {"F32": 4, "F16": 2, "BF16": 2, "U8": 1}
_BLOCK = {"F32": 1, "F16": 1, "Q8_0": 32, "Q4_0": 32, "Q4_K": 256}
_FILE_TYPE = {"F32": 0, "F16": 1, "Q4_0": 2, "Q8_0": 7, "Q4_K": 14}
_Q4 = {Q4K.kind: Q4K, Q40.kind: Q40}


def unpack_e8y(data: bytes, col_inv_scale: Sequence[float]) -> array:
    """Reconstruct a tile of SQ4_E8Y-PCWSC-v2 weights as FP32, (Q H8) D^-1."""
    width = len(col_inv_scale)
    require(width > 0 and width % 256 == 0 and len(data) > 0 and len(data) % (width // 256 * 144) == 0,
            "E8Y_SHAPE", "expected whole rows of 144-byte superblocks")
    require(all(map(math.isfinite, col_inv_scale)), "E8Y_INV", "nonfinite inverse scale")
    result = array("f")
    for offset in range(0, len(data), 144):
        d, *scales, mask = struct.unpack_from("<f8BI", data, offset)
        require(0 <= d <= float.fromhex("0x1.fffffep127") / 255,
                "E8Y_SCALE", "invalid superblock scale")
        # Preserve the FP32 roundings of the release's step and lattice points.
        steps = [_f32(max(_f32(_f32(d * s) / 255) / 15.5, 1e-12)) if s else 0.0
                 for s in scales]
        for group in range(32):
            start = offset + 16 + group * 4
            n = [v for b in data[start:start + 4] for v in (b & 15, b >> 4)]
            require(sum(n) % 2 == 0, "E8Y_PARITY", "odd nibble sum in E8 group")
            step = steps[group // 4]
            c = (mask >> group) & 1
            z = [_f32((2 * x + c - 16) * step) for x in n]
            for stride in (1, 2, 4):
                for j in range(8):
                    if not j & stride:
                        a, b = z[j], z[j + stride]
                        z[j], z[j + stride] = a + b, a - b
            col = len(result) % width
            result.extend(_f32(x * math.sqrt(0.125)) * col_inv_scale[col + j] for j, x in enumerate(z))
    return result


@dataclass(frozen=True)
class _Slice:
    path: Path
    shape: tuple[int, ...]
    dtype: str
    offset: int

    def read(self, start: int, count: int) -> array | bytes:
        size = _SIZE[self.dtype]
        with self.path.open("rb") as stream:
            stream.seek(self.offset + start * size)
            raw = stream.read(count * size)
        require(len(raw) == count * size, "ST_SHORT", "short safetensors payload")
        if self.dtype == "U8":
            return raw
        if self.dtype == "F16":
            return array("f", (x for x, in struct.iter_unpack("<e", raw)))
        if self.dtype == "BF16":
            widened = bytearray(4 * count)
            widened[2::4], widened[3::4] = raw[::2], raw[1::2]
            raw = widened
        values = array("f")
        values.frombytes(raw)
        if sys.byteorder != "little":
            values.byteswap()
        return values


def _check_shape(shape):
    require(1 <= len(shape) <= 4 and all(type(n) is int and n > 0 for n in shape),
            "GGUF_SHAPE", "expected one to four positive dimensions")
    return tuple(shape)


def _sources(source, output: Path) -> Mapping:
    if isinstance(source, Mapping):
        return source
    root = Path(source)
    paths = sorted(root.glob("model*.safetensors")) if root.is_dir() else [root]
    manifest = root / "siliquant_e8y_manifest.json"
    index = root / "model.safetensors.index.json"
    release = load_json_strict(manifest) if manifest.is_file() else None
    if release is not None:
        require(release.get("format") == "SQ4_E8Y-PCWSC-v2" and
                sorted(release.get("shards", [])) == [p.name for p in paths],
                "E8Y_SHARDS", "incorrect format or incomplete SQ4_E8Y release")
    result = {}
    for path in paths:
        require(path.resolve() != output.resolve(), "ST_PATH", "would overwrite input")
        with path.open("rb") as stream:
            size = int.from_bytes(stream.read(8), "little")
            require(0 < size <= 16 << 20, "ST_HEADER", "invalid safetensors header length")
            header = json.loads(stream.read(size).decode("utf-8"), object_pairs_hook=_reject_dup_keys)
        require(isinstance(header, dict), "ST_HEADER", "expected a safetensors object")
        header.pop("__metadata__", None)
        ranges = []
        for name, spec in header.items():
            require(name not in result, "ST_DUP", f"duplicate tensor {name}")
            require(isinstance(spec, dict) and isinstance(spec.get("dtype"), str)
                    and isinstance(spec.get("shape"), list) and isinstance(spec.get("data_offsets"), list)
                    and len(spec["data_offsets"]) == 2, "ST_HEADER", f"bad tensor descriptor for {name}")
            dtype = spec["dtype"]
            require(dtype in _SIZE, "ST_TYPE", f"unsupported dtype {dtype}")
            shape = _check_shape(spec["shape"])
            lo, hi = spec["data_offsets"]
            require(type(lo) is int and type(hi) is int and hi - lo == math.prod(shape) * _SIZE[dtype],
                    "ST_OFFSET", f"bad byte range for {name}")
            ranges.append((lo, hi))
            result[name] = _Slice(path, shape, dtype, 8 + size + lo)
        cursor = 0
        for lo, hi in sorted(ranges):
            require(lo == cursor, "ST_OFFSET", "gap or overlap in safetensors payload")
            cursor = hi
        require(8 + size + cursor == path.stat().st_size, "ST_SIZE", "bad safetensors file length")
    require(bool(result), "ST_EMPTY", "no tensors found")
    if release is not None:
        count = sum(key.endswith(".weight_e8y") for key in result)
        require(count and count == release.get("quantized_layers"), "E8Y_COUNT", "incorrect E8Y layer count")
    if index.is_file():
        require(load_json_strict(index, allow_symlink=True).get("weight_map") == {k: t.path.name for k, t in result.items()},
                "ST_INDEX", "safetensors shards do not match the index")
    return result


def _shape(obj):
    dims = []
    while isinstance(obj, (list, tuple, array, bytes, bytearray)) and len(dims) <= 4:
        dims.append(len(obj))
        if not len(obj):
            break
        obj = obj[0]
    device = getattr(obj, "device", None)
    require(device is None or str(device) == "cpu", "GGUF_DEVICE", "expected CPU tensors")
    if hasattr(obj, "shape"):
        dims.extend(obj.shape)
    return _check_shape(dims)


def _rows(obj, shape):
    require(len(obj) == shape[0], "GGUF_SHAPE", "ragged tensor")
    if len(shape) == 1:
        yield obj.tolist() if hasattr(obj, "tolist") else obj
    else:
        for child in obj:
            yield from _rows(child, shape[1:])


def _chunks(obj, shape, chunk_rows, packed):
    stride = math.prod(shape[-2:]) if packed else shape[-1]
    width = shape[1] * 256 if packed else shape[-1]
    limit = min(chunk_rows, max(1, (1 << 20) // width)) * stride
    if isinstance(obj, (_Slice, RopeSlice)):
        require((obj.dtype == "U8") == packed, "ST_TYPE", "only packed SQ4_E8Y uses U8")
        total = math.prod(shape)
        for start in range(0, total, limit):
            yield obj.read(start, min(limit, total - start))
        return
    tile = array("B" if packed else "f")
    for row in _rows(obj, shape):
        tile.extend(row)
        if len(tile) == limit:
            yield tile
            tile = array(tile.typecode)
    if tile:
        yield tile


def _vector(obj, width):
    require(_shape(obj) == (width,), "GGUF_VECTOR", f"expected {width} columns")
    return next(_chunks(obj, (width,), 1, False))


def _blocks(obj, width, block):
    require(_shape(obj) in ((width, width), (width // block, block, block)),
            "ST_HESSIAN", f"expected a square Hessian or a stack of {block}-column blocks")
    if not isinstance(obj, _Slice):
        return obj
    require(obj.dtype != "U8", "ST_HESSIAN", "expected floating point Hessian")
    # Fetch only diagonal blocks, even if the calibration shard stores a dense H.
    stride = obj.shape[-1]
    return tuple(tuple(obj.read((i + j) * stride + (i if stride == width else 0), block)
                       for j in range(block)) for i in range(0, width, block))


def _encode(obj, shape, kind, inv, importance, hessian, chunk_rows, capture, key, hf, options):
    packed = inv is not None
    width = shape[1] * 256 if packed else shape[-1]
    if packed:
        inv = _vector(inv, width)
    encoder = None
    calibrated = capture is not None or importance is not None or hessian is not None
    if kind in _Q4 and (kind == "Q4_K" or calibrated or (hf and options["native"])):
        # GGUF writes the directory before consuming the first payload. Defer
        # both the forward pass and Gram allocation until that payload is due.
        if importance is not None:
            importance = _vector(importance, width)
        if hessian is not None:
            hessian = _blocks(hessian, width, _BLOCK[kind])
        if capture is not None:
            hessian = capture.blocks(key, block_size=_BLOCK[kind])
        encoder = _Q4[kind](width, imatrix=importance, hessian=hessian, **options).pack
        del hessian
    elif kind == "Q8_0" and hf and options["native"]:
        encoder = pack_q8
    for tile in _chunks(obj, shape, chunk_rows, packed):
        if packed:
            tile = unpack_e8y(tile, inv)
        yield encoder(tile) if encoder is not None else pack(tile, kind)
    if hf and key.endswith(".mlp.down_proj.weight"):
        gc.collect()


def _metadata(source):
    if source is None or isinstance(source, Mapping):
        return dict(source or {})
    path = Path(source)
    if path.suffix == ".gguf":
        data, types = read_metadata(path)
        return {k: Value(types[k], v) for k, v in data.items()
                if k not in ("general.file_type", "general.quantization_version") and not k.startswith("split.")}
    return {k: Value(v["type"], v["value"]) if isinstance(v, dict) else v
            for k, v in load_json_strict(path).items()}


def _capture(root, tensors, text, ids, random_vocab, limit, seed, native):
    from siliquant.gguf.calibrate import Calibration

    config = load_json_strict(root / "config.json", allow_symlink=True)
    if limit is None:
        limit = min(512, config["max_position_embeddings"])
    require(type(limit) is int and 0 < limit <= config["max_position_embeddings"],
            "HF_LIMIT", "calibration token limit must fit the context")
    if random_vocab:
        rng = random.Random(seed)
        tokens = [rng.randrange(config["vocab_size"]) for _ in range(limit)]
    elif text is not None:
        from siliquant.gguf.bpe import encode_text

        with Path(text).open(encoding="utf-8") as stream:
            tokens = encode_text(root, stream.read(limit * 256), limit)
    else:
        tokens = load_json_strict(Path(ids)) if isinstance(ids, (str, Path)) else ids
        require(isinstance(tokens, list), "HF_IDS", "expected a JSON list of token IDs")
        tokens = tokens[:limit]
    return Calibration(config, tensors, tokens, native=native)


def convert(source, output, *, kind="Q4_K", metadata=None, names=None, imatrix=None,
            hessian=None, ridge=0.15, native=True, chunk_rows=32, hf=False,
            calibration_text=None, calibration_ids=None, random_vocab=False,
            calibration_tokens=None, seed=42, q4k_only=False, embedding_type=None,
            mode="weighted", passes=1):
    """Export CPU arrays, a safetensors file, or a directory of model*.safetensors.

    Names and calibration dictionaries use the original projection name with a
    .weight suffix after unpacking .weight_e8y and its matching .col_inv_scale.
    Set hf=True for a Hugging Face directory, or supply architecture-specific
    tensor order, names and tokenizer metadata explicitly.
    HF Q4_K uses Q4_0 for projections aligned to 32 but not 256 columns.
    Set q4k_only=True to keep those projections in F16.
    """
    require(kind in _BLOCK and type(chunk_rows) is int and chunk_rows > 0,
            "GGUF_OPTIONS", "invalid output type or chunk size")
    require(type(q4k_only) is bool and (not q4k_only or (hf and kind == "Q4_K")),
            "GGUF_OPTIONS", "q4k_only requires HF and Q4_K")
    require(embedding_type is None or (hf and embedding_type in _BLOCK),
            "GGUF_OPTIONS", "embedding_type requires HF and a supported tensor type")
    require(mode in _MODES and type(passes) is int and 0 <= passes <= 2,
            "GGUF_OPTIONS", "invalid quantization mode or pass count")
    require(type(random_vocab) is bool, "GGUF_CALIB", "random_vocab must be boolean")
    online = random_vocab + (calibration_text is not None) + (calibration_ids is not None)
    require(online + (imatrix is not None) + (hessian is not None) <= 1,
            "GGUF_CALIB", "choose one calibration source")
    require(not online or (hf and kind in _Q4),
            "GGUF_CALIB", "online calibration needs HF and Q4_K or Q4_0")
    output = Path(output)
    calibration = imatrix if imatrix is not None else hessian
    # Standalone uncalibrated Q4_0/Q8_0 exports also work without a build.
    if native and hf and kind in ("Q4_0", "Q8_0") and not online and calibration is None:
        try:
            _library()
        except FileNotFoundError:
            native = False
    for option in (metadata, names, calibration, calibration_text, calibration_ids):
        if isinstance(option, (str, Path)):
            require(Path(option).resolve() != output.resolve(), "GGUF_PATH", "would overwrite converter input")
    tensors = _sources(source, output)
    capture = None
    if hf:
        root = Path(source)
        require(root.is_dir() and metadata is None and names is None,
                "HF_SOURCE", "supply a model directory without metadata or names overrides")
        for name in ("config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja",
                     "chat_template.json", "model.safetensors.index.json", "siliquant_e8y_manifest.json"):
            require(output.resolve() != (root / name).resolve(), "GGUF_PATH", "would overwrite HF input")
        metadata, names, ordered = prepare(root, tensors)
        metadata["general.file_type"] = _FILE_TYPE[kind]
        if online:
            block = 256 if q4k_only else 32
            require(any(len(ordered[key].shape) == 2 and ordered[key].shape[-1] % block == 0
                        for key in names if key != "model.embed_tokens.weight"),
                    "GGUF_CALIB", "no compatible Q4 projections")
            capture = _capture(root, tensors, calibration_text, calibration_ids, random_vocab,
                               calibration_tokens, seed, native)
        tensors = ordered
    if isinstance(names, (str, Path)):
        names = load_json_strict(Path(names))
    names = {} if names is None else names
    if isinstance(calibration, (str, Path)) and Path(calibration).suffix == ".json":
        calibration = load_json_strict(Path(calibration))
    calib = {} if calibration is None else _sources(calibration, output)
    require(isinstance(names, Mapping) and all(isinstance(v, str) for v in names.values()),
            "GGUF_NAMES", "expected a map from source to output tensor names")
    specs = []
    used = set()
    options = dict(ridge=ridge, native=native, mode=mode, passes=passes)
    for key, obj in tensors.items():
        if key.endswith(".col_inv_scale"):
            require(key.removesuffix(".col_inv_scale") + ".weight_e8y" in tensors,
                    "E8Y_PAIR", f"orphan inverse scales {key}")
            continue
        shape = out_shape = _shape(obj)
        inv = None
        if key.endswith(".weight_e8y"):
            prefix = key.removesuffix(".weight_e8y")
            inv = tensors.get(prefix + ".col_inv_scale")
            require(inv is not None and len(shape) == 3 and shape[2] == 144,
                    "E8Y_PAIR", f"expected [M, K/256, 144] and inverse scales for {key}")
            out_shape = (shape[0], shape[1] * 256)
            key = prefix + ".weight"
        target = "F32" if len(out_shape) == 1 else kind
        if hf and len(out_shape) == 2:
            target = matrix_type(key, out_shape[-1], kind, q4k_only=q4k_only, embedding_type=embedding_type)
        if out_shape[-1] % _BLOCK[target]:
            require(embedding_type is None or key != "model.embed_tokens.weight",
                    "GGUF_OPTIONS", f"embedding width is incompatible with {embedding_type}")
            target = "F16"
        require(key not in calib or (target in _Q4 and calib[key] is not None),
                "GGUF_CALIB", f"cannot calibrate {key}")
        require(mode != "legacy" or target != "Q4_0", "GGUF_OPTIONS",
                "legacy calibration requires Q4_K, use --q4k-only for HF conversion")
        data = _encode(obj, shape, target, inv, calib.get(key) if imatrix is not None else None,
                       calib.get(key) if hessian is not None else None, chunk_rows,
                       capture, key, hf, options)
        specs.append(Tensor(names.get(key, key), out_shape, target, data))
        used.add(key)
    require(specs and set(names) <= used and set(calib) <= used,
            "GGUF_KEYS", "empty checkpoint or unmatched name or calibration key")
    write_gguf(output, specs, _metadata(metadata))


def main():
    parser = argparse.ArgumentParser(description=convert.__doc__)
    parser.add_argument("source", nargs="?", type=Path)
    parser.add_argument("--hf-dir", type=Path, help="derive names, RoPE layout and tokenizer from this HF directory")
    parser.add_argument("output", type=Path)
    parser.add_argument("--kind", choices=_BLOCK, default="Q4_K")
    parser.add_argument("--q4k-only", action="store_true",
                        help="keep HF matrices with widths indivisible by 256 in F16")
    parser.add_argument("--embedding-type", choices=_BLOCK, help="override the HF token embedding type")
    parser.add_argument("--metadata", type=Path, help="GGUF template or JSON metadata")
    parser.add_argument("--names", type=Path, help="JSON map from source to GGUF tensor names")
    calibration = parser.add_mutually_exclusive_group()
    calibration.add_argument("--imatrix", type=Path, help="safetensors or JSON diagonal importance")
    calibration.add_argument("--hessian", type=Path, help="safetensors or JSON Hessians")
    calibration.add_argument("--calibration-text", type=Path, help="calibrate on a UTF-8 text file")
    calibration.add_argument("--calibration-ids", type=Path, help="calibrate on a JSON array of token IDs")
    calibration.add_argument("--random-vocab", action="store_true", help="calibrate on uniformly sampled token IDs")
    parser.add_argument("--calibration-tokens", type=int, help="maximum tokens in one sequence (default 512 or context)")
    parser.add_argument("--seed", type=int, default=42, help="seed for --random-vocab")
    parser.add_argument("--ridge", type=float, default=0.15)
    parser.add_argument("--mode", choices=_MODES, default="weighted", help="calibrated Q4 fitting method")
    parser.add_argument("--passes", type=int, choices=(0, 1, 2), default=1,
                        help="number of monotone Q4 refinement passes")
    parser.add_argument("--chunk-rows", type=int, default=32)
    parser.add_argument("--python", dest="native", action="store_false", help="use the Python encoder")
    args = vars(parser.parse_intermixed_args())
    root = args.pop("hf_dir")
    if (root is None) == (args["source"] is None):
        parser.error("provide either a positional source or --hf-dir DIR")
    if root is not None:
        args.update(source=root, hf=True)
    convert(**args)


if __name__ == "__main__":
    main()
