"""Single-sequence CPU inference with a sealed prefix and one active tile."""

import numpy as np

from codec import Codec, HEADER
import model
from model import BLOCK, LAYERS


class Joint:
    """PC weights with centred KIVI. Only the comparison harness enables other arms."""

    def __init__(self, network, bias):
        if bias.shape != (LAYERS, 3, 64) or not (np.abs(bias) <= 65504).all():
            raise ValueError("expected 30 pre-RoPE centres")
        self.network = network
        self.bias = list(bias.astype("<f2"))
        self.codec = Codec()
        self.active = np.empty((LAYERS, 2, 3, BLOCK, 64), np.float32)
        self.reset()

    def reset(self):
        self.bias = [b.copy() for b in self.bias]
        self.length = 0
        self.wire = [None] * LAYERS

    def _seal(self, i, k, v, phase):
        tile = self.codec.pack(k, v, phase, self.bias[i], "kivi")
        prefix = self.wire[i]
        if prefix is None:
            return self._bind(i, tile)
        # Keep a single header and two contiguous planes as the prefix grows.
        split = HEADER + (prefix.shape[1] - HEADER) // 2
        middle = HEADER + (tile.shape[1] - HEADER) // 2
        wire = np.concatenate((prefix[:, :split], tile[:, HEADER:middle],
                               prefix[:, split:], tile[:, middle:]), axis=1)
        return self._bind(i, wire)

    def _bind(self, i, wire):
        # After sealing, retain only the FP16 centre already charged in the header.
        self.bias[i] = wire[0, 1:HEADER].view("<f2").reshape(3, 64)
        return wire

    def _step(self, i, q, k, v, phase):
        used = self.length % BLOCK
        keys, values = self.active[i]
        keys[:, used], values[:, used] = k[0, :, 0], v[0, :, 0]
        query = q[0, :, 0]
        scores = np.einsum("hgi,hti->thg", query.reshape(3, 3, 64), keys[:, :used+1])
        rows = values[:, :used+1].transpose(1, 0, 2)
        if self.wire[i] is not None:
            past = self.codec.scores(self.wire[i], self.phase, query).reshape(-1, 3, 3)
            scores = np.concatenate((past, scores))
            rows = np.concatenate((self.codec.values(self.wire[i], self.phase), rows))
        probs = np.exp((scores - scores.max(axis=0)) / 8)
        probs /= probs.sum(axis=0)
        if used + 1 == BLOCK:
            tile_phase = tuple(p[-BLOCK:] for p in self.phase)
            self.wire[i] = self._seal(i, keys[None], values[None], tile_phase)
        return np.einsum("thg,thi->hgi", probs, rows).reshape(1, 9, 1, 64)

    def _prefill(self, i, q, k, v, phase):
        self.wire[i] = self._seal(i, k, v, phase)
        return model.attention(q, k, v, self.codec.unpack(self.wire[i], phase))

    def logits(self, ids):
        """Start with complete tiles, or append one token. Return next-token logits."""
        tokens = np.asarray(ids)
        if (tokens.ndim != 1 or not tokens.size or tokens.dtype.kind not in "iu"
                or tokens.min() < 0 or tokens.max() >= 49152
                or self.length + tokens.size > 8192):
            raise ValueError("expected token IDs in the SmolLM2 context window")
        if tokens.size != 1 and (self.length or tokens.size % BLOCK):
            raise ValueError("prefill complete tiles from reset, then append one token at a time")
        self.phase = model.phases(self.length + tokens.size)
        try:
            h = model.forward(self.network, tokens[None], start=self.length,
                              attend=self._step if tokens.size == 1 else self._prefill)
            self.length += tokens.size
            return self.network.embedding @ h[0, -1]
        except Exception:
            self.reset()
            raise
        finally:
            self.phase = None
