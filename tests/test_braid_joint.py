"""Offline tests. The rational and native fixtures require no Python packages."""

import ctypes as ct
from fractions import Fraction as Q
import importlib.util
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from siliquant.braid.exact_oracles import householder3, whitening_error_squared, z2_extrema

HAS_NUMPY = importlib.util.find_spec("numpy") is not None
if HAS_NUMPY:
    import numpy as np
    from siliquant.braid import kv


class NativeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        path = Path(tmp.name) / "kernels.so"
        src = ROOT / "siliquant/braid"
        subprocess.run(["cc", "-std=c11", "-O3", "-Wall", "-Wextra", "-Werror", "-pedantic",
                        "-ffp-contract=off", "-fPIC", "-shared", src / "zolotarev_white.c",
                        src / "gt_thorp192.c", src / "q3.c", "-lm", "-o", path], check=True)
        cls.lib = ct.CDLL(str(path))
        ptr, size, integer, real = ct.c_void_p, ct.c_size_t, ct.c_int, ct.c_double
        cls.lib.sq_white.argtypes = [integer, ptr, real, real, integer, integer, ptr, ptr]
        cls.lib.braid_f64.argtypes = [ptr, size, integer, integer, integer]
        cls.lib.braid_encode.argtypes = cls.lib.braid_decode.argtypes = [ptr, ptr, size, integer]

    def test_rational_extrema(self):
        h = (ct.c_double * 9)(1/16, 0, 0, 0, 1/4, 0, 0, 0, 1)
        z = (ct.c_double * 9)()
        self.assertEqual(self.lib.sq_white(3, h, 1/16, 1, 2, 1, z, None), 0)
        for i, expected in enumerate(z2_extrema()):
            self.assertAlmostEqual(z[4*i] * 2**(i-2), float(expected), places=14)

    def test_exact_spd_residual(self):
        h = ((Q(5, 8), Q(-3, 8)), (Q(-3, 8), Q(5, 8)))
        self.assertEqual(whitening_error_squared(h, ((1.5, .5), (.5, 1.5))), Q(0))
        for invalid in ((), ((1,),), ((1, 0), (1, 1)), ((1, 2), (2, 1)), ((-1, 0), (0, -1))):
            with self.assertRaises(ValueError):
                whitening_error_squared(h, invalid)
        matrix = ct.c_double * 4
        buf, z, y = matrix(*(h[0] + h[1])), matrix(), matrix()
        for degree in (4, 6, 8, 10):
            self.assertEqual(self.lib.sq_white(2, buf, .25, 1, degree, 2, z, y), 0)
            self.assertLess(whitening_error_squared(h, [z[:2], z[2:]]), Q(1, 10**12))
            self.assertEqual(y[1], y[2])
            self.assertAlmostEqual(y[1], -.25, places=6)
            self.assertAlmostEqual(y[0], .75, places=6)
        for bounds in ((0, 1), (2, 1), (.25, float("nan"))):
            self.assertNotEqual(self.lib.sq_white(2, buf, *bounds, 10, 2, z, y), 0)
        buf[2] += 1
        self.assertNotEqual(self.lib.sq_white(2, buf, .25, 1, 10, 2, z, y), 0)

    def test_rank_one_whitening(self):
        # The normalized all-ones vector spans the entire shifted eigenspace.
        for n in (64, 192, 256):
            kappa = 73089
            matrix = ct.c_double * (n*n)
            h = matrix(*[(kappa-1)/n + (i % (n+1) == 0) for i in range(n*n)])
            z, y = matrix(), matrix()
            self.assertEqual(self.lib.sq_white(n, h, 1, kappa, 10, 2, z, y), 0)
            for actual, eigen in ((z, kappa**-.5), (y, kappa**.5)):
                shift = (eigen-1)/n
                squared = sum((a - (i % (n+1) == 0) - shift)**2 for i, a in enumerate(actual))
                self.assertLess(squared / (n-1+eigen**2), 1e-6)

    def test_kronecker_factor(self):
        h = householder3()
        self.assertEqual(max(abs(x) for row in h for x in row), Q(2, 3))
        for i in range(3):
            x = (ct.c_double * 192)()
            x[64*i] = 8
            self.assertEqual(self.lib.braid_f64(x, 1, 1, 0, 0), 0)
            for j, value in enumerate(x):
                self.assertAlmostEqual(value, float(h[i][j//64]), places=15)

    def test_three_bit_wire(self):
        self.lib.braid_pack3.argtypes = self.lib.braid_unpack3.argtypes = [
            ct.c_size_t, ct.c_void_p, ct.c_void_p]
        x = (ct.c_float * 32)(*list(range(-4, 4))*4)
        wire = (ct.c_ubyte * 14)()
        self.assertEqual(self.lib.braid_pack3(1, x, wire), 0)
        self.assertEqual(bytes(wire), bytes.fromhex("003c" + "88c6fa"*4))
        y = type(x)()
        self.assertEqual(self.lib.braid_unpack3(1, wire, y), 0)
        self.assertEqual(bytes(x), bytes(y))

    def test_wire_geometry(self):
        # Each token spans all four codes. Each non-anchor channel is constant.
        x = (ct.c_float * (64*192))(*([-127, -43, 43, 127] * (64*48)))
        wire = (ct.c_ubyte * (3*1200))()
        for channel in (0, 1):
            self.assertEqual(self.lib.braid_encode(x, wire, 1, channel), 0)
            self.assertEqual(bytes(wire[:8]), struct.pack("<ff", 1, 1))
            self.assertEqual(wire[8:12], [1, 85, 171, 255])
            self.assertEqual(wire[192:1200], [0 if channel else 0xe4] * 1008)
            out = type(x)()
            self.assertEqual(self.lib.braid_decode(wire, out, 1, channel), 0)
            self.assertLess(max(abs(a-b) for a, b in zip(x, out)), 1)
            wire[8] = 0
            self.assertNotEqual(self.lib.braid_decode(wire, out, 1, channel), 0)


@unittest.skipUnless(HAS_NUMPY, "optional NumPy integration")
class ArrayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.work = Path(tmp.name)
        cls.codec = kv.Codec(cls.work)

    def test_q3_blocks(self):
        from siliquant.braid.q3 import Q3

        codec = Q3(self.work)
        x = np.tile(np.arange(-4, 4, dtype=np.float32), (3, 8))
        x[0] = 0
        x[1] *= -.25
        data = codec.pack(x)
        self.assertEqual(len(data)*8 / x.size, 3.5)
        np.testing.assert_array_equal(codec.unpack(data, x.shape), x)
        for malformed in (data[:-1], struct.pack("<e", np.inf) + data[2:]):
            with self.assertRaises(ValueError):
                codec.unpack(malformed, x.shape)
        with self.assertRaises(ValueError):
            codec.pack(x[:, :-1])
        x[1, 0] = np.nan
        with self.assertRaises(ValueError):
            codec.pack(x)

    def test_whitening(self):
        from siliquant.braid.whitening import Whitening

        white = Whitening(self.work, lapack=False)
        rng = np.random.default_rng(39)
        for n in (32, 64, 192, 256):
            q, _ = np.linalg.qr(rng.standard_normal((n, n)))
            spectrum = np.geomspace(1, 73089, n)
            h = (q * spectrum) @ q.T
            inv, root = white.roots((h + h.T) / 2)
            for actual, values in ((inv, 1/np.sqrt(spectrum)), (root, np.sqrt(spectrum))):
                expected = (q * values) @ q.T
                self.assertLess(np.linalg.norm(actual - expected) / np.linalg.norm(expected), 1e-3)
                np.testing.assert_array_equal(actual, actual.T)

    def test_polar_express_narrow_spectrum(self):
        from siliquant.braid.whitening import _prefixes

        coeff, hits = _prefixes(np.array([.99999, 1.]), "PE")
        self.assertEqual(hits[1e-6], 1)
        a, b, c = coeff[0]
        for squared in (.99999, 1.):
            self.assertLess(abs(squared**.5 * (a + squared * (b + c*squared)) - 1), 1e-6)

    def test_orthogonality(self):
        for dtype, tol in ((np.float32, 1e-6), (np.float64, 1e-14)):
            eye = np.eye(192, dtype=dtype)
            outputs = []
            for method in ("hadamard", "gt_fwht", "thorp1", "thorp2"):
                u = eye.copy()
                self.codec.transform(u, method)
                a = u.astype(np.float64)
                self.assertLess(abs(a.T @ a - eye).max(), tol)
                for previous in outputs:
                    self.assertFalse(np.array_equal(a, previous))
                outputs.append(a)
                self.codec.transform(u, method, inverse=True)
                self.assertLess(abs(u - eye).max(), tol)

    def setUp(self):
        rng = np.random.default_rng(817)
        angles = rng.standard_normal((960, 32), dtype=np.float32)
        self.phase = np.cos(angles), np.sin(angles)
        self.bias = rng.integers(-8, 9, size=(3, 64)).astype(np.float32)
        self.rms = np.array([.25, 1., 4.], np.float32)
        self.k, self.v = rng.standard_normal((2, 2, 3, 960, 64), dtype=np.float32)

    def test_all_sealed_methods(self):
        anchors = None
        for method in kv.METHODS:
            with self.subTest(method=method):
                args = self.k, self.v, self.phase, self.bias, self.rms, method
                wire = self.codec.pack(*args)
                self.assertEqual(wire.shape, (2, 2, 3 * 15 * 1212))
                self.assertEqual(8 * wire.nbytes / (self.k.size + self.v.size), 2.3671875)
                tail = wire[:, 0, 3*15*1200:]
                if method != "kivi":
                    self.assertEqual(tail[0, 1:385].tobytes(), self.bias.astype("<f2").tobytes())
                if method.startswith("balanced"):
                    self.assertEqual(tail[0, 385:391].tobytes(), self.rms.astype("<f2").tobytes())
                out = self.codec.unpack(wire.copy(), self.phase)
                for actual, expected in zip(out, self.codec.roundtrip(*args), strict=True):
                    np.testing.assert_array_equal(actual, expected)
                    self.assertTrue(np.isfinite(actual).all())
                current = np.stack(out)[:, :, :, ::64]
                if anchors is None:
                    anchors = current
                np.testing.assert_array_equal(current, anchors)

    def test_rotated_bias_and_rms(self):
        a, b = np.split(self.bias[:, None], 2, axis=-1)
        c, s = self.phase
        offset = np.concatenate((a*c - b*s, b*c + a*s), axis=-1)
        full = np.broadcast_to(offset, self.k.shape)
        live = np.arange(960) % 64 != 0
        for method in ("centered_kivi", "hadamard", "balanced1"):
            kh, _ = self.codec.roundtrip(full, self.v, self.phase, self.bias, self.rms, method)
            np.testing.assert_array_equal(kh[:, :, live], full[:, :, live])
        # Scaling a head and its RMS by the same power of two must cancel
        # upstream of quantization. The decoded K must scale back identically.
        scale = self.rms[None, :, None, None]
        base, v = self.codec.roundtrip(self.k, self.v, self.phase, self.bias*0, None, "thorp2")
        kh, vh = self.codec.roundtrip(self.k*scale, self.v, self.phase, self.bias*0,
                                      self.rms, "balanced2")
        np.testing.assert_array_equal(kh, base*scale)
        np.testing.assert_array_equal(vh, v)

    def test_reject_invalid_streams(self):
        args = self.phase, self.bias, self.rms, "balanced1"
        with self.assertRaises(ValueError):
            self.codec.pack(self.k[:, :, :640], self.v[:, :, :640], *args)
        with self.assertRaises(ValueError):
            self.codec.pack(self.k, self.v, self.phase, self.bias, self.rms*0, "balanced2")
        wire = self.codec.pack(self.k, self.v, *args)
        with self.assertRaises(ValueError):
            self.codec.unpack(wire[..., :-1].copy(), self.phase)
        for index in ((0, 0, -1), (0, 1, -1), (1, 0, 3*15*1200)):
            damaged = wire.copy()
            damaged[index] = 255
            with self.assertRaises(ValueError):
                self.codec.unpack(damaged, self.phase)


@unittest.skipUnless(HAS_NUMPY, "optional NumPy integration")
class JointTests(unittest.TestCase):
    def test_compact_stage_is_independent(self):
        from unittest.mock import patch
        from harness import bench_braid_joint as driver
        from siliquant.braid import whitening

        with (tempfile.TemporaryDirectory() as tmp,
              patch.object(sys, "argv", ["bench", tmp, "--stage", "compact", "--reuse"]),
              patch.object(driver, "inputs", return_value=("hf", None, None)),
              patch.object(driver, "exports", return_value=({"pc1": "model"}, {}, {})),
              patch.object(driver, "Q3"),
              patch.object(driver, "pack_compact") as packer,
              patch.object(driver, "evaluate", return_value={}) as evaluate,
              patch.object(whitening, "benchmark") as benchmark,
              patch("builtins.print")):
            packer.side_effect = lambda hf, src, dst, codec: dst.write_bytes(b"fixture")
            driver.main()
            self.assertEqual(set(evaluate.call_args.args[1]), {"fp", "compact"})
            self.assertTrue((Path(tmp) / "compact.json").exists())
            benchmark.assert_not_called()

    def test_strict_matched_gates(self):
        from siliquant.braid.joint import comparisons

        def row(w, method, ppl, kl):
            return dict(weights=w, bias="fp", cache=method, ppl=ppl, kl=kl,
                        eta=1.25, bpw=5.45, bpe=2.3671875)

        rows = [row("rtn", "kivi", 20, .4), row("pc1", "centered_kivi", 17, .2),
                row("pc1", "hadamard", 16, .3), row("pc1", "thorp1", 16, .1)]
        self.assertEqual(comparisons(rows)["thorp_wins"], [])
        rows[-1].update(ppl=15, eta=1.26)
        result = comparisons(rows)
        self.assertEqual(result["thorp_wins"], ["pc1/fp/thorp1"])
        self.assertEqual(result["destructive"], result["thorp_wins"])
        rows[-1].update(bpe=2.37)
        self.assertEqual(comparisons(rows)["thorp_wins"], [])
        rows[0].update(bpw=4.9)
        self.assertEqual(comparisons(rows)["joint_wins"], [])

    def test_compact_layout(self):
        from siliquant.braid import compact

        stride = sum(compact._size(kind, shape) for _, kind, shape in compact._LAYER)
        payload = 30*stride + compact._size("Q3", compact._EMBED) + 4*576
        self.assertEqual(payload, 64_366_848)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "invalid"
            for raw in (b"", b"SQB1", struct.pack("<4sIII", b"SQB1", 2, 2, 2)):
                path.write_bytes(raw)
                with self.assertRaises(ValueError):
                    compact.Compact(path, None)

    @unittest.skipUnless((ROOT / "build/libsqgguf.so").is_file(), "requires make gguf")
    def test_compact_hybrid(self):
        from unittest.mock import patch
        from siliquant.braid import compact
        from siliquant.braid.q3 import Q3
        from siliquant.gguf import Q4K, Tensor, dequantize, pack, write_gguf

        layout = (("attn_q", "Q4_0", (64, 32)), ("ffn_gate", "Q3", (2, 32)),
                  ("ffn_down", "Q4_K", (1, 256)), ("ffn_norm", "f32", (576,)))
        with (tempfile.TemporaryDirectory() as tmp,
              patch.multiple(compact, _LAYER=layout, _EMBED=(2, 32), LAYERS=1),
              patch.object(compact, "Checkpoint") as source):
            root = Path(tmp)
            codec = Q3(root)
            original, packed = root / "mixed.gguf", root / "compact"
            grid = np.tile(np.arange(-4, 4, dtype=np.float32), (2, 4))
            source.return_value.embedding = grid
            source.return_value.layer.return_value = {"ffn_gate": -grid}
            for key in compact._METADATA:
                (root / key).write_bytes(b"{}")
            norm = np.arange(576, dtype="<f4")
            q = pack(range(2048), "Q4_0")
            down = Q4K(256).pack(range(256))
            write_gguf(original, [
                Tensor("output_norm.weight", norm.shape, "F32", norm.tobytes()),
                Tensor("blk.0.attn_q.weight", (64, 32), "Q4_0", q),
                Tensor("blk.0.ffn_gate.weight", grid.shape, "Q4_0", bytes(36)),
                Tensor("blk.0.ffn_down.weight", (1, 256), "Q4_K", down),
                Tensor("blk.0.ffn_norm.weight", norm.shape, "F32", (-norm).tobytes()),
            ], {"general.architecture": "llama"})
            compact.pack_compact(root, original, packed, codec)
            original.unlink()
            model = compact.Compact(packed, codec)
            np.testing.assert_array_equal(model.embedding, grid)
            np.testing.assert_array_equal(model.final, norm)
            row = model.layer(0, verify=True)
            np.testing.assert_array_equal(row["ffn_norm"], -norm)
            np.testing.assert_array_equal(row["ffn_gate"], -grid)
            expected = np.array(dequantize(q, "Q4_0")).reshape(32, 2, 32)
            np.testing.assert_array_equal(row["attn_q"], expected.transpose(1, 0, 2).reshape(64, 32))
            np.testing.assert_array_equal(row["ffn_down"][0], dequantize(down, "Q4_K"))
            with self.assertRaises(ValueError):
                model.layer(1)

    def test_sealed_causal_gqa(self):
        from siliquant.braid.model import attention

        rng = np.random.default_rng(125)
        q = rng.standard_normal((2, 9, 192, 64), dtype=np.float32)
        k, v = rng.standard_normal((2, 2, 3, 192, 64), dtype=np.float32)
        past = -k[:, :, :128], -v[:, :, :128]
        y = attention(q, k, v, past)
        np.testing.assert_array_equal(y[:, :, :64], attention(q, k, v, None)[:, :, :64])
        # Check single query rows against independent causal dot products.
        for t in (0, 41, 63, 64, 65, 127, 128, 191):
            split = t // 64 * 64
            for h in range(9):
                def visible(a):
                    head = a[1, h // 3].astype(np.float64)
                    return np.concatenate((-head[:split], head[split:t+1]))
                p = np.exp(visible(k) @ q[1, h, t] / 8)
                expected = (p / p.sum()) @ visible(v)
                np.testing.assert_allclose(y[1, h, t], expected, atol=2e-6)

    def test_gguf_row_permutation_and_rope(self):
        from siliquant.braid.model import phases, rotate, split_pairs

        rng = np.random.default_rng(71)
        x = rng.standard_normal((3, 2, 32, 8), dtype=np.float32)
        interleaved = x.swapaxes(1, 2).reshape(192, 8)
        np.testing.assert_array_equal(split_pairs(interleaved), x.reshape(192, 8))
        phase = phases(8)
        a = x.reshape(3, 64, 8).swapaxes(1, 2)
        b = a.mean(axis=1, keepdims=True)
        actual = rotate(a-b, phase)
        np.testing.assert_allclose(actual, rotate(a, phase)-rotate(b, phase), atol=6e-7)

    def test_forward_kl_and_interference(self):
        import math
        from siliquant.braid.joint import score, interference, drift

        embedding = np.eye(3, dtype=np.float32)
        ref = np.array([[2, 1, -2]] * 7, dtype=np.float32)
        trial = np.array([[0, 1, -1]] * 7, dtype=np.float32)
        logits = np.empty_like(ref)
        labels = np.zeros(7, dtype=int)
        control = score(ref, embedding, labels, logits, baseline=True, chunk=3)
        self.assertEqual((control["kl"], control["top1"]), (0, 100))
        row = score(trial, embedding, labels, logits, chunk=4)
        p = np.exp(ref[0].astype(float))
        q = np.exp(trial[0].astype(float))
        p, q = p/p.sum(), q/q.sum()
        self.assertAlmostEqual(row["ppl"], 1/q[0], places=13)
        expected = sum(a*math.log(a/b) for a, b in zip(p, q))
        self.assertAlmostEqual(row["kl"], expected, places=13)
        self.assertEqual(row["top1"], 0)
        self.assertIsNone(interference(0, 0, 0))
        self.assertAlmostEqual(interference(0.4, 0.1, 0.2), 4/3)
        np.testing.assert_array_equal(drift(2*ref, ref), np.ones(7))
        with self.assertRaises(ValueError):
            drift(ref, 0*ref)


if __name__ == "__main__":
    unittest.main()
