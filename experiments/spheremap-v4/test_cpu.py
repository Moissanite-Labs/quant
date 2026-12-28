"""Contract tests. Run through verify.sh to compile both C++ executables."""
import ctypes
import json
import struct
from fractions import Fraction as F
from itertools import product
import os
from pathlib import Path
import subprocess
import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

import collapse as co
import device
from export_sm4 import decode, encode, projection
import sphere as sm


def lane_test(p, rng):
    """Evaluate the exact source fragment in device.LANE on a CPU."""
    n, k = p.shape
    x = rng.normal(size=k).astype('f')
    y = np.empty(n, 'f')
    rotated = ((x.reshape(-1, 64)*sm.signs(k, p.seed).astype('f')) @ sm.H.astype('f'))
    inputs = [p.meta, p.data, *device.tables(), x, rotated]
    f = ctypes.CDLL(str(Path(os.environ['SM4_TEST_BIN'])/'lane.so')).run
    f.argtypes = [ctypes.c_int]+[ctypes.c_void_p]*6+[ctypes.c_int]*3+[ctypes.c_void_p]
    f.restype = None
    f(n, *(a.ctypes.data for a in inputs), k//64, p.bits, p.mixed, y.ctypes.data)
    ref = sm.dequantize(p) @ x
    return np.linalg.norm(y-ref)/max(1.e-20, np.linalg.norm(ref))


class Contract(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(11235)

    def test_slice_and_guard(self):
        w = self.rng.normal(size=(2, 9, 128)).astype('<f4')
        bits = (w.view('<u4') >> 16).astype('<u2')
        path = Path(os.environ['SM4_TEST_BIN'])/'tiny.safetensors'
        h = json.dumps(dict(linear=dict(dtype="BF16", shape=w.shape,
                                       data_offsets=[0, bits.nbytes]))).encode()
        h += b' '*(-len(h)%8)
        path.write_bytes(struct.pack('<Q', len(h))+h+bits.tobytes())
        v = projection(path, 'linear', 1, 6)
        assert_array_equal(v.view('<u4'), bits[1, :6].astype('<u4') << 16)
        for expert in (None, -1, 2):
            with self.assertRaises(ValueError):
                projection(path, 'linear', expert)
        x = self.rng.normal(size=(256, 128))
        powers, p = co.guarded(v, x)
        h = x.T@x/len(x)
        ref = sm.quantize(v, blocks=np.stack([h[:64, :64], h[64:, 64:]]))
        e = v-sm.dequantize(p)*np.exp2(powers.astype(float))
        self.assertLessEqual(np.linalg.norm(x @ e.T),
                             np.linalg.norm(x @ (v-sm.dequantize(ref)).T)+1.e-11)

    def test_all_bit_offsets(self):
        for b in range(2, 6):
            ids = (np.arange(64)[None, :]+np.arange(1 << b)[:, None]) % (1 << b)
            raw = sm.pack(ids, b)
            assert_array_equal(sm.unpack(raw, b), ids)
            for line, code in zip(raw, ids):
                v = sum(int(x) << (j*b) for j, x in enumerate(code))
                self.assertEqual(line.tobytes(), v.to_bytes(8*b, 'little'))
        self.assertEqual(sm.pack(np.arange(64)%16, 4)[:2].tolist(), [16, 50])

    def test_gain(self):
        for f in (8, 9):
            i = np.arange(31 << f, dtype=np.uint16)
            g = sm.gain(i, f)
            self.assertTrue(np.all(np.diff(g) > 0))
            assert_array_equal(sm.gain_code(g, f), i)
            assert_array_equal(sm.gain_code((g[1:]+g[:-1])/2, f), i[1:])
            self.assertEqual(sm.gain_code(np.array([1.e6]), f)[0], i[-1])

    def test_bad_data(self):
        for w in [np.ones(64), np.empty((0, 64)), np.zeros((2, 32)),
                  np.full((1, 64), np.nan), np.full((1, 64), np.inf), np.full((1, 64), 65505)]:
            with self.assertRaises(ValueError):
                sm.quantize(w)
        with self.assertRaises(ValueError):
            sm.pack(np.full(64, -1), 4)
        with self.assertRaises(ValueError):
            sm.quantize(np.zeros((2, 64)), 3, mixed=True)
        with self.assertRaises(ValueError):
            sm.quantize(np.zeros((1, 64)), blocks=-np.eye(64)[None])
        p = sm.quantize(np.zeros((1, 128)), mixed=True)
        p.meta[:] = 32768
        with self.assertRaises(ValueError):
            sm.dequantize(p)
        p.meta[0] = [0xc000, 0]
        with self.assertRaises(ValueError):
            sm.dequantize(p)
        p.meta[0] = [31 << 8, 0]
        with self.assertRaises(ValueError):
            sm.dequantize(p)
        blob = encode(sm.quantize(np.zeros((2, 64))))
        for a in (blob[:-1], blob+b'!', blob[:10], bytes([0])+blob[1:],
                  blob[:-1]+bytes([blob[-1]^1])):
            with self.assertRaises(ValueError):
                decode(a)

    def test_cpp_and_device_body(self):
        max_err, lane_err, checked = 0., 0., 0
        binary = Path(os.environ['SM4_TEST_BIN'])/'interop'
        for b, mix in ((2, False), (3, False), (4, False), (3, True), (4, True)):
            for seed in (0, 20261227, 2**32-1):
                w = self.rng.normal(size=(80, 256))
                w[::4, ::110] *= 100
                w[1, :] = 0
                p = sm.quantize(w, b, mixed=mix, seed=seed, chunk=62)
                raw = subprocess.check_output([binary, '80', '256', str(b), str(int(mix)),
                                               str(seed)], input=w.tobytes())
                ref = p.meta.tobytes()+p.data.tobytes()
                self.assertTrue(raw[:len(ref)] == ref)
                checked += w.size
                out = np.frombuffer(raw, dtype='<f8', offset=len(ref))
                dec = sm.dequantize(p, chunk=46)
                err = np.max(abs(out[:w.size]-dec.ravel()))
                max_err = max(max_err, err)
                self.assertLess(err, 2.e-11)
                v = w.ravel()[::-1].reshape(256, 80)
                d = co.balance(w, v, np.ones(80))
                assert_array_equal(out[w.size:], np.r_[d, (w*d[:, None]).ravel(), (v/d).ravel()])
                self.assertEqual(len(ref)*8, (b+.25)*w.size)
                self.assertEqual(encode(decode(encode(p))), encode(p))
                self.assertEqual(encode(p), encode(sm.quantize(w, b, mixed=mix, seed=seed)))
                assert_array_equal(dec[1], 0.)
                if mix:
                    a = p.meta.reshape(-1, 2) >> 15
                    self.assertEqual(set(map(tuple, a.tolist())), {(0, 0), (1, 0), (0, 1)})
                else:
                    self.assertEqual(set((p.meta >> 14).ravel()), {0, 1, 2, 3})
                lane_err = max(lane_err, lane_test(p, self.rng))
        self.assertLess(lane_err, 1.e-6)
        print(f'Cross-language weights {checked}, max absolute error {max_err:.4g}, '
              f'largest CPU lane relative L2 {lane_err:.4g}')

    def test_polar_nearest_and_bound(self):
        for b in (2, 3, 4):
            z = self.rng.normal(size=(15, 64))
            s = self.rng.uniform(.2, 2., size=len(z))
            _, c = sm._assigner(z, b, True)(s)
            q = c.reshape(-1, 32, 2)*s[:, None, None]
            x = z.reshape(q.shape)
            tab = sm.panels(b)
            self.assertEqual(len(tab), 4**b)
            dist = ((x[:, :, None]-s[:, None, None, None]*tab)**2).sum(axis=3)
            loss = ((x-q)**2).sum(axis=2)
            assert_allclose(loss, dist.min(axis=2), atol=2.e-14)
            counts, radii = sm.RINGS[b]
            r = np.linalg.norm(x, axis=2)[..., None]
            t = s[:, None, None]*radii
            budget = (r-t)**2 + 2*r*t*(1-np.cos(np.pi/np.array(counts)))
            self.assertTrue((loss <= budget.min(axis=2)+2.e-14).all())
            for n in counts:
                chord = 2*np.sin(np.pi/(2*n))
                self.assertLessEqual(chord, np.pi/n)
        assert_array_equal(sm.H@sm.H, np.eye(64))

    def test_seam_fraction(self):
        # Exhaustive signed dyadic input. Include an arbitrary perturbation per edge.
        for a, b, u, v, power in product(range(-3, 4), range(-3, 4),
                                        range(-1, 2), range(-1, 2), range(-4, 5)):
            d = F(2)**power
            left, right = d*a, F(b)/d
            self.assertEqual(left*right, a*b)
            self.assertEqual((left+u)*(right+v)-a*b, u*right+v*left+u*v)
            self.assertEqual((u/d)**2*(d*d*7), 7*u*u)
        for a, b, c, x, y in product(range(1, 5), range(-2, 3), range(1, 5),
                                     range(-3, 4), range(-3, 4)):
            self.assertEqual(a*x*x+2*b*x*y+c*y*y, (a-F(b*b,c))*x*x+c*(y+F(b*x,c))**2)
        self.assertEqual((np.array([[1, 0], [100, 1]]) @ [1, 0]).tolist(), [1, 100])

    def test_chain_schur_and_minimax(self):
        w = [self.rng.normal(size=(8, 8)) for _ in range(4)]
        w[1][0] *= 50
        w[2][:, 5] *= 8
        hs = [x.T@x+np.eye(8) for x in w]
        new, hh, d = co.collapse_chain(w, hs, tie=2)
        self.assertGreater(np.max(abs(d[2]-1)), 0)
        for i in range(4):
            assert_array_equal(new[i], co.transport(w[i], d[i+1], d[i]))
            assert_array_equal(d[i][::2], d[i][1::2])
            s = co.schur(hs[i], 3)
            assert_allclose(co.schur(hh[i], 3), co.covariance(s, d[i][:3]), atol=1.e-12)
        assert_allclose(np.linalg.multi_dot(new[::-1]), np.linalg.multi_dot(w[::-1]),
                        atol=1.e-10)
        a, b = np.abs(w[1]).max(1), np.abs(w[2]).max(0)
        a, b = a/a.max(), b/b.max()
        scale = co.balance(w[1], w[2])
        assert_allclose(np.maximum(a*scale, b/scale),
                        np.min([np.maximum(a*2.**k, b/2.**k) for k in range(-6, 7)], axis=0))

    def test_diffusion_and_residual(self):
        w = self.rng.normal(size=(12, 192))
        x = self.rng.normal(size=(256, 192))
        h = x.T@x/256
        parts, cost = co.schur_quantize(w, h)
        e = w-np.hstack([sm.dequantize(p) for p in parts])
        assert_allclose(cost, np.sum((e @ (h+1.e-4*np.eye(192)))*e), rtol=1.e-12)
        base, fine = co.residual_quantize(w)
        self.assertEqual(base.bpw+fine.bpw, 5.5)
        r = w-sm.dequantize(base)
        u = sm.dequantize(fine)
        self.assertTrue((np.sum(((r-u)**2-r*r).reshape(-1, 64), axis=1) <= 0).all())


if __name__ == '__main__':
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise SystemExit('CPU only')
    unittest.main(verbosity=2)
