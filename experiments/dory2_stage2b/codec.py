"""Reference W4/W8 packer and BF16 linear with optional row-local int8 rounding."""
import torch
from torch import nn
import torch.nn.functional as F


def dynamic(x):
    f = x.float()
    step = f.abs().amax(-1, True)/127
    step = torch.where(step > 0, step, 1.)
    return ((f/step).round().clamp(-127,127)*step).to(x.dtype)


def encode(w, group, bits, symmetric):
    r = w.reshape(w.shape[0], -1, group)
    if bits == 8 or symmetric:
        top = 127 if bits == 8 else 7
        scale = (r.abs().amax(-1)/top).clamp_min(2**-24).half()
        q = (r/scale.float()[...,None]).round().clamp(-top,top).to(torch.int8)
        if bits == 8:
            return q.flatten(1), scale, None
        q, zp = (q+8).byte(), None
    else:
        lo = r.amin(-1).clamp_max(0)
        hi = r.amax(-1).clamp_min(0)
        scale = ((hi-lo)/15).clamp_min(2**-24).half()
        zp = (-lo/scale.float()).round().clamp(0,15).byte()
        q = ((r/scale.float()[...,None]).round()+zp[...,None]).clamp(0,15).byte()
    q = q.flatten(1)
    return q[:,::2] | (q[:,1::2]<<4), scale, zp


class Packed(nn.Module):
    def __init__(self, w, s, bits, group, symmetric, mixer):
        super().__init__()
        self.bits, self.group, self.mixer = bits, group, mixer
        self.a3 = False
        self.register_buffer('s', s)
        parts = [encode(x.float() if s is None else x.float()*s, group, bits, symmetric)
                 for x in w.split(512)]
        for name, chunks in zip(('codes','scales','zp'), zip(*parts)):
            self.register_buffer(name, None if chunks[0] is None else torch.cat(chunks))
        self.bias = None

    @property
    def weight(self):
        # Dory's sinusoidal conditioner reads the dtype and device of this weight.
        q = self.codes
        if self.bits == 4:
            q = torch.stack((q & 15, q >> 4), -1).flatten(1)
        w = q.view(*self.scales.shape, self.group).float()
        if self.bits == 4:
            w.sub_(8 if self.zp is None else self.zp[...,None])
        return w.mul_(self.scales[...,None]).flatten(1).bfloat16()

    def forward(self, x):
        if self.s is not None:
            x = (x.float()/self.s).to(x.dtype)
        if self.a3 and self.mixer:
            x = dynamic(x)
        return F.linear(x, self.weight, self.bias)
