"""Beehive E8+H64, exact RM(1,4)->E8->BW16 lattice parity, PostTrain-KN, and bent_4 NVFP4/INT4 study."""

from __future__ import annotations

from .beehive_lattice_kn import (
    benchmark_beehive_e8_vs_z1,
    benchmark_bent4_nvfp4_int4,
    decode_dn,
    decode_e8,
    fwht_orth,
    generate_rm14_codewords,
    kempf_ness_diag_balance,
    kempf_ness_gl_balance,
    make_bent4_16,
    quantize_int4_blocks16,
    quantize_nvfp4_blocks16,
    verify_rm14_e8_bw16_chain,
    voronoi_e8_quantize_blocks,
)

__all__ = [
    "benchmark_beehive_e8_vs_z1",
    "benchmark_bent4_nvfp4_int4",
    "decode_dn",
    "decode_e8",
    "fwht_orth",
    "generate_rm14_codewords",
    "kempf_ness_diag_balance",
    "kempf_ness_gl_balance",
    "make_bent4_16",
    "quantize_int4_blocks16",
    "quantize_nvfp4_blocks16",
    "verify_rm14_e8_bw16_chain",
    "voronoi_e8_quantize_blocks",
]
