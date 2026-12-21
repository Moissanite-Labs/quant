<!-- study collection -->

# What does the next operation need from a quantised value?

I can give the keys another bit, take it off the values, change fewer attention winners and more than triple the mean squared output error. In the [signed Walsh example](asym_kv_quantization/) the transfer still costs 256 bytes per group page. Which of those three quantities was I trying to improve?

The same question comes up a step later in serving. In the [three-request example](pd_disagg_kv_serving/THEORY.md) one page lets the queue progress, two preserve the last decode and three remove every stall. Charging for the third page makes sense if the admission time itself matters.

| Study | Exact checks over $\mathbb{Q}$ and the integers | Related module under review |
|---|---|---|
| [Wilkinson cliffs and shared fixed states](wilkinson_caustics/) | [Storage cells, pivots, margins and damping](wilkinson_caustics/verify_wilkinson_caustic.py) | [`exact_guards` #196](https://github.com/Moissanite-Labs/siliquant/pull/196) |
| [Simplex counts and Smith normal form](riesz_simplex_snf/) | [Recoverable bits, feasible allocations and accumulator widths](riesz_simplex_snf/verify_budget.py) | [`exact_guards` #196](https://github.com/Moissanite-Labs/siliquant/pull/196) and [`asym_kv_allocator` #198](https://github.com/Moissanite-Labs/siliquant/pull/198) |
| [Disaggregated prefill and decode](pd_disagg_kv_serving/) | [Page reservations and critical paths](pd_disagg_kv_serving/verify.py) with an [independent clock simulation](pd_disagg_kv_serving/oracle.py) | [`kv_serving_guards` #197](https://github.com/Moissanite-Labs/siliquant/pull/197) |
| [Asymmetric key and value precision](asym_kv_quantization/) | [Rank, output error and page admission](asym_kv_quantization/oracle.py) | [`asym_kv_allocator` #198](https://github.com/Moissanite-Labs/siliquant/pull/198) |
| [Mixture of experts routing](moe_router_caustics/) | [Top-k boundaries and capacity regret](moe_router_caustics/verify.py) with [exhaustive controls](moe_router_caustics/oracle.py) | [`moe_router_guards` #199](https://github.com/Moissanite-Labs/siliquant/pull/199) |
| [Quantised training](quantized_training_ns/) | [Stationary laws, Newton–Schulz escape and AdamW denominators](quantized_training_ns/verify.py) with [closed forms](quantized_training_ns/oracle.py) | [`training_ns_guards` #200](https://github.com/Moissanite-Labs/siliquant/pull/200) |
| [Speculative decoding](spec_decode_quantization/) | [Acceptance, lookahead and whole pages](spec_decode_quantization/verify.py) with [enumerated plans](spec_decode_quantization/oracle.py) | [`spec_decode_guards` #201](https://github.com/Moissanite-Labs/siliquant/pull/201) |

## Replay

Each folder stands on its own. Use Python 3.14 for the full set. Start with `sha256sum -c SHA256SUMS` in the study directory. Where there is a `replay.sh`, run `bash replay.sh`. The [Wilkinson](wilkinson_caustics/README.md) and [budget](riesz_simplex_snf/README.md) instructions give the individual commands because one verifier rewrites its certificate and the other prints it.

The proofs give the assumptions. The programs check finite instances, including equality at the boundary. The continuous split also uses exact comparisons of quadratic radicals. The paired ablations use synthetic inputs and include floating point calculations. Recovering the files byte for byte says how to reproduce those comparisons. It leaves the cost on a serving system to be measured.
