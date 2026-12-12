# Exact batch-one CPU decode

The timed engine consumes each compressed projection directly, including all scale groups. A single persistent team handles 120 projection jobs and a tied FP32 head per token. It runs 30 layers with attention, rotary embeddings, KV storage, RMS normalization, residual updates, gated feed-forward blocks and greedy selection.

## Shifted lattice kernel

[planes.h](planes.h) processes sixteen output rows and 32 input columns per block. Loading a checkpoint transposes 64 rank bytes and 64 sign bytes into separate consecutive cache lines. It replaces the high sign bit by the XOR of all eight original bits, a self-inverse map. Scales stay binary16 and are transposed across sixteen rows. These operations leave the byte count unchanged. The deterministic table maps a rank to two packed bytes marking magnitudes six and ten. Each unmarked coordinate has magnitude two. The table costs 512 bytes of process scratch shared by all projections. There is no learned table in a checkpoint.

Two VBMI byte permutes and a mask select implement each 256-way lookup. Let a and b denote one coordinate of the six and ten masks. Let s be the stored high sign bit. The required last sign equals the XOR of the seven low signs and the parity of a's eight bits. A byte population count therefore recovers all true sign bits f by XORing the high bit of the stored signs with the parity of the stored byte XOR the six mask. The resulting unsigned VNNI operand satisfies

```
16 + (2s - 1) + (-1)^f (2 + 4a + 8b)
    = 1 + 2s + 4(a XOR f) + 8(b XOR f) + 16(1 - f).
```

For each coordinate, three rotates and ternary logic operations isolate its three planes. Four signed activation ticks spaced eight columns apart are broadcast per dword. VNNI accumulates all sixteen output rows in parallel. After 32 or 64 columns we subtract 16 times the group's activation sum and apply its half scale in binary64. Even the loose raw bound of 64 × 27 × 128 fits in a signed dword. The load-time transpose, AVX-512 operations and register tables are specific to this CPU path.

## Comparators and attribution

[controls.h](controls.h) retains the packed 15-bit rank, INT2 and Q2_K comparators. E15 uses two overlapping qword loads for each eight ranks, indexed reads of a 250,888-byte biased dictionary and a split accumulation at column 288 or 768. On every arm, the head processes four rows concurrently without changing the 16-lane FP32 reduction order. Conversion applies the signed H128 butterfly with a final H64 tail for lattice arms. All methods share a single A8 conversion across Q/K/V and another across gate/up. INT2 and Q2_K use the unrotated inputs.

[kernel_profile.py](kernel_profile.py) times hot repetitions of layer 12 projections without scheduling. The `low8` control masks E15 ranks to their low eight bits before timing, reducing its address span to 2 KiB while retaining the 15-bit unpack. Its output is intentionally different. The `gather` and `scalar` alternatives in [polar.h](polar.h) are lossless eight-row transposes with indexed vector or scalar reads of 256 eight-byte rows. They use the same ticks and bytes as the sixteen-row `decode` path. Every measured lattice tile output must match the NumPy dot exactly. Probe ranks and scales are real, ticks are fixed seeded signed bytes. The nine measured trials follow one discarded round for each width. Comparisons across kernels include layout and scheduling of instructions as well as lookup cost.

The adaptive queue assigns chunks of 64 rows at width 576 and 32 rows at width 1536. The leader can replay unclaimed output while a worker is late. Each worker writes private aligned scratch. One release compare-and-exchange publishes the winner to a cache-line-isolated flag. The leader acquires each tile before the next job, and job inputs and flags live until the team joins. Replay counts can include a race with an almost finished worker. They do not identify the OS scheduling cause. The shared atomic queue still incurs coherence traffic.

## Reproduction

Compile the C11 decoder library (`build/decode.so`) model-free with `make -C native all` (or `make all` from `studies/smollm2_e8_2bpw/`). The Python-driven checks below (`sanity` via `polar.py`, plus `parity`/`sanitize`/`mutants`/`profile`/`bench`/`audit.py`) import the SHA-locked `common.py` and therefore require preparing the offline model cache first (`make inputs`, plus `make capture fit` for the full-model targets); pass `PYTHON=/path/to/python3` if `python3` on `PATH` does not hold the required packages:

```sh
make -C native sanity PYTHON=/path/to/python3
make -C native parity sanitize PYTHON=/path/to/python3
make -C native mutants PYTHON=/path/to/python3
make -C native profile bench PYTHON=/path/to/python3
CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 "${PYTHON:-python3}" -I -B native/audit.py
```

[engine.py](engine.py) takes two prefix IDs exclusively from calibration, uses independent NumPy projections, and compares all raw dots, transformed inputs, quantized ticks, step sizes, head logits and greedy IDs on three steps at 1T/8T. Equality includes the raw floating-point bit patterns. The standalone C harness also tests all 65,536 rank/sign pairs with signed activation endpoints, all-zero ticks, both widths and both group sizes. Leak detection is enabled for this harness and disabled when preloading the sanitizers into the Python interpreter. The mutation suite recompiles individual C source changes and requires rejection at both thread counts, in three isolated interpreter modes.

[Raw trials](../results/engine_time.json) record per-trial nanoseconds summed across twelve generated steps in the order linear, full, activation conversion, dispatch and head. Linear includes every conversion, worker dispatch, VNNI and output rescaling. Full includes the head and all remaining decoder work. The timer excludes the two prefix tokens, model loading, thread creation, arena setup, teardown and Python. Seven measured rounds each shuffle every arm/thread case, following a discarded shuffled warmup. All timed traces must reproduce the single-thread greedy output and logits. Throughput is the median of individual trial rates. Stage medians need not add. The host is shared, with uncontrolled load, frequency and thread placement.

Different fits with the same group width use exactly the same kernel. Their trajectories and host scheduling can differ. The [measurement report](RESULTS.md) shows separate rates and paired comparisons for every fit. It is regenerated by `native_report.py` using the JSON files written by the profile and bench targets.
