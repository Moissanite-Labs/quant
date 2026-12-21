# When does moving the KV cache pay for itself?

A prefill can wait a cycle for memory without adding a cycle to the last decode. For three unit-page requests, the [worked example](THEORY.md) needs one page to make progress, two to preserve the finish time and three to avoid every stall. Each of these requirements gives a different answer to how much memory to reserve.

The same distinction shows up in the 20 synthetic batches. At a fixed half split and FIFO order, **14 of 20** can keep their unlimited-buffer makespan with fewer pages than it takes to preserve every admission time. Optimising order and split for the last decode beats the mixed colocated baseline on makespan in **10 of 20** batches and on makespan and both token latency proxies together in **5 of 20**. The pooled first-token tail gets worse.

[Derivations and counterexamples](THEORY.md) · [Fixed evaluation design](PLAN.md) · [Inputs and exact results](certificate.json)

## What was compared

One prefill server, one transfer server and one decode server use a common permutation. The whole destination footprint is reserved when prefill hands off a request and is released on decode completion. A blocked prefill holds the machine. All rates and times are synthetic. The comparator serves FIFO on the full pool and charges an effective interference factor for the mixed batch. A second row removes that penalty. With no penalty, work conservation rules out a strict makespan improvement in this model.

Each batch has six requests, enough to exhaust all 720 permutations. The optimised rows search all seven allocations of eight identical workers. The last row minimises the exact blocked makespan jointly over order and allocation. This requires advance knowledge of the entire batch. The two Johnson rows use either the outer stage times alone or add transfer to both. Shortest KV sorts by increasing pages. All three select the best split for their own rule.

## Results in cycles

Makespan and blocked cycles are sums across batches. Each pooled p99 is the 119th smallest of 120 observations, one per request. TTFT counts through the first uniformly spaced decode token, TBT is that request's constant token gap. A block is one positive wait for capacity. HOL counts blocks where some later job would fit at the start of the wait. All arms complete the finite panel with zero permanently starved jobs.

| Policy | Makespan | TTFT p99 | TBT p99 | Overflows | Blocks | HOL | Blocked cycles |
|---|---:|---:|---:|---:|---:|---:|---:|
| Colocated FIFO | 46103/2 | 1734 | 9 | 0 | 0 | 0 | 0 |
| Colocated FIFO without interference | 12806 | 909 | 3 | 0 | 0 | 0 | 0 |
| Unguarded half FIFO | 1645797/64 | 2617 | 6 | 34 | 0 | 0 | 0 |
| Nearest half FIFO | 1739441/64 | 2680 | 6 | 1 | 22 | 9 | 477745/64 |
| Fluid half FIFO | 1739441/64 | 2680 | 6 | 1 | 22 | 9 | 477745/64 |
| Guarded half FIFO | 1739441/64 | 2680 | 6 | 0 | 23 | 10 | 477745/64 |
| Guarded FIFO with split search | 4977533/192 | 39094/15 | 8 | 0 | 20 | 9 | 265223/48 |
| Guarded shortest KV | 561127/24 | 2522 | 8 | 0 | 13 | 0 | 444787/120 |
| Guarded outer Johnson | 7478079/320 | 2288 | 8 | 0 | 21 | 8 | 3153421/480 |
| Guarded augmented Johnson | 7585967/320 | 2410 | 8 | 0 | 22 | 11 | 632947/96 |
| Guarded exhaustive optimum | 10398569/480 | 2288 | 8 | 0 | 16 | 4 | 886099/240 |

Overflow counts admissions leaving actual occupancy above capacity. Unsafe arms continue on a shadow timeline with no eviction, retry or failure penalty, so their times are optimistic. At 196 additional capacities one page below a contiguous weight sum, nearest and fluid admission exceed capacity on 86 and 91 admissions respectively, exact admission on zero. This stress panel is separate from the table. Nearest rounds per-group pages half up with a minimum of one. Fluid charges the unrounded amount.

The exhaustive row wins, ties and loses against colocated FIFO on makespan in 10/0/10 batches, on batch TTFT p99 in 10/0/10 and on batch TBT p99 in 6/3/11. Within a batch p99 is the maximum. The joint wins occur on seeds 102404, 102407, 102413, 102419 and 102420. Outer Johnson beats, ties and loses to shortest KV on makespan in 8/5/7 batches. Augmented Johnson does so in 9/3/8. The fast-transfer theorem concerns unlimited storage. Its ordering guarantee can fail under finite reservations.

## Checking the numbers

From this directory run `bash replay.sh` with Python 3.11 or newer and GNU coreutils. No network, accelerator or external Python packages are needed. The script checks SHA-256, requires byte parity in four isolated Python modes and checks the hashes again.

* [verify.py](verify.py) regenerates the complete certificate and compares the bytes. `python3 -I -B verify.py --emit` writes the regenerated JSON to standard output. The small enumeration compares 1,296 matrix products with path cuts and 800 finite-capacity schedules with direct simulation. Fourteen invalid inputs must fail closed.
* [admission.py](admission.py) computes integer reservations and release indices. [continuous.py](continuous.py) separately solves the unrestricted split for each of 14,400 orders across the panel. The verifier checks the critical paths and derivative signs in the original variable. The continuous solutions need two supporting paths on 16 batches. On 16 batches the winning split is irrational. These are separate counts.
* [oracle.py](oracle.py) reads the raw inputs and independently advances prefill, wire and decode clocks. It imports no other study code. It rechecks all 100,800 allocation and order combinations, the selected policies and the 220 arm traces.
* [mutations.py](mutations.py) changes one operation at a time and requires the expected diagnostic under optimisation for 18 separate mutations. A crash for an unrelated reason fails the test.

In the certificate, indices start at zero, rational times are integers or fraction strings and continuous solutions use `[a,b,d,c]` for $(a+b\sqrt d)/c$. Supporting triples hold prefill, decode and wire time coefficients multiplied by the recorded scale. `joint_B_inf` is the strict joint lower bandwidth threshold for the **recorded** order and split. A null threshold means no bandwidth suffices there. Summary comparison triples count strict wins, ties and losses.

## Scope and prior work

The motivating [Evolving Infra system](https://github.com/mit-han-lab/EvolvingInfra/tree/5312a6809652c7562b36ffdcb36546f6ddf030c1) can change worker roles and share KV. [DistServe](https://www.usenix.org/conference/osdi24/presentation/zhong-yinmin) studies placement, parallelism and goodput with latency constraints. [PagedAttention](https://arxiv.org/abs/2309.06180) allows dynamic block allocation and sharing. This experiment isolates the cost of static partitions and whole-request reservations. A counterexample here cannot overturn a measured result on a different system.

[Johnson's scheduling rule](https://ideas.repec.org/a/wly/navlog/v1y1954i1p61-68.html) and [flow shops with intermediate buffers](https://research.utwente.nl/en/publications/flow-shop-problems-with-intermediate-buffers/) provide the scheduling background. The specific calculation here combines a weighted FIFO release index with path survival at a given capacity, a strict bandwidth test and an exact split certificate. The results consist of hand proofs and finite CPU checks. There is no claim of historical priority, formal verification or production performance.
