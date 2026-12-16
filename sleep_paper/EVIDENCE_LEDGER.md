# Evidence for the consolidation draft

The [paper](PAPER_DRAFT.pdf) separates identities proved in the text, finite tests and previously reported measurements. Reference numbers below follow the December draft. Repository entries describe the experiment and link to its source record. The Markdown version is a reading copy. The TeX file governs notation and pagination.

## What was checked

| Location | Evidence | Limit |
|---|---|---|
| §§1–2 | Polarisation, orthogonal decomposition, field margins, timing, clearance, normal equations and the mode ceiling follow by expansion. [1–4,18,19] supply context and prior derivations. | The three-memory calculation includes self-couplings. No physiological pressure is inferred. |
| §3, equations (1)–(3), Table 1 | Replay risk and the sign moment use [5,23]. Storage cells use [20]. Theorem 2, rank inversion, parity, erosion, saturation and both directions of the peak shift are checked in [21]. | The risk refers to the exact solve at a storage-admissible pressure. An open floor gives an infimum. |
| §3.3, Table 2 | [22] compares full and reduced grid pivots and records 480 covariance probes. The distance envelope holds for positive definite pairs. | The worst radial errors occurred at zero shift. The factor results concern the represented matrix before a numerical solve. |
| §§3.5 and 4.1 | [24,26–28] motivate the choice of coordinates. [25] checks signs, strict positivity and rival boxes on 60 seed-width pairs per format. | Entrywise covariance storage and a Gram matrix formed from rounded features have different guarantees. The Haar control uses finite arithmetic. |
| §4, equations (4)–(6), Table 3 | [20,23,29] supply the margin witnesses, upper hull, discrete allocation, Smith lattice and paged reservation. [21] compares 2,500 menus with independent corner and hull tests and 5,760 coded reductions with exact sums. | A moving boundary can retain every piece. A shared error can cancel. Unsigned carry protection begins after encoding. |
| §4.4 | [30,31] motivate allocation. [25] compares rounding and exact dynamic programming on 960 ranked and 960 shuffled spectra. | The greedy supremum allows growing menus. The nearest bound requires feasibility. |
| §5 | [32] motivates the comparison of regularisation with a hard constraint. | A penalty does not enforce pointwise equality. |
| §5, equations (7)–(9), Table 4 | The square completion uses [4,5]. The trace-matched comparison is the earlier 120-case-per-arm measurement in [5]. The conditioning test follows by cross multiplication. | No uniform block advantage. Cyclic pressure reassignment was exploratory. |
| §5, Table 5 | [6] supplies the projection, signed trace bound, nonlinear escape and advantage tests. [23,33] give the book and prior capacity results. [21] checks all triples per seed and the cost of freezing the lift. | The router receives a candidate triple. Precomputing the witness incurs work. Coefficient signs alone do not control probabilities. |
| §6.1 | [34] gives the shear and Walsh constructions, Jordan derivative and depth-64 trajectories. Fresh draws share the first write with tied rounding. | The derivative measures first-order sensitivity. A damped reference conceals the cost of changing the loop. |
| §6.2 | [35] motivates independent masking. [25] integrates storage and masks on diagonal loops at depth 16. | The scalar second moment is constant at the threshold. A defective block can grow there. Clamping changes the mean. |
| §§6 and 6.3 | [20] supplies the stored recurrence and the subsequent 406,800-state enumeration. [23] supplies the compound bound and reset calculations. | Neither a universal sign-noise floor nor an eviction horizon follows. |
| §7, Table 6 | Prior observations [17,36–44]. The local four-arm study [42] and its sealed measurements agree with the table. | No new training or inference. The calibration and trained candidates failed different requirements. The later escalation studies use separate baselines. |
| §1.1 | Primary sources [7–16] distinguish paired and unpaired transfer, rotation edits, common representations, recurrence, cache organisation, priced post-training rewards and input-aware damping. | The unpaired identifiability preprint and the identifiable key repository have distinct authors. |

## Certificate fingerprints

The [joint study](https://github.com/Foundation-0/f0/tree/6eaf4d572cf25e45049e7969042122ac220f5a5d/experiments/exact_operator_ml_braids) produces the first digest below on standard output. Integer and rational results are exact on their stated domains. The earlier calibration comparison includes floating solves. Its digest identifies the recorded benchmark. The three additional verifiers [22,25,34] reproduced their archived certificates byte for byte. The numerical panels in [22,34] were checked against their digests. No network runs were repeated.

| Record | SHA-256 |
|---|---|
| [21] Joint certificate | `bd7c122dd9c6d53eb1fa60932996fb15797b41e121c466052044385950c77509` |
| [22] Grid pivots and orbital covariances | `2481fbd9f74ea8888ec795c8667155576f6c38b4855676805ec3868ade6dc785` |
| [25] Masking, rotation and bit allocation | `983d9eee47e5bbceb3826eb7edefbbfbd474ee951f289938edc5abc57def6583` |
| [34] Weight reuse and contraction | `dfe7df1293e439139559431758ac9bfbbe49bb97564b3ac2adcd6e424af02e7b` |
| [5] Replay and block benchmark | `e612d8e69f40f066a83440abadd44716ba29ade85e972b968600fe08b8c3e994` |
| [6] Edits and policy | `522c6f0ca64f8f6be8ff12b9ed2131b448a84f27dc976bcf5e3d8426bb27801f` |
| [20] Storage | `cbf4042e4b8a33f52fdd5733062c39982fb019618c267a9f98f886286d265a2b` |
| [23] Envelopes, ternary probes, signs and resets | `7c10b526ac2b2443cdcb6e7fd016b286c6eee9a19c47847e4ffdd7f4144389b6` |
| [29] Budgets and modular recovery | `24394e8ae51183c76e2c8ee5683a83784eadbef2dd53b54150d8457abc1918d9` |
| [42] Four-arm verdict | `5ead470a2b018d8cba66920688b677d5a25b1ac3d287ae23bd35a0633c8e21d0` |
| [42] Proof evaluation | `4545791dc095e1d5af24e7ce5eabb55cebeb7b8bc918d15d81516f49c5c65c79` |

## Additional operator checks

Each link identifies the source revision. The digest covers `certificate.json` for the cache, routing, edit and training studies and `exact.json` for the other three. Isolated, optimised and warnings-as-errors runs reproduced all seven files byte for byte. The four earlier certificates [21,22,25,34] also matched in all three modes.

| Location | Study | Scope |
|---|---|---|
| §3.3 | [Stored pivots](https://github.com/aska-physical/works/tree/6ef7d7088a918110ebdc80cb185d0fb55c313676/certs/electrical-control/ipm-lapack-118bus) | Sylvester’s criterion on dyadic entries separates storage loss from disagreement between the two numerical tests. The wrapper comparison uses all inputs. |
| §4.5 | [Key and value precision](https://github.com/Foundation-0/f0/tree/1696e4ee9fcee26395d271305322782aa8df02db/experiments/asym_kv_quant_pd) | The variance law is conditional. Midpoint coding can reverse the ordering through cancellation. The page objective prices simultaneous reservations and uses additive distortion. |
| §4.6 | [Choice and service](https://github.com/Foundation-0/f0/tree/2abe99cf129b35720e92aa0f74b38f16cc2e2ec0/experiments/moe_router_quant_caustics) | The radius assumes independent row boxes. The jump is a limit. Six scales compete with one and the clean reference has no capacity limit. Weighted regret and squared output error measure different losses. |
| §§5.4 and 6.1 | [Composition of edits](https://github.com/Foundation-0/f0/tree/1418cfe6ee51330fadfc908fa4c46dc5d78ebcaf/experiments/weight_edit_quant_commutator) | The protected residual is fixed before the free coordinates are fitted. The signed bound permits both minimum codes. The loop Gram uses the derivative at the unedited block. |
| §6.2 | [Intermittent feedback](https://github.com/aska-physical/works/tree/096c76d1d8d601c662fd4dc0314476ee2ccfb4a7/certs/electrical-control/ncs-packet-drop-jordan-cliffs) | The two-dimensional example drops one branch independently in time. Its return path changes the ceiling even with the same diagonal entries. |
| §6.4 | [Rounding during training](https://github.com/Foundation-0/f0/tree/4a6070ce64a4e0fd8c0e4c929ab4e927491ed5fb/experiments/quant_training_newton_schulz) | Only the completed Gram is rounded in the polynomial iteration. The repeated check uses a reference step. The adaptive comparison rounds only the recurrent second moment. |
| §8 | [Passivity under the Cayley map](https://github.com/aska-physical/works/tree/98b84afc772b4239a9694bceee5c493dd936eea8/certs/photonics/passivity-ep-dac) | The rational test is at one frequency. It assumes exact reconstruction after storage and imposes no broadband guarantee. |

| Record | SHA-256 |
|---|---|
| Stored pivots | `21fa67550a3ff2d77452786ccc5b3b4707bd456618e49829d82320c1f86460a3` |
| Key and value precision | `0e506bfda8296ea3e24102a942ed1427ca80b7ff8f1328ce5bbb1180d9beb0f4` |
| Choice and service | `9c3286fb6dfe06d875451fc1bdc915efc6e753e5be9eb13c8e679b4593ad303b` |
| Composition of edits | `9e759b7a1df7fa3c7fb0e374bcda11a59142c32f20d2803dd61337fa62630c4b` |
| Intermittent feedback | `fc4173e2a60cd6712d6704f21f981dc15220ebf8f398225447dae1e08a91ec11` |
| Rounding during training | `441e84264ba9b816f7b536ecf54c90e50b8ce9edd529ace7ac34fab19a6e0ed5` |
| Passivity under the Cayley map | `b71f78bdf24bc1ed62eaa659676131a0609e70d70ceaebcf8b8b64d220dfd17b` |
| Floating-point factorisations | `077221c2c0eace5741deb25c105cad3fb9042b3ee374c94c3c7bd8f76cd3d566` |

The separate CPU calculation of the factorisations reproduced `summary.json` in all three modes with NumPy 2.5.5 and SciPy 1.18.1. Different arithmetic or library versions can change the numerical decisions.

## Source revisions

The links identify the recorded revisions. The external repositories [24,28,31,35] document mechanisms only (N0). The analyses and finite computations in [22,25,34] concern the stated operators (N1). They carry no implication of peer review or acceptance.

[5 · f060c199c8f0](https://github.com/Moissanite-Labs/transverse-interp/tree/f060c199c8f06f8dad9c0124ec88341650b241b5) · [6 · bb737de710e9](https://github.com/Moissanite-Labs/transverse-interp/tree/bb737de710e98e031512a0ab3095ca2037ad8ecb) · [17 · a8e74b0eae89](https://github.com/Moissanite-Labs/siliquant/tree/a8e74b0eae89fbd9880882fc04f85d12396066c2) · [18 · bf7a72f84e43](https://github.com/Foundation-0/bi0/tree/bf7a72f84e432ceafebdb457cb640b238a01659e) · [19 · a8062fe2e093](https://github.com/Foundation-0/bi0/tree/a8062fe2e093a2054a6dad4f7edf60c50672ff5d) · [20 · 8817042153f7](https://github.com/Foundation-0/f0/tree/8817042153f75a2f3eeba1dcac3905ba6a5fd496) · [21 · 6eaf4d572cf2](https://github.com/Foundation-0/f0/tree/6eaf4d572cf25e45049e7969042122ac220f5a5d) · [22 · a07ceff896dd](https://github.com/aska-physical/works/tree/a07ceff896dd58fffa182209560185d5a7693398) · [23 · 166387060fbf](https://github.com/Foundation-0/f0/tree/166387060fbfe18b7746fb4ad7edfb39f1373ecc) · [24 · 11c11ab3c6a4](https://github.com/FutureMLS-Lab/OSCAR/tree/11c11ab3c6a462d048fe89909c56454031407caf) · [25 · 829f931dbdff](https://github.com/Foundation-0/f0/tree/829f931dbdff9772e478c37d5fa1d6341e80cd41) · [28 · e6fbe73c9dfb](https://github.com/latrixlabs/flash-hadamard/tree/e6fbe73c9dfb97e093c7ef85457e27655dd24a12) · [29 · 027dd5cd6e27](https://github.com/Foundation-0/f0/tree/027dd5cd6e27057771287642f84b5a5f1ceef33b) · [31 · 19ebecbc4d31](https://github.com/Dynamis-Labs/spectralquant/tree/19ebecbc4d3170bdc1f8dd3fd764d28702708f3d) · [34 · c09dd9bea895](https://github.com/Moissanite-Labs/transverse-interp/tree/c09dd9bea895811e87d520f249178a2a3647d0f1) · [35 · 985dd06edb51](https://github.com/NUS-HPC-AI-Lab/loop-dropout/tree/985dd06edb51927e50f25350cc3ff35d94165990) · [36 · b144e4bae4ec](https://github.com/Moissanite-Labs/siliquant/tree/b144e4bae4ec3506e09ba5b3032320fbf384d1b6) · [37 · 41f6e57ff8f9](https://github.com/Moissanite-Labs/siliquant/tree/41f6e57ff8f96573939ebc744fb80792e28e9447) · [38 · 2dd8a63b1f14](https://github.com/Moissanite-Labs/siliquant/tree/2dd8a63b1f145038e3eb66de2c6480875b8bc9f3) · [39 · a068fd2037e7](https://github.com/Moissanite-Labs/siliquant/tree/a068fd2037e769a796b0100c35488a972cb61c68) · [40 · c46bbf9f92a0](https://github.com/Moissanite-Labs/siliquant/tree/c46bbf9f92a0f3131beb93f66e66dbc886c84567) · [41 · 82347b3061cd](https://github.com/Moissanite-Labs/siliquant/tree/82347b3061cd3faeddd8ae75a9dc2cef6d29e0d8) · [42 · 172201507e99](https://github.com/Moissanite-Labs/siliquant/tree/172201507e99f4dfa7af61f696ebf673ba44704e) · [43 · 13b0ea883d52](https://github.com/Moissanite-Labs/siliquant/tree/13b0ea883d5261501a6439b5292ffb4b3181f14c) · [44 · 4135677b2d3c](https://github.com/Moissanite-Labs/siliquant/tree/4135677b2d3cb5f5132766f99e1f59a8880b90fe)
