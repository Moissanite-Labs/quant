# December 2026 releases

What shipped on Hugging Face since the November site update, and where
each release sits. Numbers below come from the model cards. Download
counts are the Hub's rolling 30-day counter, read 2026-12-12. The
counter counts one per `config.json` request, so read it as traffic,
not people.

## Collections

The profile is sorted into six collections, in display order:

1. [Best in Class (Custom Stack)](https://huggingface.co/collections/ahrazzle/best-in-class-custom-stack-6b09fd348ec8b911eb469008):
   the best model per family on the rewritten engine.
2. [Best in Class (Standard Stack)](https://huggingface.co/collections/ahrazzle/best-in-class-standard-stack-6b060e6988afd65942cd7768):
   the best plug-and-play version of each family that also has a
   custom-stack version.
3. [Specialist Micro-Models](https://huggingface.co/collections/ahrazzle/specialist-micro-models-6b06db93095bca54db37fd87):
   small models for one narrow job each.
4. [Frontier Architecture POCs](https://huggingface.co/collections/ahrazzle/frontier-architecture-pocs):
   research prototypes for new architectures.
5. [Previous Iterations](https://huggingface.co/collections/ahrazzle/previous-iterations-6b0da4bfec9bf46cd9ffb1f8):
   older releases replaced by newer versions.
6. [Archival Data](https://huggingface.co/collections/ahrazzle/archival-data-6ae2e882f7738fcd7ba9bb16):
   reference datasets.

On 2026-12-12 the collections held 49 models with 19,895 downloads
in the last 30 days, plus 245 dataset downloads.

## SiliQwen-4-35B-A3B-8GB-B2-Pro (2026-12-05)

Qwen4-35B-A3B packed into a 14.67 GiB `.slqw v4` archive. Peak
allocated VRAM is 7.1561 GiB on an 8 GiB RTX 3080 Laptop. Held-out
WikiText-2 perplexity is 10.700 against 10.339 for the BF16 teacher.
The card carries a blinded-audit pass. The public reference engine
decodes at 0.15 tok/s on that card because E8 decoding runs in a
pure-Python float64 reference dequantizer. Fused kernels are the next
stage. The engine and its audit fixes merged in
[Moissanite-Labs/siliqwen](https://github.com/Moissanite-Labs/siliqwen)
as PR #5.

## SiliGoedel-V3 (2026-12-05)

Princeton's Goedel-Prover-V3, a 27.36B Lean 4 theorem prover, packed
to a 7.9215 GiB `.slqw v4` archive. It runs in 7.2335 GiB peak VRAM
on the same 8 GiB card at 5.11 to 5.45 tok/s. Held-out Lean 4
perplexity is 2.8848 against 2.8174 for the 50.96 GiB BF16 teacher.
On a six-theorem pure-Init Lean 4.36.0 test the release passes 3 of
6. The teacher passes 4 of 6. The one lost theorem is
`p5_bool_demorgan`. The card carries a blinded-audit pass and links
the public runtime,
[sili-vertical](https://github.com/Moissanite-Labs/sili-vertical),
with build and run steps for an 8 GiB GPU.

Downloads read 1,275 on 2026-12-12, the highest of any model on the
profile. Princeton's original read 180 the same day.

## Sili-vertical v2 packs (2026-12-05)

Six `.slqw v5` Stage-2 packs joined Best in Class (Custom Stack):
GPT-OSS 20B, Mistral 24B, Muse 30B, Nemotron 30B, Gemma 4 31B, and
Qwen4 35B. Packing ran on a cloud GPU. Signal checks ran on CPU.
Runtime fit, throughput, and end-to-end accuracy on 8 GiB Ampere
hardware are unverified until Stage-3. The collection notes say so.
The verified SiliQwen-4 and SiliGemma-3.0 keep their slots until the
v2 packs verify at runtime.

## E8Y packs (December)

Two 4.5 bpw E8Y packs joined Best in Class (Custom Stack):
SiliQwen-3.5-9B-E8Y-PCWSC and SiliGemma-4-E4B-E8Y-PCWSC-C2. A
Gemma-3-27B-it Siliquant pack joined Best in Class (Standard Stack).

## caelis-v1 (2026-12-06)

A from-scratch relational model with 174,999 parameters. It compares
three-way relations directly, so its answers hold when the same
structure is rotated, rescaled, or renamed. The card reports 177 of
177 Pure-Init Lean 4.36.0 theorems with empty axiom sets, and 0.9906
mean out-of-distribution accuracy on its held-out suite. It sits in
Frontier Architecture POCs with the HoloSphere prototypes and the two
Hone prototypes.

## Naming

The Inkling family now carries the base name in full: SilInkling-2.0,
SilInkling-1.0, and SilInkling-2-Mini-FormA. The old Silqing name hid
which model it came from. Collection titles dropped the word
flagship for the same reason. A visitor should see what a model is
from its name.
