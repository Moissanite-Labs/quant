CC = gcc
PYTHON ?= python3
PY = $(PYTHON) -I -B
export CUDA_VISIBLE_DEVICES :=
export HF_HUB_OFFLINE := 1
export OMP_NUM_THREADS := 1
export OPENBLAS_NUM_THREADS := 1
CFLAGS := -O3 -march=native -std=c11 -Wall -Wextra -Werror -ffp-contract=off -fopenmp -fPIC
all: build/fit.so build/batch.so build/teacher.so
	$(MAKE) -C native PYTHON="$(PYTHON)" all

build/fit.so: lattice.c e8.h encode.c
	mkdir -p build
	$(CC) $(CFLAGS) -shared $(filter %.c,$^) -lm -o $@
build/batch.so: rotate.c
	mkdir -p build
	$(CC) $(CFLAGS) -shared $< -lm -o $@

build/teacher.so: teacher.c native/decode.c native/controls.h native/planes.h
	mkdir -p build
	$(CC) $(CFLAGS) -pthread -shared $< -lm -o $@
include smoke.mk

build/teacher_san.so: teacher.c native/decode.c native/controls.h native/planes.h
	mkdir -p build
	$(CC) $(CFLAGS) -pthread -g -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer -shared $< -lm -o $@

.PHONY: batch-check
batch-check: build/teacher.so build/teacher_san.so
	$(PY) batch_check.py
	ASAN_OPTIONS=detect_leaks=0:quarantine_size_mb=8:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 LD_PRELOAD=$$($(CC) -print-file-name=libasan.so) $(PY) batch_check.py --san

export MKL_NUM_THREADS := 1
export OMP_WAIT_POLICY := PASSIVE
.NOTPARALLEL:
.PHONY: inputs capture fit validation diagnostics test verify reports checksums

inputs:
	$(PY) prepare.py "$(REFERENCE)" "$(TOKENIZER)" "$(PARQUET)"
capture: all
	OPENBLAS_NUM_THREADS=3 $(PY) model.py
fit: all
	OMP_NUM_THREADS=2 $(PY) fit.py p64 p32
	OMP_NUM_THREADS=2 $(PY) fit.py p-half s-half s-rtn-half s-rtn-64 s64 s-rtn-32 s32 p-row p-one-64 p-b64-64 p-cap-64
	$(PY) mixed.py
	$(PY) corrections.py
	OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 $(PY) distill.py 64
	OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 $(PY) distill.py 32
	OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 $(PY) distill.py 32 --small

LATTICE = e15zero_r128G p-half p64 p-tuned-64 p32 p-small-32
SCALAR = mix15_r128G mix15_r128P s-half s-rtn-half s64 s-rtn-64 s32 s-rtn-32 int2ws q2k
PROBES = p-row p-one-64 p-b64-64 p-cap-64 p-tuned-32 residual protect
validation: all
	OPENBLAS_NUM_THREADS=3 $(PY) validation.py
	OPENBLAS_NUM_THREADS=3 $(PY) validation.py $(filter-out e15zero_r128G,$(LATTICE)) $(PROBES) $(SCALAR)
	OMP_NUM_THREADS=3 $(PY) measure.py a8 $(LATTICE) p-tuned-32
	$(PY) measure.py ood $(LATTICE) $(SCALAR) $(PROBES) e15zero_d128G e15zero_r128D e15zero_r128P
	$(PY) geometry.py
	$(PY) report.py --attribution

# Intentionally fails if test records already exist. Verification never runs inference on test.
test: all
	OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 $(PY) protocol.py test
reports:
	$(PY) report.py
	$(PY) figure.py
	$(PY) native/native_report.py
diagnostics: all smoke
	$(MAKE) -C native PYTHON="$(PYTHON)" parity sanitize mutants profile bench
	$(MAKE) PYTHON="$(PYTHON)" batch-check
verify: all
	PYTHON="$(PYTHON)" bash check.sh
checksums:
	git ls-files -z -- ':!SHA256SUMS' | LC_ALL=C sort -z | xargs -0 sha256sum > SHA256SUMS
	sha256sum -c SHA256SUMS
