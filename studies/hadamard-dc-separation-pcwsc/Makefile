# SPDX-License-Identifier: Apache-2.0
CC ?= gcc
PYTHON ?= python3
CFLAGS_O3 := -std=c11 -O3 -Wall -Wextra -Werror
CFLAGS_ASAN := -std=c11 -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer -Wall -Wextra -Werror

.PHONY: help test-cpu test-asan test-3mode clean

help:
	@echo "Hadamard DC Separation & PC-WSC+DRQ Study Targets:"
	@echo "  make test-cpu    Compile C11 -O3 and verify exact parity + synthetic determinism"
	@echo "  make test-asan   Compile C11 ASan/UBSan and verify exact parity (zero UB/leaks)"
	@echo "  make test-3mode  Verify 3x -I isolated Python parity across all verifiers"
	@echo "  make clean       Remove compiled test binaries and Python caches"

test-cpu:
	@set -eu; \
	tmpbin="$$(mktemp)"; \
	trap 'rm -f "$${tmpbin:?}"' EXIT; \
	$(CC) $(CFLAGS_O3) -o "$$tmpbin" hadamard_dc_pcwsc.c -lm; \
	"$$tmpbin" --exact-parity > /dev/null; \
	echo "C11_O3_PARITY_PASS=1"

test-asan:
	@set -eu; \
	tmpbin="$$(mktemp)"; \
	trap 'rm -f "$${tmpbin:?}"' EXIT; \
	$(CC) $(CFLAGS_ASAN) -o "$$tmpbin" hadamard_dc_pcwsc.c -lm; \
	"$$tmpbin" --exact-parity > /dev/null; \
	echo "C11_ASAN_UBSAN_PARITY_PASS=1"

test-3mode:
	@set -eu; \
	for script in exact_oracle.py test_mutations.py verify_study_cpu.py; do \
	  o1="$$(mktemp)"; o2="$$(mktemp)"; o3="$$(mktemp)"; \
	  e1="$$(mktemp)"; e2="$$(mktemp)"; e3="$$(mktemp)"; \
	  CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 $(PYTHON) -I -B "$$script" > "$$o1" 2> "$$e1"; \
	  CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 $(PYTHON) -I -O -B "$$script" > "$$o2" 2> "$$e2"; \
	  CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 $(PYTHON) -I -B -W error "$$script" > "$$o3" 2> "$$e3"; \
	  test ! -s "$$e1" && test ! -s "$$e2" && test ! -s "$$e3"; \
	  cmp -s "$$o1" "$$o2"; \
	  cmp -s "$$o1" "$$o3"; \
	  rm -f "$$o1" "$$o2" "$$o3" "$$e1" "$$e2" "$$e3"; \
	done; \
	echo "STUDY_3X_ISOLATED_PARITY_PASS=1"

clean:
	@rm -rf __pycache__
	@rm -f *.pyc *.pyo
