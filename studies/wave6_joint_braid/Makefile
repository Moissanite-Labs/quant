PYTHON ?= python3
CC ?= cc
STRICT = -std=c11 -O3 -pedantic -Wall -Wextra -Werror -ffp-contract=off
export OPENBLAS_NUM_THREADS = 1
export OMP_NUM_THREADS = 1
export MKL_NUM_THREADS = 1
export HF_HUB_OFFLINE = 1
export CUDA_VISIBLE_DEVICES =
export WEIGHTS = 0

.PHONY: check native python
check: native python

native:
	@set -eu; d="$$(mktemp -d)"; trap 'rm -rf "$$d"' EXIT; \
	$(CC) $(STRICT) kernel.c smoke.c -lm -o "$$d/smoke"; "$$d/smoke"; \
	$(CC) $(STRICT) -fsanitize=address,undefined -fno-omit-frame-pointer \
	  -fno-sanitize-recover=all -no-pie kernel.c smoke.c -lm -o "$$d/san"; \
	ASAN_OPTIONS=detect_leaks=1 UBSAN_OPTIONS=halt_on_error=1 "$$d/san"

python:
	@set -eu; d="$$(mktemp -d)"; trap 'rm -rf "$$d"' EXIT; \
	for flags in "-B" "-O -B" "-B -W error"; do \
	  { $(PYTHON) -I $$flags verify_exact.py && \
	    $(PYTHON) -I $$flags -m unittest discover -s . -p 'test_*.py' && \
	    $(PYTHON) -I $$flags report.py --check; } > "$$d/$$flags" || exit 1; \
	  cmp "$$d/-B" "$$d/$$flags"; \
	done; cat "$$d/-B"
