# SPDX-License-Identifier: Apache-2.0
PYTHON ?= python3

.PHONY: help test test-3mode test-exact-guards clean

help:
	@echo "SiliQuant V2 targets:"
	@echo "  make e8y, test-e8y, sanitize-e8y   Build and check the packed SQ4_E8Y runtime"
	@echo "  make test       Run pure-CPU V2 codec, gauge, Hadamard, Pareto BPW, and wire tests"
	@echo "  make test-3mode Run 3x -I isolated parity across -B, -O -B, and -B -W error"
	@echo "  make clean      Remove build and Python cache artifacts"

test:
	CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 $(PYTHON) -I -B tests/test_siliquant_v2_cpu.py

test-3mode:
	@set -eu; \
	out_b="$$(mktemp)"; out_ob="$$(mktemp)"; out_we="$$(mktemp)"; \
	trap 'rm -f "$${out_b:?}" "$${out_ob:?}" "$${out_we:?}"' EXIT; \
	CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 $(PYTHON) -I -B tests/test_siliquant_v2_cpu.py > "$$out_b"; \
	CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 $(PYTHON) -I -O -B tests/test_siliquant_v2_cpu.py > "$$out_ob"; \
	CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 $(PYTHON) -I -B -W error tests/test_siliquant_v2_cpu.py > "$$out_we"; \
	cmp -s "$$out_b" "$$out_ob"; \
	cmp -s "$$out_b" "$$out_we"; \
	cat "$$out_b"; \
	echo "R4_3X_ISOLATED_PARITY_PASS=1"

test test-3mode: test-exact-guards

test-exact-guards:
	CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 $(PYTHON) -I -B tests/test_exact_guards.py

clean:
	rm -f $(E8Y_LIB)
	CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 $(PYTHON) -I -B -c 'import pathlib, shutil; r = pathlib.Path("."); [shutil.rmtree(p, ignore_errors=True) for p in list(r.glob("*.egg-info")) + [r / "build", r / "dist", r / ".pytest_cache"] if p.exists()]; [shutil.rmtree(p, ignore_errors=True) for p in r.rglob("__pycache__") if ".git" not in p.parts]; [p.unlink(missing_ok=True) for ext in ("*.pyc", "*.pyo") for p in r.rglob(ext) if ".git" not in p.parts]'

E8Y_CFLAGS = -std=c11 -O3 -Wall -Wextra -Werror -Wpedantic
E8Y_OMP ?= -fopenmp
E8Y_SRC = siliquant/sq4_e8y.c
E8Y_LIB = siliquant/libsq4e8y.so

.PHONY: e8y test-e8y sanitize-e8y
e8y: $(E8Y_LIB)

$(E8Y_LIB): $(E8Y_SRC) siliquant/sq4_e8y.h
	$(CC) $(E8Y_CFLAGS) $(E8Y_OMP) -fPIC -shared $< -lm -o $@

test-e8y: e8y
	mkdir -p build
	$(CC) $(E8Y_CFLAGS) $(E8Y_OMP) $(E8Y_SRC) tests/test_sq4_e8y.c -lm -o build/test_sq4_e8y_cpu
	./build/test_sq4_e8y_cpu
	CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 $(PYTHON) -I -B tests/test_sq4_e8y.py
	CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 $(PYTHON) -I -B tests/test_bench_sq4_e8y.py

sanitize-e8y:
	mkdir -p build
	$(CC) $(E8Y_CFLAGS) -g -fno-omit-frame-pointer -fsanitize=address,undefined \
		$(E8Y_SRC) tests/test_sq4_e8y.c -lm -o build/test_sq4_e8y
	ASAN_OPTIONS=detect_leaks=1 UBSAN_OPTIONS=halt_on_error=1 ./build/test_sq4_e8y

.PHONY: e8y-bundle
e8y-bundle:
	mkdir -p build/e8y
	cp siliquant/siliquant_e8y_runtime.py siliquant/sq4_e8y_triton.py \
		$(E8Y_SRC) siliquant/sq4_e8y.h build/e8y/
