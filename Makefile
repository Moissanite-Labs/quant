# SPDX-License-Identifier: Apache-2.0
PYTHON ?= python3

.PHONY: help test test-3mode clean gguf gguf-oracles sanitize-gguf
GGUF_FLAGS = -std=c11 -O3 -ffp-contract=off -Wall -Wextra -Werror -pedantic
GGUF_SRC = siliquant/gguf/q4k.c siliquant/gguf/calibrate.c
GGUF_HEADERS = siliquant/gguf/half.h siliquant/gguf/q4k.h siliquant/gguf/calibrate.h
GGUF_ORACLES = harness/gguf_oracles.c

help:
	@echo "SiliQuant V2 targets:"
	@echo "  make test       Run pure-CPU V2 codec, gauge, Hadamard, Pareto BPW, and wire tests"
	@echo "  make test-3mode Run 3x -I isolated parity across -B, -O -B, and -B -W error"
	@echo "  make gguf       Build the CPU GGUF library"
	@echo "  make gguf-oracles Build the CPU library and benchmark references"
	@echo "  make sanitize-gguf Check the C11 kernels under ASan and UBSan"
	@echo "  make clean      Remove build and Python cache artifacts"

test:
	CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 $(PYTHON) -I -B tests/test_siliquant_v2_cpu.py

gguf: build/libsqgguf.so

gguf-oracles: gguf build/libgguf_oracles.so

build/libsqgguf.so: $(GGUF_SRC) $(GGUF_HEADERS)
	@mkdir -p build
	$(CC) $(GGUF_FLAGS) -fPIC -shared $(GGUF_SRC) -lm -o $@

build/libgguf_oracles.so: $(GGUF_ORACLES) siliquant/gguf/half.h
	@mkdir -p build
	$(CC) $(GGUF_FLAGS) -fPIC -shared $< -lm -o $@

sanitize-gguf:
	@mkdir -p build
	$(CC) $(GGUF_FLAGS) -g -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer \
		$(GGUF_SRC) $(GGUF_ORACLES) tests/gguf.c tests/gguf_oracles.c -lm -o build/check_gguf
	build/check_gguf

test-3mode: gguf-oracles
	@set -eu; \
	out_b="$$(mktemp)"; out_ob="$$(mktemp)"; out_we="$$(mktemp)"; \
	trap 'rm -f "$${out_b:?}" "$${out_ob:?}" "$${out_we:?}"' EXIT; \
	CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 $(PYTHON) -I -B tests/test_siliquant_v2_cpu.py > "$$out_b"; \
	CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 $(PYTHON) -I -O -B tests/test_siliquant_v2_cpu.py > "$$out_ob"; \
	CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 $(PYTHON) -I -B -W error tests/test_siliquant_v2_cpu.py > "$$out_we"; \
	cmp -s "$$out_b" "$$out_ob"; \
	cmp -s "$$out_b" "$$out_we"; \
	cat "$$out_b"; \
	for flags in '-I -B' '-I -O -B' '-I -B -W error'; do \
		CUDA_VISIBLE_DEVICES="" $(PYTHON) $$flags -m unittest discover -s tests -p 'test_*.py'; \
	done; \
	echo "R4_3X_ISOLATED_PARITY_PASS=1"

clean:
	CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 $(PYTHON) -I -B -c 'import pathlib, shutil; r = pathlib.Path("."); [shutil.rmtree(p, ignore_errors=True) for p in list(r.glob("*.egg-info")) + [r / "build", r / "dist", r / ".pytest_cache"] if p.exists()]; [shutil.rmtree(p, ignore_errors=True) for p in r.rglob("__pycache__") if ".git" not in p.parts]; [p.unlink(missing_ok=True) for ext in ("*.pyc", "*.pyo") for p in r.rglob(ext) if ".git" not in p.parts]'
