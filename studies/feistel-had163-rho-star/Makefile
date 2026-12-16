# SPDX-License-Identifier: Apache-2.0
# CPU-only C11 build, exact self-tests, and ASan/UBSan verification.
# Builds into /tmp/siliquant_feistel_had163_build so the source tree stays 0-ELF, 0-__pycache__.

SHELL := /bin/bash
CC ?= gcc
BUILD_DIR := /tmp/siliquant_feistel_had163_build

CFLAGS := -std=c11 -O2 -Wall -Wextra -Werror -pedantic-errors
ASAN_CFLAGS := -std=c11 -O2 -Wall -Wextra -Werror -pedantic-errors -fsanitize=address,undefined -fno-sanitize-recover=all

.PHONY: all compile-cpu compile-asan test-cpu test-asan clean

all: test-cpu test-asan

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

compile-cpu: $(BUILD_DIR)
	CUDA_VISIBLE_DEVICES="" $(CC) $(CFLAGS) feistel_trellis_bench.c -lm -o $(BUILD_DIR)/feistel_trellis_bench

compile-asan: $(BUILD_DIR)
	CUDA_VISIBLE_DEVICES="" $(CC) $(ASAN_CFLAGS) feistel_trellis_bench.c -lm -o $(BUILD_DIR)/feistel_trellis_bench_asan

test-cpu: compile-cpu
	CUDA_VISIBLE_DEVICES="" $(BUILD_DIR)/feistel_trellis_bench

test-asan: compile-asan
	CUDA_VISIBLE_DEVICES="" ASAN_OPTIONS=detect_leaks=1:halt_on_error=1:abort_on_error=1 UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 $(BUILD_DIR)/feistel_trellis_bench_asan 2> $(BUILD_DIR)/asan_stderr.txt
	test ! -s $(BUILD_DIR)/asan_stderr.txt

clean:
	@bd="$(BUILD_DIR)"; \
	test -n "$${bd:?BUILD_DIR must be non-empty}" && test "$${bd}" != "/"; \
	rm -f "$${bd:?}/feistel_trellis_bench" "$${bd:?}/feistel_trellis_bench_asan" "$${bd:?}/asan_stderr.txt"; \
	rm -rf __pycache__; \
	if [ -d "$${bd:?}" ]; then rmdir "$${bd:?}" 2>/dev/null || true; fi
