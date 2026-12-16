.PHONY: numeric smoke
numeric: build/fit.so
	$(PY) -W error numeric.py

build/smoke: smoke.c encode.c lattice.c rotate.c e8.h
	mkdir -p build
	$(CC) $(CFLAGS) -O1 -g -fno-omit-frame-pointer -fsanitize=address,undefined -fno-sanitize-recover=all -no-pie $(filter %.c,$^) -lm -o $@

smoke: build/smoke
	mkdir -p results
	ASAN_OPTIONS=halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 OMP_NUM_THREADS=1 ./build/smoke > results/smoke.txt
	cat results/smoke.txt
