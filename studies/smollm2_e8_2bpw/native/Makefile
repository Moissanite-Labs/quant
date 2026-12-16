CC = gcc
PYTHON ?= python3
PY = $(PYTHON) -I -B
export CUDA_VISIBLE_DEVICES :=
export HF_HUB_OFFLINE := 1
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 1
TARGET = ../build
FLAGS = -std=c11 -O3 -march=native -Wall -Wextra -Werror -ffp-contract=off -pthread -fPIC -I.
SAN = -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer -g
CHECK = ASAN_OPTIONS=detect_leaks=0:quarantine_size_mb=8:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 LD_PRELOAD=$$($(CC) -print-file-name=libasan.so)
.PHONY: all parity sanitize bench mutants profile sanity
all: $(TARGET)/decode.so
$(TARGET)/decode_san.so: FLAGS += $(SAN)
$(TARGET)/scalar.so: FLAGS += -DSCALAR_LUT
$(TARGET)/gather.so: FLAGS += -DGATHER_LUT
$(TARGET)/decode.so $(TARGET)/decode_san.so $(TARGET)/scalar.so $(TARGET)/gather.so: decode.c controls.h polar.h planes.h
	mkdir -p $(TARGET)
	$(CC) $(FLAGS) -shared $< -lm -o $@
$(TARGET)/mutation%.so: $(TARGET)/mutation%.c controls.h polar.h planes.h
	$(CC) $(FLAGS) -shared $< -lm -o $@
parity: $(TARGET)/decode.so
	$(PY) engine.py --check
$(TARGET)/sanity: sanity.c decode.c controls.h planes.h
	mkdir -p $(TARGET)
	$(CC) $(FLAGS) $(SAN) sanity.c -lm -o $@
sanity: $(TARGET)/sanity
	$(PY) -c 'import sys; sys.path.insert(0,".."); import polar; sys.stdout.buffer.write(polar.table().tobytes())' | ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 $< > $(TARGET)/sanity.log
	cp $(TARGET)/sanity.log ../results/sanity.txt
	cat $(TARGET)/sanity.log
sanitize: $(TARGET)/decode_san.so sanity
	$(CHECK) $(PY) engine.py --sanitize
bench: $(TARGET)/decode.so
	$(PY) engine.py --time
	$(PY) native_report.py
mutants: $(TARGET)/decode.so
	PYTHON="$(PYTHON)" bash check_mutants.sh
profile: $(TARGET)/decode.so $(TARGET)/gather.so $(TARGET)/scalar.so
	$(PY) kernel_profile.py
