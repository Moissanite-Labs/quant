CC ?= gcc
CFLAGS_COMMON = -std=c11 -Wall -Wextra -Werror -Wpedantic -fno-fast-math -ffp-contract=off
CFLAGS_OPT = $(CFLAGS_COMMON) -O2
CFLAGS_ASAN = $(CFLAGS_COMMON) -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer
LDFLAGS = -lm

TARGET = nvfp4_fouroversix_braid
TARGET_ASAN = nvfp4_fouroversix_braid_asan

.PHONY: all opt asan clean

all: opt asan

opt: $(TARGET)

asan: $(TARGET_ASAN)

$(TARGET): nvfp4_fouroversix_braid.c
	$(CC) $(CFLAGS_OPT) -o $@ $< $(LDFLAGS)

$(TARGET_ASAN): nvfp4_fouroversix_braid.c
	$(CC) $(CFLAGS_ASAN) -o $@ $< $(LDFLAGS)

clean:
	rm -f $(TARGET) $(TARGET_ASAN)
