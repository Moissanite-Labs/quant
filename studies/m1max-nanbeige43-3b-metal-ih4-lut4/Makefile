# Makefile for Nanbeige4.3-3B Live Apple M1 Max Metal IH-4 vs LUT4 Study
# Zero binaries are placed inside this study directory; compiled binaries go to ../bin/.
#
# Portable telemetry:
#   - Auto-detects m1max_sense_helper if present locally or in a sibling checkout.
#   - Pass SENSE_DIR=/path/to/m1max_sense_helper to enable live IOReport/AppleSMC counters.
#   - Compiles each telemetry mode to its own mode-tagged binary in $(BIN_DIR) and syncs
#     $(TARGET) by byte comparison (cmp -s), avoiding 1-second timestamp races on macOS
#     GNU Make 3.81 when switching SENSE_DIR back-to-back without make clean.

CXX := clang++
BIN_DIR ?= ../bin
TARGET := $(BIN_DIR)/nanbeige_metal_ih4_lut4

ifndef SENSE_DIR
  ifneq ($(wildcard ../m1max_sense_helper/m1max_sense.h),)
    SENSE_DIR := ../m1max_sense_helper
  else ifneq ($(wildcard ../../04_sensors_physical_world/m1max_sense_helper/m1max_sense.h),)
    SENSE_DIR := ../../04_sensors_physical_world/m1max_sense_helper
  else ifneq ($(wildcard ../../../sense/tests/m1max_portals/m1max_sense_helper/m1max_sense.h),)
    SENSE_DIR := ../../../sense/tests/m1max_portals/m1max_sense_helper
  endif
endif

BASE_CXXFLAGS := -std=c++17 -O3 -Wall -Wextra -Werror -fobjc-arc
BASE_LDFLAGS  := -framework Foundation -framework Metal

ifneq ($(wildcard $(SENSE_DIR)/m1max_sense.h),)
  SENSE_TAG  := sense1
  SENSE_MODE := 1:$(SENSE_DIR)
  CXXFLAGS := $(BASE_CXXFLAGS) -DHAVE_M1MAX_SENSE=1 -I$(SENSE_DIR)
  LDFLAGS  := $(BASE_LDFLAGS) -framework CoreFoundation -framework IOKit -lIOReport
  SENSE_SRCS := $(SENSE_DIR)/m1max_sense.mm
  SENSE_DEPS := $(SENSE_DIR)/m1max_sense.mm $(SENSE_DIR)/m1max_sense.h
else
  SENSE_TAG  := sense0
  SENSE_MODE := 0:none
  CXXFLAGS := $(BASE_CXXFLAGS) -DHAVE_M1MAX_SENSE=0
  LDFLAGS  := $(BASE_LDFLAGS)
  SENSE_SRCS :=
  SENSE_DEPS :=
endif

MODE_HASH := $(shell printf '%s' '$(SENSE_MODE)' | cksum | awk '{print $$1}')
MODE_BIN  := $(BIN_DIR)/nanbeige_metal_ih4_lut4.$(SENSE_TAG)_$(MODE_HASH)

.PHONY: all build selftest verify clean _sync_target

all: build

$(BIN_DIR):
	mkdir -p $(BIN_DIR)

$(MODE_BIN): src/nanbeige_metal_ih4_lut4.mm $(SENSE_DEPS) | $(BIN_DIR)
	$(CXX) $(CXXFLAGS) -o $@ src/nanbeige_metal_ih4_lut4.mm $(SENSE_SRCS) $(LDFLAGS)

$(TARGET): $(MODE_BIN) _sync_target
	@if ! cmp -s '$(MODE_BIN)' '$@' 2>/dev/null; then cp -f '$(MODE_BIN)' '$@'; fi

build: $(TARGET)
ifeq ($(SENSE_TAG),sense0)
	@echo "WARNING: built without m1max_sense_helper; bench_44l and bench_shapes will refuse to run. Pass SENSE_DIR=." >&2
endif

selftest: build
	$(TARGET) selftest

verify:
	./r4.sh

clean:
	rm -f $(TARGET) $(BIN_DIR)/nanbeige_metal_ih4_lut4.sense*
