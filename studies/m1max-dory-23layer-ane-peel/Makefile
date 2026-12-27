CXX := clang++

# Portable optional detection of m1max_sense_helper (pass SENSE_DIR=/path/to/m1max_sense_helper to override).
ifndef SENSE_DIR
  ifneq ($(wildcard ../m1max_sense_helper/m1max_sense.h),)
    SENSE_DIR := ../m1max_sense_helper
  else ifneq ($(wildcard ../../04_sensors_physical_world/m1max_sense_helper/m1max_sense.h),)
    SENSE_DIR := ../../04_sensors_physical_world/m1max_sense_helper
  else
    SENSE_DIR :=
  endif
endif

ifneq ($(and $(SENSE_DIR),$(wildcard $(SENSE_DIR)/m1max_sense.h)),)
  SENSE_FLAGS := -DHAVE_M1MAX_SENSE=1 -I$(SENSE_DIR)
  SENSE_SRCS := $(SENSE_DIR)/m1max_sense.mm
  SENSE_DEPS := $(SENSE_DIR)/m1max_sense.h $(SENSE_DIR)/m1max_sense.mm
  BUILD_MODE_TAG := sense=1:$(SENSE_DIR)
else
  SENSE_FLAGS := -DHAVE_M1MAX_SENSE=0
  SENSE_SRCS :=
  SENSE_DEPS :=
  BUILD_MODE_TAG := sense=0
endif

ifneq ($(MAKECMDGOALS),clean)
  _MODE_SYNC := $(shell mkdir -p bin && printf '%s\n' '$(BUILD_MODE_TAG)' > bin/.build_mode.tmp && if [ ! -f bin/.build_mode ] || ! cmp -s bin/.build_mode bin/.build_mode.tmp; then mv bin/.build_mode.tmp bin/.build_mode; rm -f bin/ane_peel_runner; else rm -f bin/.build_mode.tmp; fi)
endif

CXXFLAGS := -std=c++17 -O3 -Wall -Wextra -Werror -fobjc-arc -DACCELERATE_NEW_LAPACK $(SENSE_FLAGS)
FRAMEWORKS := -framework Foundation -framework CoreML -framework Accelerate -framework IOKit

.PHONY: all build selftest clean

all: build

build: bin/ane_peel_runner

bin/ane_peel_runner: src/ane_peel_runner.mm src/sense_compat.h $(SENSE_DEPS) bin/.build_mode
	@mkdir -p bin
	$(CXX) $(CXXFLAGS) src/ane_peel_runner.mm $(SENSE_SRCS) $(FRAMEWORKS) -o $@

selftest: bin/ane_peel_runner
	./bin/ane_peel_runner --selftest

clean:
	rm -f bin/ane_peel_runner bin/.build_mode bin/.build_mode.tmp
	rmdir bin 2>/dev/null || true
