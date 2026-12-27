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
else
  SENSE_FLAGS := -DHAVE_M1MAX_SENSE=0
  SENSE_SRCS :=
  SENSE_DEPS :=
endif

CXXFLAGS := -std=c++17 -O3 -Wall -Wextra -Werror -fobjc-arc -DACCELERATE_NEW_LAPACK $(SENSE_FLAGS)
FRAMEWORKS := -framework Foundation -framework CoreML -framework Metal -framework Accelerate -framework IOKit

.PHONY: all clean

all: bin/ane_runner bin/dory_loop_and_gpu_bench bin/wave5_braided_layer

# Core ML runner used by the Python scripts. It carries its own telemetry code.
bin/ane_runner: src/ane_runner.mm
	@mkdir -p bin
	$(CXX) -std=c++17 -O3 -fobjc-arc $< -framework Foundation -framework CoreML -framework CoreVideo -framework IOSurface -framework Metal -framework IOKit -o $@

bin/dory_loop_and_gpu_bench: src/dory_loop_and_gpu_bench.mm src/sense_compat.h $(SENSE_DEPS)
	@mkdir -p bin
	$(CXX) $(CXXFLAGS) src/dory_loop_and_gpu_bench.mm $(SENSE_SRCS) $(FRAMEWORKS) -o $@

bin/wave5_braided_layer: src/wave5_braided_layer.mm src/sense_compat.h $(SENSE_DEPS)
	@mkdir -p bin
	$(CXX) $(CXXFLAGS) src/wave5_braided_layer.mm $(SENSE_SRCS) $(FRAMEWORKS) -o $@

clean:
	rm -rf bin models
