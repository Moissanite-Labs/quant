# Builds the Core ML runner used by src/run_quant219_live_ane.py. macOS only.
CXX := clang++
CXXFLAGS := -std=c++17 -O3 -fobjc-arc
FRAMEWORKS := -framework Foundation -framework CoreML -framework CoreVideo -framework IOSurface -framework Metal -framework IOKit

.PHONY: build clean

build: bin/ane_runner

bin/ane_runner: src/ane_runner.mm
	@mkdir -p bin
	$(CXX) $(CXXFLAGS) $< $(FRAMEWORKS) -o $@

clean:
	rm -rf bin models
