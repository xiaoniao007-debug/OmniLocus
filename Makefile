CXX ?= g++
CXXFLAGS = -O3 -std=c++20 -fopenmp -Iinclude

# Point HMMER_PREFIX to a HMMER3 install (lib/libhmmer.a + include/) or set PYH to pyhmmer.libs
HMMER_PREFIX ?= /usr/local
ifdef PYH
HMM_INC = -I$(PYH)/include/libhmmer -I$(PYH)/include/libeasel
HMM_LIB = -L$(PYH) -Wl,-rpath,$(PYH) -llibhmmer -llibeasel -lm -lz
else
HMM_INC = -I$(HMMER_PREFIX)/include -I$(HMMER_PREFIX)/include/hmmer -I$(HMMER_PREFIX)/include/easel
HMM_LIB = -L$(HMMER_PREFIX)/lib -lhmmer -leasel -lm -lz
endif
Z_LIB = -lz

ENABLE_CUDA ?= 0
NVCC ?= nvcc
CUDA_ARCH ?= sm_80
CUDA_LIB_DIR ?= $(shell dirname $$(command -v $(NVCC) 2>/dev/null || echo /usr/local/cuda/bin/nvcc))/../lib

LIB_OBJS = build/prefilter_simd.o build/backend_factory.o build/dynamic_profile.o build/rule_engine.o \
           build/macsyfinder_loader.o build/system_registry.o build/orf_provider.o \
           build/hmm_scanner.o build/region_annotator.o build/output_writer.o

ifeq ($(ENABLE_CUDA),1)
CXXFLAGS += -DOMNILOCUS_ENABLE_CUDA=1
LIB_OBJS += build/prefilter_cuda.o
HMM_LIB += -L$(CUDA_LIB_DIR) -Wl,-rpath,$(CUDA_LIB_DIR) -lcudart
endif

all: build/omnilocus build/test_simd_msv build/test_rule_engine build/test_io_and_regression build/test_macsyfinder build/test_cli_config build/test_edge_io_cli build/test_edge_scanner build/test_edge_rules build/test_backend_config build/test_features

build/%.o: src/%.cpp
	mkdir -p build
	$(CXX) $(CXXFLAGS) $(HMM_INC) -c $< -o $@

build/prefilter_cuda.o: src/prefilter_cuda.cu
	mkdir -p build
	$(NVCC) -O3 -std=c++17 -arch=$(CUDA_ARCH) -DOMNILOCUS_ENABLE_CUDA=1 -Iinclude $(HMM_INC) -c $< -o $@

build/omnilocus: src/main.cpp $(LIB_OBJS)
	$(CXX) $(CXXFLAGS) $(HMM_INC) $^ -o $@ $(HMM_LIB)

build/test_simd_msv: tests/test_simd_msv.cpp build/prefilter_simd.o
	$(CXX) $(CXXFLAGS) $(HMM_INC) $^ -o $@ $(HMM_LIB)

build/test_rule_engine: tests/test_rule_engine.cpp build/rule_engine.o build/macsyfinder_loader.o build/dynamic_profile.o
	$(CXX) $(CXXFLAGS) $^ -o $@

build/test_io_and_regression: tests/test_io_and_regression.cpp $(LIB_OBJS)
	$(CXX) $(CXXFLAGS) $(HMM_INC) $^ -o $@ $(HMM_LIB)

build/test_macsyfinder: tests/test_macsyfinder.cpp build/rule_engine.o build/macsyfinder_loader.o build/dynamic_profile.o
	$(CXX) $(CXXFLAGS) $^ -o $@

build/test_cli_config: tests/test_cli_config.cpp build/system_registry.o build/rule_engine.o build/macsyfinder_loader.o build/dynamic_profile.o
	$(CXX) $(CXXFLAGS) $^ -o $@

build/test_edge_io_cli: tests/test_edge_io_cli.cpp build/orf_provider.o build/output_writer.o build/system_registry.o build/rule_engine.o build/macsyfinder_loader.o build/dynamic_profile.o
	$(CXX) $(CXXFLAGS) $^ -o $@ $(Z_LIB)

build/test_edge_scanner: tests/test_edge_scanner.cpp build/hmm_scanner.o build/prefilter_simd.o
	$(CXX) $(CXXFLAGS) $(HMM_INC) $^ -o $@ $(HMM_LIB)

build/test_edge_rules: tests/test_edge_rules.cpp build/rule_engine.o build/macsyfinder_loader.o build/dynamic_profile.o
	$(CXX) $(CXXFLAGS) $^ -o $@

ifeq ($(ENABLE_CUDA),1)
build/test_backend_config: tests/test_backend_config.cpp build/backend_factory.o build/prefilter_cuda.o build/prefilter_simd.o build/system_registry.o build/rule_engine.o build/macsyfinder_loader.o build/dynamic_profile.o
	$(CXX) $(CXXFLAGS) $(HMM_INC) $^ -o $@ $(HMM_LIB)
else
build/test_backend_config: tests/test_backend_config.cpp build/backend_factory.o build/prefilter_simd.o build/system_registry.o build/rule_engine.o build/macsyfinder_loader.o build/dynamic_profile.o
	$(CXX) $(CXXFLAGS) $(HMM_INC) $^ -o $@ $(HMM_LIB)
endif

build/test_features: tests/test_features.cpp $(LIB_OBJS)
	$(CXX) $(CXXFLAGS) $(HMM_INC) $^ -o $@ $(HMM_LIB)

test: all
	./build/test_simd_msv
	./build/test_rule_engine
	./build/test_io_and_regression
	./build/test_macsyfinder
	./build/test_cli_config
	./build/test_edge_io_cli
	./build/test_edge_scanner
	./build/test_edge_rules
	./build/test_backend_config
	./build/test_features

clean:
	rm -rf build
