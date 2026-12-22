# Host (x86) simulation build -- see host_main.cc
#   make -j16          build ./build/host_sim
#   make run           run all 5 public samples
#   make prof          run 1 sample with per-op profile
ROOT   := $(abspath ../..)
SW     := $(ROOT)/Platform/sw
TFLM   := $(ROOT)/tflite-micro
B      := build
SRC    := $(B)/src
OBJ    := $(B)/obj

CXX    := g++
CC     := gcc
DEFS   := -DHOST_SIM -DTFLM_MODEL_ENABLED=1 -DMODEL_NAME=\"bert_medium_int8.tflite\" \
          -DTENSOR_ARENA_SIZE=18000000
OPT    ?= -O2
CFLAGS_COMMON := $(OPT) -g -ffunction-sections -fdata-sections -MMD -MP -w $(DEFS)
CXXFLAGS := $(CFLAGS_COMMON) -std=c++17 -fno-rtti -fno-exceptions -fpermissive
CFLAGS   := $(CFLAGS_COMMON) -std=c11
INC := -I$(SW) -I$(SW)/app -I$(SW)/project -I$(B)/gen -I$(SRC) \
       -I$(SRC)/third_party/flatbuffers/include -I$(SRC)/third_party/gemmlowp \
       -I$(SRC)/third_party/ruy

PATCHES := $(shell find $(SW)/tflm_patches -type f)
STAMP   := $(B)/src.stamp

# TFLM sources (same filter as Platform/sw/Makefile)
TFLM_SRCS = $(shell find $(SRC)/tensorflow -name "*.cc" 2>/dev/null | \
              grep -vE "_test.cc|_benchmark.cc|arc_mli|ethosu|/tools/|/examples/|fft2d|debug_log.cc|all_ops_resolver.cc|test_helper")
TFLM_OBJS = $(patsubst $(SRC)/%.cc,$(OBJ)/tflm/%.o,$(TFLM_SRCS))

PROJ_SRCS := $(filter-out %/platform_test.cc %/proj_menu.cc,$(wildcard $(SW)/project/*.cc))
APP_SRCS  := $(SW)/app/model_io.cc $(SW)/models/bert_stream_fe_profile.cc \
             $(PROJ_SRCS) host_main.cc npu_model.cc
APP_OBJS  := $(patsubst %.cc,$(OBJ)/app/%.o,$(notdir $(APP_SRCS)))
vpath %.cc $(sort $(dir $(APP_SRCS)))

all: $(STAMP)
	@$(MAKE) --no-print-directory $(B)/host_sim

$(STAMP): $(PATCHES)
	@mkdir -p $(SRC)
	rsync -a $(TFLM)/tensorflow $(TFLM)/third_party $(SRC)/
	rsync -a $(SW)/tflm_patches/ $(SRC)/
	@touch $@

# Same model as the board build (MODEL_FILE in Platform/sw/project.mk).
# model_data.o is rebuilt every time so switching models needs no clean.
MODEL ?= $(SW)/models/$(strip $(shell sed -n 's/^MODEL_FILE *:= *//p' $(SW)/project.mk))
.PHONY: FORCE
FORCE:
$(OBJ)/model_data.o: FORCE

$(B)/gen/model_data.h:
	@mkdir -p $(B)/gen
	printf '#pragma once\n#include <stdint.h>\n#ifdef __cplusplus\nextern "C" {\n#endif\nextern const uint8_t g_model[];\nextern const int g_model_len;\n#ifdef __cplusplus\n}\n#endif\n' > $@

$(OBJ)/model_data.o: $(MODEL)
	@mkdir -p $(OBJ)
	printf '.section .rodata\n.global g_model\n.balign 16\ng_model:\n.incbin "%s"\n.global g_model_len\n.balign 4\ng_model_len: .long %d\n' $(MODEL) $$(stat -c %s $(MODEL)) > $(B)/model_data.S
	$(CC) -c $(B)/model_data.S -o $@

$(OBJ)/tflm/%.o: $(SRC)/%.cc
	@mkdir -p $(dir $@)
	@$(CXX) $(CXXFLAGS) $(INC) -c $< -o $@

$(OBJ)/app/%.o: %.cc $(B)/gen/model_data.h
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) $(INC) -c $< -o $@

$(B)/libtflm.a: $(TFLM_OBJS)
	@rm -f $@
	@ar rcs $@ $^

$(B)/host_sim: $(APP_OBJS) $(OBJ)/model_data.o $(B)/libtflm.a
	$(CXX) -o $@ $(APP_OBJS) $(OBJ)/model_data.o $(B)/libtflm.a -Wl,--gc-sections -lm

# host_sim with every NPU launch also run on the Verilated RTL (rtl_cosim.cc):
#   make cosim && HOST_SAMPLE=0 ./build/host_cosim
HW   := $(ROOT)/Platform/hw/srcs
VLR  := $(shell verilator --getenv VERILATOR_ROOT 2>/dev/null)
VLIB := $(B)/vl/VNPU__ALL.a
$(VLIB): $(wildcard $(HW)/npu_*.v) $(HW)/NPU.v ../hw_sim/vl/dsp48e1_stub.v
	verilator --cc --build -O3 --x-assign fast -Wno-fatal -Wno-lint -Wno-TIMESCALEMOD -CFLAGS "-O2" \
	  --top-module NPU --Mdir $(B)/vl $^ > $(B)/vl.log 2>&1
$(B)/host_cosim: all $(VLIB) rtl_cosim.cc npu_model.cc
	$(CXX) $(CXXFLAGS) -DNPU_COSIM $(INC) -c npu_model.cc -o $(OBJ)/npu_model_cosim.o
	$(CXX) -O2 -std=c++17 -w -I$(B)/vl -I$(VLR)/include -I$(SW)/project -I$(SW)/app -c rtl_cosim.cc -o $(OBJ)/rtl_cosim.o
	$(CXX) -O2 -w -I$(VLR)/include -c $(VLR)/include/verilated.cpp -o $(OBJ)/verilated.o
	$(CXX) -no-pie -o $@ $(filter-out %/npu_model.o,$(APP_OBJS)) $(OBJ)/npu_model_cosim.o $(OBJ)/rtl_cosim.o \
	  $(OBJ)/verilated.o $(VLIB) $(OBJ)/model_data.o $(B)/libtflm.a -Wl,--gc-sections -lm
cosim: $(B)/host_cosim

run: all
	./$(B)/host_sim

prof: all
	./$(B)/host_sim 1 -p

clean:
	rm -rf $(B)

-include $(shell find $(OBJ) -name "*.d" 2>/dev/null)
.PHONY: all cosim run prof clean
