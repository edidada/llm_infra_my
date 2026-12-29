# CUDA 实验代码构建文件（仅用于有 GPU 的机器，不参与 CI）
#
# 用法：
#   make ARCH=sm_80 run     # 先查 nvidia-smi --query-gpu=compute_cap --format=csv,noheader
#   make clean

NVCC ?= nvcc
ARCH ?= sm_80
NVCC_FLAGS ?= -O2 -std=c++17 -arch=$(ARCH)

SRC := vector_add.cu softmax.cu paged_attention.cu test_kernels.cu
HDR := kernels.h
TARGET := test_kernels

all: $(TARGET)

$(TARGET): $(SRC) $(HDR)
	$(NVCC) $(NVCC_FLAGS) -o $@ $(SRC)

run: $(TARGET)
	./$(TARGET)

clean:
	rm -f $(TARGET)

.PHONY: all run clean