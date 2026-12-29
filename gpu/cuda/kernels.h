// CUDA 实验 kernel 的声明与统一错误检查宏。
#pragma once

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

// 所有 CUDA API 调用都包一层 CUDA_CHECK，出错时打印文件/行号并直接退出，
// 避免错误被静默吞掉导致“结果不对但程序还在跑”。
#define CUDA_CHECK(call)                                                        \
  do {                                                                          \
    cudaError_t err__ = (call);                                                 \
    if (err__ != cudaSuccess) {                                                 \
      std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,     \
                   cudaGetErrorString(err__));                                  \
      std::exit(EXIT_FAILURE);                                                  \
    }                                                                           \
  } while (0)

// c[i] = a[i] + b[i]
void launch_vector_add(const float* a, const float* b, float* c, int n);

// 对 rows x cols 的矩阵逐行做数值稳定 softmax
void launch_row_softmax(const float* in, float* out, int rows, int cols);

// 单序列单头 decode：q[head_dim], k_cache/v_cache[num_blocks, block_size, head_dim]
// block_table[>=ceil(seq_len/block_size)] 把逻辑块映射到物理块；输出 out[head_dim]
// 注意：head_dim 需为 2 的幂（block 内做树形归约），且 head_dim <= 1024。
void launch_paged_attention_decode(const float* q, const float* k_cache, const float* v_cache,
                                   const int* block_table, int seq_len, int block_size,
                                   int head_dim, float* out);