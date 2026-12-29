// Paged Attention decode kernel（单序列、单头）。
//
// 背景复习：
//   LLM 推理时 KV Cache 按固定大小的“物理块”存放，每个块能放 block_size 个 token 的 K/V。
//   一条序列的逻辑位置 pos 通过 block_table 映射到物理块：
//       phys_block = block_table[pos / block_size]
//       block_offset = pos % block_size
//   这样不同序列可以共享/复用物理块，显存不再要求连续。
//
// 本 kernel 的并行方式（教学版，简单直观）：
//   启动 1 个 block，blockDim.x = round_up_pow2(head_dim) 个线程；
//   线程 d 负责输出向量的第 d 维。对 pos = 0..seq_len-1 依次：
//     1) 每线程算局部乘积 q[d] * k[d]（d >= head_dim 的线程补 0），写入 smem[d]；
//     2) block 内树形归约求和 → score = smem[0] * 1/sqrt(head_dim)；
//     3) 用 online softmax 公式把新分数合并进运行中的 max / sum / 未归一化输出 acc：
//          new_max = max(m, score)
//          alpha   = exp(m - new_max)
//          p       = exp(score - new_max)
//          l       = l * alpha + p
//          acc     = acc * alpha + p * v[pos]
//        遍历结束后 out[d] = acc[d] / l。
//   该公式与仓库 C++/Python 版本的 online softmax 完全一致，只是遍历顺序把
//   dot(q,k) 的归约放在了 block 内并行。
#include "kernels.h"

#include <cmath>

namespace {

__device__ float block_reduce_sum(float value, float* smem, int tid) {
  smem[tid] = value;
  __syncthreads();
  const int n = blockDim.x;
  for (int stride = n / 2; stride > 0; stride >>= 1) {
    if (tid < stride) {
      smem[tid] += smem[tid + stride];
    }
    __syncthreads();
  }
  return smem[0];
}

__global__ void paged_attention_decode_kernel(const float* q, const float* k_cache,
                                              const float* v_cache, const int* block_table,
                                              int seq_len, int block_size, int head_dim,
                                              float* out) {
  extern __shared__ float smem[];
  const int d = threadIdx.x;
  const bool active = d < head_dim;
  const float q_val = active ? q[d] : 0.0f;
  const float scale = rsqrtf(static_cast<float>(head_dim));

  float running_max = -INFINITY;
  float running_sum = 0.0f;
  float acc = 0.0f;

  for (int pos = 0; pos < seq_len; ++pos) {
    const int logical_block = pos / block_size;
    const int block_offset = pos % block_size;
    const int phys_block = block_table[logical_block];
    const long base = (static_cast<long>(phys_block) * block_size + block_offset) * head_dim;

    const float prod = active ? q_val * k_cache[base + d] : 0.0f;
    const float dot = block_reduce_sum(prod, smem, d);
    __syncthreads();  // 确保所有线程都读完 smem[0] 后再进入下一轮复用 smem

    if (active) {
      const float score = dot * scale;
      const float new_max = fmaxf(running_max, score);
      const float alpha = expf(running_max - new_max);
      const float p = expf(score - new_max);
      running_sum = running_sum * alpha + p;
      acc = acc * alpha + p * v_cache[base + d];
      running_max = new_max;
    }
  }

  if (active) {
    out[d] = (running_sum > 0.0f) ? acc / running_sum : 0.0f;
  }
}

int next_power_of_two(int x) {
  int p = 1;
  while (p < x) p <<= 1;
  return p;
}

}  // namespace

void launch_paged_attention_decode(const float* q, const float* k_cache, const float* v_cache,
                                   const int* block_table, int seq_len, int block_size,
                                   int head_dim, float* out) {
  if (seq_len <= 0) return;
  const int threads = next_power_of_two(head_dim);
  const size_t smem_bytes = static_cast<size_t>(threads) * sizeof(float);
  paged_attention_decode_kernel<<<1, threads, smem_bytes>>>(q, k_cache, v_cache, block_table,
                                                            seq_len, block_size, head_dim, out);
  CUDA_CHECK(cudaGetLastError());
}