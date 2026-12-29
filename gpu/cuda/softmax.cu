// 行 softmax kernel：每行一个 block。
// 思路（数值稳定版）：
//   1) 每个线程跨步扫描整行，求局部最大值 → block 内树形归约得到整行最大值 max；
//   2) 每个线程计算 exp(x - max) 并写回输出，同时累加局部和 → 树形归约得到 sum；
//   3) 每个线程把自己的元素除以 sum。
// 减去最大值是为了避免 exp(x) 在 x 较大时溢出成 inf。
#include "kernels.h"

#include <cfloat>

namespace {

constexpr int kBlock = 256;  // 必须是 2 的幂，方便树形归约

__global__ void row_softmax_kernel(const float* in, float* out, int cols) {
  const int row = blockIdx.x;
  const float* x = in + static_cast<long>(row) * cols;
  float* y = out + static_cast<long>(row) * cols;

  __shared__ float smem[kBlock];

  // 1) 求最大值
  float local_max = -FLT_MAX;
  for (int i = threadIdx.x; i < cols; i += kBlock) {
    local_max = fmaxf(local_max, x[i]);
  }
  smem[threadIdx.x] = local_max;
  __syncthreads();
  for (int stride = kBlock / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      smem[threadIdx.x] = fmaxf(smem[threadIdx.x], smem[threadIdx.x + stride]);
    }
    __syncthreads();
  }
  const float row_max = smem[0];
  __syncthreads();  // 读完 smem[0] 再复用共享内存

  // 2) exp(x - max) 并求和
  float local_sum = 0.0f;
  for (int i = threadIdx.x; i < cols; i += kBlock) {
    const float e = expf(x[i] - row_max);
    y[i] = e;
    local_sum += e;
  }
  smem[threadIdx.x] = local_sum;
  __syncthreads();
  for (int stride = kBlock / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      smem[threadIdx.x] += smem[threadIdx.x + stride];
    }
    __syncthreads();
  }
  const float inv_sum = 1.0f / smem[0];
  __syncthreads();

  // 3) 归一化
  for (int i = threadIdx.x; i < cols; i += kBlock) {
    y[i] *= inv_sum;
  }
}

}  // namespace

void launch_row_softmax(const float* in, float* out, int rows, int cols) {
  if (rows <= 0 || cols <= 0) return;
  row_softmax_kernel<<<rows, kBlock>>>(in, out, cols);
  CUDA_CHECK(cudaGetLastError());
}