// 经典入门 kernel：grid-stride 循环的向量加法 c = a + b。
// 为什么用 grid-stride？当元素个数 n 大于“网格线程总数”时，
// 每个线程用步长 stride = gridDim.x * blockDim.x 循环处理多个元素，
// 这样网格大小可以固定，而不用为了 n 很大主动申请超大 grid。
#include "kernels.h"

namespace {

__global__ void vector_add_kernel(const float* a, const float* b, float* c, int n) {
  const int stride = gridDim.x * blockDim.x;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
    c[i] = a[i] + b[i];
  }
}

}  // namespace

void launch_vector_add(const float* a, const float* b, float* c, int n) {
  if (n <= 0) return;
  const int threads = 256;
  const int blocks = (n + threads - 1) / threads;
  vector_add_kernel<<<blocks, threads>>>(a, b, c, n);
  CUDA_CHECK(cudaGetLastError());
}