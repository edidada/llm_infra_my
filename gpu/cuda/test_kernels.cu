// 主机端测试：依次运行三个 kernel，与 CPU 参考实现比较，打印 PASS/FAIL 并返回退出码。
#include "kernels.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
#include <vector>

namespace {

constexpr float kTol = 1e-4f;

bool g_all_pass = true;

std::vector<float> random_floats(size_t n, unsigned seed, float lo = -2.0f, float hi = 2.0f) {
  std::mt19937 gen(seed);
  std::uniform_real_distribution<float> dist(lo, hi);
  std::vector<float> v(n);
  for (auto& x : v) x = dist(gen);
  return v;
}

void report(const char* name, float max_err) {
  const bool pass = std::isfinite(max_err) && max_err < kTol;
  std::printf("[%s] %s  max_abs_err=%.6g\n", pass ? "PASS" : "FAIL", name,
              static_cast<double>(max_err));
  if (!pass) g_all_pass = false;
}

void test_vector_add() {
  const int n = 1 + 4096 + 7;  // 非整齐大小，顺便验证 grid-stride 边界
  auto a = random_floats(n, 1);
  auto b = random_floats(n, 2);
  std::vector<float> c(n, 0.0f);

  float *d_a = nullptr, *d_b = nullptr, *d_c = nullptr;
  CUDA_CHECK(cudaMalloc(&d_a, n * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_b, n * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_c, n * sizeof(float)));
  CUDA_CHECK(cudaMemcpy(d_a, a.data(), n * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_b, b.data(), n * sizeof(float), cudaMemcpyHostToDevice));

  launch_vector_add(d_a, d_b, d_c, n);
  CUDA_CHECK(cudaDeviceSynchronize());
  CUDA_CHECK(cudaMemcpy(c.data(), d_c, n * sizeof(float), cudaMemcpyDeviceToHost));

  float max_err = 0.0f;
  for (int i = 0; i < n; ++i) {
    max_err = std::fmax(max_err, std::fabs(c[i] - (a[i] + b[i])));
  }
  report("vector_add", max_err);

  CUDA_CHECK(cudaFree(d_a));
  CUDA_CHECK(cudaFree(d_b));
  CUDA_CHECK(cudaFree(d_c));
}

void test_row_softmax() {
  const int rows = 5;
  const int cols = 1 + 300;  // cols 大于 block 线程数，覆盖跨步循环
  auto in = random_floats(static_cast<size_t>(rows) * cols, 3, -4.0f, 4.0f);
  std::vector<float> out(in.size(), 0.0f);

  float* d_in = nullptr;
  float* d_out = nullptr;
  CUDA_CHECK(cudaMalloc(&d_in, in.size() * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_out, in.size() * sizeof(float)));
  CUDA_CHECK(cudaMemcpy(d_in, in.data(), in.size() * sizeof(float), cudaMemcpyHostToDevice));

  launch_row_softmax(d_in, d_out, rows, cols);
  CUDA_CHECK(cudaDeviceSynchronize());
  CUDA_CHECK(cudaMemcpy(out.data(), d_out, out.size() * sizeof(float), cudaMemcpyDeviceToHost));

  float max_err = 0.0f;
  for (int r = 0; r < rows; ++r) {
    const float* x = in.data() + static_cast<size_t>(r) * cols;
    const float* y = out.data() + static_cast<size_t>(r) * cols;
    float row_max = -std::numeric_limits<float>::infinity();
    for (int c = 0; c < cols; ++c) row_max = std::fmax(row_max, x[c]);
    double sum = 0.0;
    for (int c = 0; c < cols; ++c) sum += std::exp(static_cast<double>(x[c] - row_max));
    for (int c = 0; c < cols; ++c) {
      const float expected = static_cast<float>(std::exp(static_cast<double>(x[c] - row_max)) / sum);
      max_err = std::fmax(max_err, std::fabs(y[c] - expected));
    }
  }
  report("row_softmax", max_err);

  CUDA_CHECK(cudaFree(d_in));
  CUDA_CHECK(cudaFree(d_out));
}

void test_paged_attention_decode() {
  const int num_blocks = 8;
  const int block_size = 4;
  const int head_dim = 64;
  const int seq_len = 1 + 2 * block_size + 3;  // 11 个 token，跨 3 个物理块
  const int num_needed_blocks = (seq_len + block_size - 1) / block_size;

  auto q = random_floats(head_dim, 4);
  auto k_cache = random_floats(static_cast<size_t>(num_blocks) * block_size * head_dim, 5);
  auto v_cache = random_floats(static_cast<size_t>(num_blocks) * block_size * head_dim, 6);
  // 逻辑块打乱映射到物理块：逻辑 0→物理 5，逻辑 1→物理 1，逻辑 2→物理 7
  std::vector<int> block_table = {5, 1, 7};
  std::vector<float> out(head_dim, 0.0f);

  float *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_out = nullptr;
  int* d_bt = nullptr;
  CUDA_CHECK(cudaMalloc(&d_q, head_dim * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_k, k_cache.size() * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_v, v_cache.size() * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_out, head_dim * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_bt, block_table.size() * sizeof(int)));
  CUDA_CHECK(cudaMemcpy(d_q, q.data(), head_dim * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_k, k_cache.data(), k_cache.size() * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_v, v_cache.data(), v_cache.size() * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_bt, block_table.data(), block_table.size() * sizeof(int), cudaMemcpyHostToDevice));

  launch_paged_attention_decode(d_q, d_k, d_v, d_bt, seq_len, block_size, head_dim, d_out);
  CUDA_CHECK(cudaDeviceSynchronize());
  CUDA_CHECK(cudaMemcpy(out.data(), d_out, head_dim * sizeof(float), cudaMemcpyDeviceToHost));

  // CPU 参考实现：与仓库 C++ online softmax 版本公式一致
  const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
  std::vector<float> scores(seq_len, 0.0f);
  for (int pos = 0; pos < seq_len; ++pos) {
    const int phys = block_table[pos / block_size];
    const int off = pos % block_size;
    const size_t base = (static_cast<size_t>(phys) * block_size + off) * head_dim;
    float dot = 0.0f;
    for (int d = 0; d < head_dim; ++d) dot += q[d] * k_cache[base + d];
    scores[pos] = dot * scale;
  }
  float max_score = *std::max_element(scores.begin(), scores.end());
  double denom = 0.0;
  for (int pos = 0; pos < seq_len; ++pos) {
    scores[pos] = std::exp(scores[pos] - max_score);
    denom += scores[pos];
  }
  std::vector<float> expected(head_dim, 0.0f);
  for (int pos = 0; pos < seq_len; ++pos) {
    const int phys = block_table[pos / block_size];
    const int off = pos % block_size;
    const size_t base = (static_cast<size_t>(phys) * block_size + off) * head_dim;
    const float prob = static_cast<float>(scores[pos] / denom);
    for (int d = 0; d < head_dim; ++d) expected[d] += prob * v_cache[base + d];
  }
  float max_err = 0.0f;
  for (int d = 0; d < head_dim; ++d) {
    max_err = std::fmax(max_err, std::fabs(out[d] - expected[d]));
  }
  report("paged_attention_decode", max_err);

  CUDA_CHECK(cudaFree(d_q));
  CUDA_CHECK(cudaFree(d_k));
  CUDA_CHECK(cudaFree(d_v));
  CUDA_CHECK(cudaFree(d_out));
  CUDA_CHECK(cudaFree(d_bt));
  (void)num_needed_blocks;
}

}  // namespace

int main() {
  int device_count = 0;
  cudaError_t err = cudaGetDeviceCount(&device_count);
  if (err != cudaSuccess || device_count == 0) {
    std::fprintf(stderr, "No CUDA-capable GPU found: %s\n", cudaGetErrorString(err));
    return 2;
  }
  std::printf("CUDA device count: %d\n", device_count);

  test_vector_add();
  test_row_softmax();
  test_paged_attention_decode();

  if (g_all_pass) {
    std::printf("ALL TESTS PASSED\n");
    return 0;
  }
  std::printf("SOME TESTS FAILED\n");
  return 1;
}