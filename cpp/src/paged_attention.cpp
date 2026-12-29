#include "llm_infra/paged_attention.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace llm_infra {
namespace {

void validate_attention_inputs(const PagedKVCache& cache, const std::vector<int>& block_table,
                               int seq_len, const std::vector<float>& query) {
  if (seq_len < 0) {
    throw std::invalid_argument("seq_len must be non-negative");
  }
  if (static_cast<int>(query.size()) != cache.head_dim()) {
    throw std::invalid_argument("query size must equal head_dim");
  }
  const int required_blocks = (seq_len + cache.block_size() - 1) / cache.block_size();
  if (static_cast<int>(block_table.size()) < required_blocks) {
    throw std::invalid_argument("block_table too short for seq_len");
  }
}

float dot_product(const std::vector<float>& a, const float* b, int d) {
  float sum = 0.0f;
  for (int i = 0; i < d; ++i) {
    sum += a[static_cast<std::size_t>(i)] * b[i];
  }
  return sum;
}

}  // namespace

PagedKVCache::PagedKVCache(int num_blocks, int block_size, int head_dim)
    : num_blocks_(num_blocks), block_size_(block_size), head_dim_(head_dim) {
  if (num_blocks <= 0 || block_size <= 0 || head_dim <= 0) {
    throw std::invalid_argument("num_blocks, block_size, head_dim must be positive");
  }
  const std::size_t total = static_cast<std::size_t>(num_blocks) *
                            static_cast<std::size_t>(block_size) *
                            static_cast<std::size_t>(head_dim);
  k_.assign(total, 0.0f);
  v_.assign(total, 0.0f);
}

std::size_t PagedKVCache::offset_of(int block, int offset) const {
  if (block < 0 || block >= num_blocks_) {
    throw std::out_of_range("block out of range");
  }
  if (offset < 0 || offset >= block_size_) {
    throw std::out_of_range("offset out of range");
  }
  return (static_cast<std::size_t>(block) * static_cast<std::size_t>(block_size_) +
          static_cast<std::size_t>(offset)) *
         static_cast<std::size_t>(head_dim_);
}

void PagedKVCache::write(int block, int offset, const std::vector<float>& k,
                         const std::vector<float>& v) {
  if (static_cast<int>(k.size()) != head_dim_ || static_cast<int>(v.size()) != head_dim_) {
    throw std::invalid_argument("k/v size must equal head_dim");
  }
  const std::size_t pos = offset_of(block, offset);
  for (int i = 0; i < head_dim_; ++i) {
    k_[pos + static_cast<std::size_t>(i)] = k[static_cast<std::size_t>(i)];
    v_[pos + static_cast<std::size_t>(i)] = v[static_cast<std::size_t>(i)];
  }
}

const float* PagedKVCache::key_ptr(int block, int offset) const {
  return k_.data() + offset_of(block, offset);
}

const float* PagedKVCache::value_ptr(int block, int offset) const {
  return v_.data() + offset_of(block, offset);
}

std::vector<float> paged_attention_decode(const PagedKVCache& cache,
                                          const std::vector<int>& block_table, int seq_len,
                                          const std::vector<float>& query) {
  validate_attention_inputs(cache, block_table, seq_len, query);
  const int d = cache.head_dim();
  std::vector<float> out(static_cast<std::size_t>(d), 0.0f);
  if (seq_len == 0) {
    return out;
  }
  const int block_size = cache.block_size();
  const float scale = 1.0f / std::sqrt(static_cast<float>(d));

  // 第 1 遍：计算每个 token 的缩放点积分数，并找最大值
  std::vector<float> scores(static_cast<std::size_t>(seq_len), 0.0f);
  float max_score = -std::numeric_limits<float>::infinity();
  for (int t = 0; t < seq_len; ++t) {
    const float* kptr = cache.key_ptr(block_table[static_cast<std::size_t>(t / block_size)],
                                      t % block_size);
    const float score = dot_product(query, kptr, d) * scale;
    scores[static_cast<std::size_t>(t)] = score;
    max_score = std::max(max_score, score);
  }

  // 第 2 遍：softmax（减最大值防 exp 溢出）
  float denom = 0.0f;
  for (int t = 0; t < seq_len; ++t) {
    const float weight = std::exp(scores[static_cast<std::size_t>(t)] - max_score);
    scores[static_cast<std::size_t>(t)] = weight;
    denom += weight;
  }

  // 第 3 遍：按概率加权求和 V
  for (int t = 0; t < seq_len; ++t) {
    const float prob = scores[static_cast<std::size_t>(t)] / denom;
    const float* vptr = cache.value_ptr(block_table[static_cast<std::size_t>(t / block_size)],
                                        t % block_size);
    for (int i = 0; i < d; ++i) {
      out[static_cast<std::size_t>(i)] += prob * vptr[i];
    }
  }
  return out;
}

std::vector<float> paged_attention_decode_online(const PagedKVCache& cache,
                                                 const std::vector<int>& block_table,
                                                 int seq_len,
                                                 const std::vector<float>& query) {
  validate_attention_inputs(cache, block_table, seq_len, query);
  const int d = cache.head_dim();
  std::vector<float> out(static_cast<std::size_t>(d), 0.0f);
  if (seq_len == 0) {
    return out;
  }
  const int block_size = cache.block_size();
  const float scale = 1.0f / std::sqrt(static_cast<float>(d));

  // online softmax 的三个状态量
  float running_max = -std::numeric_limits<float>::infinity();
  float running_sum = 0.0f;
  for (int t = 0; t < seq_len; ++t) {
    const int phys_block = block_table[static_cast<std::size_t>(t / block_size)];
    const int offset = t % block_size;
    const float score = dot_product(query, cache.key_ptr(phys_block, offset), d) * scale;

    // 新来一个分数 score：用公式把旧的累计结果缩放 alpha 倍后合并新权重 p
    const float new_max = std::max(running_max, score);
    const float alpha = std::exp(running_max - new_max);
    const float p = std::exp(score - new_max);
    running_sum = running_sum * alpha + p;
    running_max = new_max;

    const float* vptr = cache.value_ptr(phys_block, offset);
    for (int i = 0; i < d; ++i) {
      out[static_cast<std::size_t>(i)] =
          out[static_cast<std::size_t>(i)] * alpha + p * vptr[i];
    }
  }
  for (int i = 0; i < d; ++i) {
    out[static_cast<std::size_t>(i)] /= running_sum;
  }
  return out;
}

}  // namespace llm_infra