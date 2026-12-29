// CPU 版 Paged Attention 单元测试（对应测试计划 CPP-T04）。
#include "llm_infra/paged_attention.hpp"

#include <cmath>
#include <stdexcept>
#include <vector>

#include "test_framework.hpp"

using llm_infra::paged_attention_decode;
using llm_infra::paged_attention_decode_online;
using llm_infra::PagedKVCache;

namespace {

// 独立的朴素参考实现：直接拿连续的 K/V 列表计算，不涉及 block table 映射。
std::vector<float> reference_attention(const std::vector<float>& query,
                                       const std::vector<std::vector<float>>& keys,
                                       const std::vector<std::vector<float>>& values) {
  const std::size_t d = query.size();
  const std::size_t n = keys.size();
  std::vector<float> out(d, 0.0f);
  if (n == 0) {
    return out;
  }
  const float scale = 1.0f / std::sqrt(static_cast<float>(d));
  std::vector<double> scores(n);
  double max_score = -1e300;
  for (std::size_t t = 0; t < n; ++t) {
    double dot = 0.0;
    for (std::size_t i = 0; i < d; ++i) {
      dot += static_cast<double>(query[i]) * static_cast<double>(keys[t][i]);
    }
    scores[t] = dot * static_cast<double>(scale);
    if (scores[t] > max_score) {
      max_score = scores[t];
    }
  }
  double denom = 0.0;
  for (std::size_t t = 0; t < n; ++t) {
    scores[t] = std::exp(scores[t] - max_score);
    denom += scores[t];
  }
  for (std::size_t t = 0; t < n; ++t) {
    const double prob = scores[t] / denom;
    for (std::size_t i = 0; i < d; ++i) {
      out[i] += static_cast<float>(prob * static_cast<double>(values[t][i]));
    }
  }
  return out;
}

}  // namespace

TEST_CASE(paged_attention_single_token_returns_value) {
  PagedKVCache cache(1, 4, 2);
  cache.write(0, 0, {1.0f, 0.0f}, {2.0f, 3.0f});
  const std::vector<int> table = {0};
  const std::vector<float> query = {0.5f, 0.5f};

  const std::vector<float> naive = paged_attention_decode(cache, table, 1, query);
  const std::vector<float> online = paged_attention_decode_online(cache, table, 1, query);
  EXPECT_NEAR(naive[0], 2.0f, 1e-6);
  EXPECT_NEAR(naive[1], 3.0f, 1e-6);
  EXPECT_NEAR(online[0], 2.0f, 1e-6);
  EXPECT_NEAR(online[1], 3.0f, 1e-6);
}

TEST_CASE(paged_attention_d1_hand_computed) {
  // head_dim = 1 时 scale = 1，softmax 权重可以直接手算
  PagedKVCache cache(1, 2, 1);
  cache.write(0, 0, {0.0f}, {1.0f});
  cache.write(0, 1, {1.0f}, {4.0f});
  const std::vector<int> table = {0};
  const std::vector<float> query = {1.0f};

  const double e = std::exp(1.0);
  const double expected = (1.0 + 4.0 * e) / (1.0 + e);
  const std::vector<float> naive = paged_attention_decode(cache, table, 2, query);
  const std::vector<float> online = paged_attention_decode_online(cache, table, 2, query);
  EXPECT_NEAR(naive[0], expected, 1e-5);
  EXPECT_NEAR(online[0], expected, 1e-5);
}

TEST_CASE(paged_attention_multi_block_with_permuted_physical_blocks) {
  // 5 个 token，block_size = 2 → 需要 3 个逻辑块；物理块顺序故意打乱：逻辑块 0->物理 2，1->物理 0，2->物理 3
  const int block_size = 2;
  const int head_dim = 3;
  PagedKVCache cache(4, block_size, head_dim);
  const std::vector<int> block_table = {2, 0, 3};

  const std::vector<std::vector<float>> keys = {
      {0.5f, -0.25f, 0.75f}, {1.0f, 0.5f, -0.5f}, {-0.75f, 0.25f, 0.5f},
      {0.25f, 0.75f, 1.0f},  {-0.5f, -1.0f, 0.25f},
  };
  const std::vector<std::vector<float>> values = {
      {1.0f, 0.0f, -1.0f}, {0.5f, 2.0f, 0.25f}, {-1.0f, 0.5f, 1.5f},
      {2.0f, -0.5f, 0.0f}, {0.25f, 1.0f, -0.75f},
  };
  for (int t = 0; t < static_cast<int>(keys.size()); ++t) {
    const int logical_block = t / block_size;
    const int phys_block = block_table[static_cast<std::size_t>(logical_block)];
    cache.write(phys_block, t % block_size, keys[static_cast<std::size_t>(t)],
                values[static_cast<std::size_t>(t)]);
  }
  const std::vector<float> query = {0.3f, -0.7f, 0.9f};

  const std::vector<float> expected =
      reference_attention(query, keys, values);
  const std::vector<float> naive =
      paged_attention_decode(cache, block_table, static_cast<int>(keys.size()), query);
  const std::vector<float> online =
      paged_attention_decode_online(cache, block_table, static_cast<int>(keys.size()), query);

  for (int i = 0; i < head_dim; ++i) {
    EXPECT_NEAR(naive[static_cast<std::size_t>(i)], expected[static_cast<std::size_t>(i)], 1e-5);
    EXPECT_NEAR(online[static_cast<std::size_t>(i)], expected[static_cast<std::size_t>(i)], 1e-5);
    EXPECT_NEAR(naive[static_cast<std::size_t>(i)], online[static_cast<std::size_t>(i)], 1e-5);
  }
}

TEST_CASE(paged_attention_partial_last_block) {
  // 最后一个块只用一半：3 个 token，block_size = 2 → 2 块，第二块只写 offset 0
  PagedKVCache cache(2, 2, 2);
  const std::vector<int> block_table = {1, 0};
  const std::vector<std::vector<float>> keys = {
      {1.0f, 0.0f}, {0.0f, 1.0f}, {0.5f, -0.5f},
  };
  const std::vector<std::vector<float>> values = {
      {3.0f, 1.0f}, {2.0f, 4.0f}, {-1.0f, 2.0f},
  };
  cache.write(1, 0, keys[0], values[0]);
  cache.write(1, 1, keys[1], values[1]);
  cache.write(0, 0, keys[2], values[2]);
  const std::vector<float> query = {0.8f, 0.2f};

  const std::vector<float> expected = reference_attention(query, keys, values);
  const std::vector<float> naive = paged_attention_decode(cache, block_table, 3, query);
  const std::vector<float> online = paged_attention_decode_online(cache, block_table, 3, query);
  for (int i = 0; i < 2; ++i) {
    EXPECT_NEAR(naive[static_cast<std::size_t>(i)], expected[static_cast<std::size_t>(i)], 1e-5);
    EXPECT_NEAR(online[static_cast<std::size_t>(i)], expected[static_cast<std::size_t>(i)], 1e-5);
  }
}

TEST_CASE(paged_attention_zero_seq_len) {
  PagedKVCache cache(2, 2, 2);
  const std::vector<int> empty_table;
  const std::vector<float> query = {1.0f, 1.0f};
  const std::vector<float> naive = paged_attention_decode(cache, empty_table, 0, query);
  const std::vector<float> online = paged_attention_decode_online(cache, empty_table, 0, query);
  EXPECT_NEAR(naive[0], 0.0f, 1e-9);
  EXPECT_NEAR(naive[1], 0.0f, 1e-9);
  EXPECT_NEAR(online[0], 0.0f, 1e-9);
  EXPECT_NEAR(online[1], 0.0f, 1e-9);
}

TEST_CASE(paged_attention_errors) {
  EXPECT_THROW(PagedKVCache(0, 2, 2), std::invalid_argument);
  EXPECT_THROW(PagedKVCache(2, 0, 2), std::invalid_argument);
  EXPECT_THROW(PagedKVCache(2, 2, 0), std::invalid_argument);

  PagedKVCache cache(2, 2, 2);
  EXPECT_THROW(cache.write(5, 0, {1.0f, 0.0f}, {1.0f, 0.0f}), std::out_of_range);
  EXPECT_THROW(cache.write(0, 2, {1.0f, 0.0f}, {1.0f, 0.0f}), std::out_of_range);
  EXPECT_THROW(cache.write(0, 0, {1.0f}, {1.0f, 0.0f}), std::invalid_argument);
  EXPECT_THROW(cache.write(0, 0, {1.0f, 0.0f}, {1.0f}), std::invalid_argument);
  EXPECT_THROW(cache.key_ptr(2, 0), std::out_of_range);
  EXPECT_THROW(cache.value_ptr(0, -1), std::out_of_range);

  const std::vector<int> table = {0, 1};
  EXPECT_THROW(paged_attention_decode(cache, table, 1, {1.0f}), std::invalid_argument);
  EXPECT_THROW(paged_attention_decode(cache, table, -1, {1.0f, 0.0f}), std::invalid_argument);
  EXPECT_THROW(paged_attention_decode(cache, {0}, 3, {1.0f, 0.0f}), std::invalid_argument);
  EXPECT_THROW(paged_attention_decode_online(cache, {0}, 3, {1.0f, 0.0f}), std::invalid_argument);
}