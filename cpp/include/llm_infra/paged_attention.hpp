// CPU 版 Paged Attention（单头 decode，教学实现）。
//
// PagedAttention 要解决两件事（对应 vLLM 论文的核心）：
//   1. KV Cache 不连续存放：按固定大小的物理块存储，用 block table 把逻辑位置映射到物理块；
//   2. 注意力计算时按 block table 逐 token 取 K/V 做 scaled dot-product attention。
//
// 本文件提供两个实现：
//   - paged_attention_decode        : 朴素两遍法（先算全部 score 再 softmax 加权求和）
//   - paged_attention_decode_online : 分块 online softmax（FlashAttention/FlashDecoding 思想），
//                                     一遍扫描即可得到相同结果，不需要保存完整 scores 数组。
#pragma once

#include <cstddef>
#include <vector>

namespace llm_infra {

// 分页 KV Cache 的数值存储：形状 [num_blocks][block_size][head_dim]，单层单头。
class PagedKVCache {
 public:
  // 任一参数 <= 0 抛 std::invalid_argument。
  PagedKVCache(int num_blocks, int block_size, int head_dim);

  int num_blocks() const { return num_blocks_; }
  int block_size() const { return block_size_; }
  int head_dim() const { return head_dim_; }

  // 写入一个 token 的 K/V 向量。
  // block / offset 越界抛 std::out_of_range；向量长度不等于 head_dim 抛 std::invalid_argument。
  void write(int block, int offset, const std::vector<float>& k, const std::vector<float>& v);

  // 获取 (block, offset) 处 K / V 的起始指针（越界抛 std::out_of_range）。
  const float* key_ptr(int block, int offset) const;
  const float* value_ptr(int block, int offset) const;

 private:
  std::size_t offset_of(int block, int offset) const;

  int num_blocks_;
  int block_size_;
  int head_dim_;
  std::vector<float> k_;
  std::vector<float> v_;
};

// 朴素版单头 decode 注意力：返回长度 head_dim 的输出向量。
// seq_len == 0 返回全 0 向量；参数非法抛 std::invalid_argument。
std::vector<float> paged_attention_decode(const PagedKVCache& cache,
                                          const std::vector<int>& block_table, int seq_len,
                                          const std::vector<float>& query);

// 分块 online softmax 版：逐 token 维护 running_max / running_sum / acc，
// 数值结果与朴素版一致（误差在 1e-5 量级内）。
std::vector<float> paged_attention_decode_online(const PagedKVCache& cache,
                                                 const std::vector<int>& block_table,
                                                 int seq_len,
                                                 const std::vector<float>& query);

}  // namespace llm_infra