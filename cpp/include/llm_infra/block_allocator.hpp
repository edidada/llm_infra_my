// 分页 KV Cache 块分配器（C++ 版）：与 Python 的 PagedKVCache 语义一致。
//
// 为什么用 C++ 再写一遍？
//   推理引擎里块分配位于每个 decode step 的热路径上，vLLM 的 BlockSpaceManager
//   就是用 C++/Python 混合实现。这里用纯 C++17 标准库实现核心逻辑，方便对照 Python 版阅读。
#pragma once

#include <unordered_map>
#include <vector>

namespace llm_infra {

class BlockAllocator {
 public:
  // num_blocks / block_size 必须为正整数，否则抛 std::invalid_argument。
  BlockAllocator(int num_blocks, int block_size);

  int num_blocks() const { return num_blocks_; }
  int block_size() const { return block_size_; }

  // ceil(num_tokens / block_size)；num_tokens < 0 抛 std::invalid_argument。
  int blocks_needed(int num_tokens) const;
  // 当前空闲块是否够 num_blocks 个。
  bool can_allocate(int num_blocks) const;

  int num_free_blocks() const { return static_cast<int>(free_blocks_.size()); }
  int num_used_blocks() const { return num_blocks_ - num_free_blocks(); }
  double utilization() const;
  // 物理块引用计数（越界抛 std::out_of_range）。
  int ref_count(int block_id) const;

  // 为序列分配可容纳 num_tokens 个 token 的块，返回新分配的物理块号。
  // 序列已存在抛 std::runtime_error；块不足抛 std::runtime_error 且不改变状态。
  std::vector<int> allocate(int seq_id, int num_tokens = 0);
  // 追加 n 个 token 的容量，返回新分配块；不足时抛 std::runtime_error 且状态不变。
  std::vector<int> append_tokens(int seq_id, int n = 1);
  // 追加 n 个 token 需要的新块数（只读查询）。未知 seq 抛 std::out_of_range。
  int blocks_to_append(int seq_id, int n = 1) const;
  // 共享复制：new_seq_id 与原序列共用物理块，引用计数 +1。目标已存在抛 std::runtime_error。
  void fork(int seq_id, int new_seq_id);
  // 释放序列，返回真正回收的物理块数。未知 seq 抛 std::out_of_range。
  int free(int seq_id);

  // 只读视图（未知 seq 抛 std::out_of_range）。
  const std::vector<int>& block_table(int seq_id) const;
  int seq_len(int seq_id) const;

 private:
  int num_blocks_;
  int block_size_;
  std::vector<int> free_blocks_;              // 空闲块栈
  std::vector<int> ref_counts_;               // 每个物理块的引用计数
  std::unordered_map<int, std::vector<int>> tables_;  // seq_id -> block table
  std::unordered_map<int, int> lens_;         // seq_id -> token 数
};

}  // namespace llm_infra