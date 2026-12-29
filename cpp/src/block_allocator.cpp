#include "llm_infra/block_allocator.hpp"

#include <stdexcept>
#include <string>

namespace llm_infra {
namespace {

void require_positive(int value, const char* name) {
  if (value <= 0) {
    throw std::invalid_argument(std::string(name) + " must be positive");
  }
}

}  // namespace

BlockAllocator::BlockAllocator(int num_blocks, int block_size)
    : num_blocks_(num_blocks), block_size_(block_size) {
  require_positive(num_blocks, "num_blocks");
  require_positive(block_size, "block_size");
  free_blocks_.reserve(static_cast<std::size_t>(num_blocks));
  for (int id = num_blocks - 1; id >= 0; --id) {
    free_blocks_.push_back(id);
  }
  ref_counts_.assign(static_cast<std::size_t>(num_blocks), 0);
}

int BlockAllocator::blocks_needed(int num_tokens) const {
  if (num_tokens < 0) {
    throw std::invalid_argument("num_tokens must be non-negative");
  }
  if (num_tokens == 0) {
    return 0;
  }
  return (num_tokens + block_size_ - 1) / block_size_;
}

bool BlockAllocator::can_allocate(int num_blocks) const {
  if (num_blocks < 0) {
    throw std::invalid_argument("num_blocks must be non-negative");
  }
  return num_blocks <= num_free_blocks();
}

double BlockAllocator::utilization() const {
  return static_cast<double>(num_used_blocks()) / static_cast<double>(num_blocks_);
}

int BlockAllocator::ref_count(int block_id) const {
  if (block_id < 0 || block_id >= num_blocks_) {
    throw std::out_of_range("block_id out of range");
  }
  return ref_counts_[static_cast<std::size_t>(block_id)];
}

std::vector<int> BlockAllocator::allocate(int seq_id, int num_tokens) {
  if (tables_.count(seq_id) != 0) {
    throw std::runtime_error("sequence already exists");
  }
  const int need = blocks_needed(num_tokens);
  if (need > num_free_blocks()) {
    throw std::runtime_error("out of blocks");
  }
  std::vector<int> new_blocks;
  new_blocks.reserve(static_cast<std::size_t>(need));
  for (int i = 0; i < need; ++i) {
    const int block = free_blocks_.back();
    free_blocks_.pop_back();
    ref_counts_[static_cast<std::size_t>(block)] = 1;
    new_blocks.push_back(block);
  }
  tables_[seq_id] = new_blocks;
  lens_[seq_id] = num_tokens;
  return new_blocks;
}

int BlockAllocator::blocks_to_append(int seq_id, int n) const {
  if (n < 0) {
    throw std::invalid_argument("n must be non-negative");
  }
  const auto table_it = tables_.find(seq_id);
  const auto len_it = lens_.find(seq_id);
  if (table_it == tables_.end() || len_it == lens_.end()) {
    throw std::out_of_range("unknown seq_id");
  }
  const int old_len = len_it->second;
  return blocks_needed(old_len + n) - static_cast<int>(table_it->second.size());
}

std::vector<int> BlockAllocator::append_tokens(int seq_id, int n) {
  if (n <= 0) {
    throw std::invalid_argument("n must be positive");
  }
  const int need = blocks_to_append(seq_id, n);
  if (need > num_free_blocks()) {
    throw std::runtime_error("out of blocks");
  }
  std::vector<int> new_blocks;
  new_blocks.reserve(static_cast<std::size_t>(need));
  for (int i = 0; i < need; ++i) {
    const int block = free_blocks_.back();
    free_blocks_.pop_back();
    ref_counts_[static_cast<std::size_t>(block)] = 1;
    new_blocks.push_back(block);
  }
  auto& table = tables_.at(seq_id);
  table.insert(table.end(), new_blocks.begin(), new_blocks.end());
  lens_.at(seq_id) += n;
  return new_blocks;
}

void BlockAllocator::fork(int seq_id, int new_seq_id) {
  const auto it = tables_.find(seq_id);
  if (it == tables_.end()) {
    throw std::out_of_range("unknown seq_id");
  }
  if (tables_.count(new_seq_id) != 0) {
    throw std::runtime_error("target sequence already exists");
  }
  for (const int block : it->second) {
    ++ref_counts_[static_cast<std::size_t>(block)];
  }
  tables_[new_seq_id] = it->second;  // 复制块表
  lens_[new_seq_id] = lens_.at(seq_id);
}

int BlockAllocator::free(int seq_id) {
  const auto it = tables_.find(seq_id);
  if (it == tables_.end()) {
    throw std::out_of_range("unknown seq_id");
  }
  int freed = 0;
  for (const int block : it->second) {
    --ref_counts_[static_cast<std::size_t>(block)];
    if (ref_counts_[static_cast<std::size_t>(block)] == 0) {
      free_blocks_.push_back(block);
      ++freed;
    }
  }
  tables_.erase(it);
  lens_.erase(seq_id);
  return freed;
}

const std::vector<int>& BlockAllocator::block_table(int seq_id) const {
  const auto it = tables_.find(seq_id);
  if (it == tables_.end()) {
    throw std::out_of_range("unknown seq_id");
  }
  return it->second;
}

int BlockAllocator::seq_len(int seq_id) const {
  const auto it = lens_.find(seq_id);
  if (it == lens_.end()) {
    throw std::out_of_range("unknown seq_id");
  }
  return it->second;
}

}  // namespace llm_infra