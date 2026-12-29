// BlockAllocator 单元测试（对应测试计划 CPP-T01）。
#include "llm_infra/block_allocator.hpp"

#include <stdexcept>
#include <vector>

#include "test_framework.hpp"

using llm_infra::BlockAllocator;

TEST_CASE(block_allocator_allocate_and_stats) {
  BlockAllocator allocator(4, 4);
  EXPECT_EQ(allocator.blocks_needed(0), 0);
  EXPECT_EQ(allocator.blocks_needed(1), 1);
  EXPECT_EQ(allocator.blocks_needed(4), 1);
  EXPECT_EQ(allocator.blocks_needed(5), 2);
  EXPECT_TRUE(allocator.can_allocate(4));
  EXPECT_FALSE(allocator.can_allocate(5));

  const std::vector<int> blocks = allocator.allocate(1, 5);
  EXPECT_EQ(static_cast<int>(blocks.size()), 2);
  EXPECT_EQ(allocator.seq_len(1), 5);
  EXPECT_EQ(static_cast<int>(allocator.block_table(1).size()), 2);
  EXPECT_EQ(allocator.num_used_blocks(), 2);
  EXPECT_EQ(allocator.num_free_blocks(), 2);
  EXPECT_NEAR(allocator.utilization(), 0.5, 1e-9);
  EXPECT_EQ(allocator.ref_count(blocks[0]), 1);
}

TEST_CASE(block_allocator_append_crosses_block_boundary) {
  BlockAllocator allocator(4, 4);
  allocator.allocate(7, 4);  // 正好 1 块
  EXPECT_EQ(static_cast<int>(allocator.block_table(7).size()), 1);

  std::vector<int> added = allocator.append_tokens(7, 1);  // 4 -> 5 跨块
  EXPECT_EQ(static_cast<int>(added.size()), 1);
  EXPECT_EQ(allocator.seq_len(7), 5);
  EXPECT_EQ(static_cast<int>(allocator.block_table(7).size()), 2);

  added = allocator.append_tokens(7, 3);  // 5 -> 8 块内
  EXPECT_EQ(static_cast<int>(added.size()), 0);
  EXPECT_EQ(allocator.seq_len(7), 8);

  added = allocator.append_tokens(7, 1);  // 8 -> 9 再开一块
  EXPECT_EQ(static_cast<int>(added.size()), 1);
  EXPECT_EQ(static_cast<int>(allocator.block_table(7).size()), 3);
}

TEST_CASE(block_allocator_out_of_blocks_is_atomic) {
  BlockAllocator allocator(2, 4);
  allocator.allocate(1, 4);
  allocator.allocate(2, 4);
  EXPECT_EQ(allocator.num_free_blocks(), 0);

  EXPECT_THROW(allocator.append_tokens(1, 1), std::runtime_error);
  EXPECT_EQ(allocator.seq_len(1), 4);
  EXPECT_EQ(static_cast<int>(allocator.block_table(1).size()), 1);
  EXPECT_EQ(allocator.num_free_blocks(), 0);

  EXPECT_THROW(allocator.allocate(3, 12), std::runtime_error);
  EXPECT_EQ(allocator.num_free_blocks(), 0);
  EXPECT_EQ(allocator.num_used_blocks(), 2);
}

TEST_CASE(block_allocator_fork_reference_counting) {
  BlockAllocator allocator(3, 4);
  const std::vector<int> blocks = allocator.allocate(1, 8);  // 2 块
  EXPECT_EQ(allocator.ref_count(blocks[0]), 1);

  allocator.fork(1, 2);
  EXPECT_EQ(allocator.ref_count(blocks[0]), 2);
  EXPECT_EQ(allocator.seq_len(2), 8);
  EXPECT_TRUE(allocator.block_table(2) == allocator.block_table(1));

  EXPECT_EQ(allocator.free(1), 0);  // 共享块不回收
  EXPECT_EQ(allocator.num_free_blocks(), 1);
  EXPECT_EQ(allocator.num_used_blocks(), 2);
  EXPECT_EQ(allocator.seq_len(2), 8);

  EXPECT_EQ(allocator.free(2), 2);  // 最后一个持有者释放
  EXPECT_EQ(allocator.num_free_blocks(), 3);
  EXPECT_EQ(allocator.num_used_blocks(), 0);
}

TEST_CASE(block_allocator_errors) {
  EXPECT_THROW(BlockAllocator(0, 4), std::invalid_argument);
  EXPECT_THROW(BlockAllocator(2, 0), std::invalid_argument);

  BlockAllocator allocator(2, 4);
  EXPECT_THROW(allocator.blocks_needed(-1), std::invalid_argument);
  allocator.allocate(1, 1);
  EXPECT_THROW(allocator.allocate(1, 1), std::runtime_error);
  EXPECT_THROW(allocator.append_tokens(1, 0), std::invalid_argument);
  EXPECT_THROW(allocator.append_tokens(1, -1), std::invalid_argument);
  EXPECT_THROW(allocator.append_tokens(99, 1), std::out_of_range);
  EXPECT_THROW(allocator.blocks_to_append(99, 1), std::out_of_range);
  EXPECT_THROW(allocator.free(99), std::out_of_range);
  EXPECT_THROW(allocator.fork(99, 2), std::out_of_range);
  allocator.fork(1, 2);
  EXPECT_THROW(allocator.fork(1, 2), std::runtime_error);
  EXPECT_THROW(allocator.block_table(99), std::out_of_range);
  EXPECT_THROW(allocator.seq_len(99), std::out_of_range);
  EXPECT_THROW(allocator.ref_count(5), std::out_of_range);
}