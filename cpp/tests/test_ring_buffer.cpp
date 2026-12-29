// RingBuffer 单元测试（对应测试计划 CPP-T03）。
#include "llm_infra/ring_buffer.hpp"

#include <stdexcept>

#include "test_framework.hpp"

using llm_infra::RingBuffer;

TEST_CASE(ring_buffer_basic_fifo) {
  RingBuffer<int> buffer(3);
  EXPECT_TRUE(buffer.empty());
  EXPECT_FALSE(buffer.full());
  EXPECT_EQ(buffer.capacity(), 3u);

  buffer.push(1);
  buffer.push(2);
  EXPECT_EQ(buffer.size(), 2u);
  EXPECT_EQ(buffer[0], 1);
  EXPECT_EQ(buffer[1], 2);

  EXPECT_EQ(buffer.pop(), 1);
  EXPECT_EQ(buffer.size(), 1u);

  EXPECT_TRUE(buffer.try_push(3));
  EXPECT_TRUE(buffer.try_push(4));
  EXPECT_TRUE(buffer.full());
  EXPECT_EQ(buffer.size(), 3u);
  // 逻辑顺序：[2, 3, 4]
  EXPECT_EQ(buffer[0], 2);
  EXPECT_EQ(buffer[1], 3);
  EXPECT_EQ(buffer[2], 4);
}

TEST_CASE(ring_buffer_full_overwrite_and_try_push) {
  RingBuffer<int> buffer(3);
  buffer.push(1);
  buffer.push(2);
  buffer.push(3);
  EXPECT_FALSE(buffer.try_push(99));  // 满了，try_push 不覆盖
  EXPECT_EQ(buffer[0], 1);

  buffer.push(4);  // 满：覆盖最旧的 1
  EXPECT_EQ(buffer.size(), 3u);
  EXPECT_EQ(buffer[0], 2);
  EXPECT_EQ(buffer[1], 3);
  EXPECT_EQ(buffer[2], 4);

  EXPECT_EQ(buffer.pop(), 2);
  EXPECT_EQ(buffer.pop(), 3);
  EXPECT_EQ(buffer.pop(), 4);
  EXPECT_TRUE(buffer.empty());
}

TEST_CASE(ring_buffer_errors) {
  EXPECT_THROW(RingBuffer<int>(0), std::invalid_argument);
  RingBuffer<int> buffer(2);
  EXPECT_THROW(buffer.pop(), std::out_of_range);
}

TEST_CASE(ring_buffer_wraparound_many_operations) {
  RingBuffer<int> buffer(4);
  for (int i = 0; i < 10; ++i) {
    buffer.push(i);
  }
  // 容量 4，最后 4 个元素为 6, 7, 8, 9
  EXPECT_EQ(buffer.size(), 4u);
  EXPECT_EQ(buffer[0], 6);
  EXPECT_EQ(buffer[1], 7);
  EXPECT_EQ(buffer[2], 8);
  EXPECT_EQ(buffer[3], 9);
  EXPECT_EQ(buffer.pop(), 6);
  EXPECT_EQ(buffer.pop(), 7);
  buffer.push(10);
  buffer.push(11);
  EXPECT_EQ(buffer[0], 8);
  EXPECT_EQ(buffer[3], 11);
}