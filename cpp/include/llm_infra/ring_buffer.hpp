// 固定容量环形队列（模板，header-only）。
//
// 在推理引擎里常用来做 decode 输出缓冲区 / 批处理请求队列：
// 读写都是 O(1)，不动态分配；满时 push 覆盖最旧元素（丢弃最老数据），
// 或者用 try_push 在满时返回 false 由调用方决定策略。
#pragma once

#include <cstddef>
#include <stdexcept>
#include <utility>
#include <vector>

namespace llm_infra {

template <typename T>
class RingBuffer {
 public:
  // capacity == 0 抛 std::invalid_argument。T 需要可默认构造（内部预分配 capacity 个槽位）。
  explicit RingBuffer(std::size_t capacity) : buffer_(capacity) {
    if (capacity == 0) {
      throw std::invalid_argument("capacity must be positive");
    }
  }

  // 入队；队列满时覆盖最旧的元素。
  void push(const T& value) {
    if (size_ == capacity()) {
      buffer_[head_] = value;
      head_ = (head_ + 1) % capacity();
    } else {
      buffer_[(head_ + size_) % capacity()] = value;
      ++size_;
    }
  }

  // 入队；队列满时返回 false（不覆盖）。
  bool try_push(const T& value) {
    if (size_ == capacity()) {
      return false;
    }
    buffer_[(head_ + size_) % capacity()] = value;
    ++size_;
    return true;
  }

  // 出队并返回最旧的元素；空队列抛 std::out_of_range。
  T pop() {
    if (size_ == 0) {
      throw std::out_of_range("pop from empty RingBuffer");
    }
    T value = buffer_[head_];
    head_ = (head_ + 1) % capacity();
    --size_;
    return value;
  }

  bool empty() const { return size_ == 0; }
  bool full() const { return size_ == capacity(); }
  std::size_t size() const { return size_; }
  std::size_t capacity() const { return buffer_.size(); }

  // 逻辑下标访问：0 表示最旧的元素。
  T& operator[](std::size_t i) { return buffer_[(head_ + i) % capacity()]; }
  const T& operator[](std::size_t i) const { return buffer_[(head_ + i) % capacity()]; }

 private:
  std::vector<T> buffer_;
  std::size_t head_ = 0;
  std::size_t size_ = 0;
};

}  // namespace llm_infra