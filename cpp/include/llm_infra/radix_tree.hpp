// RadixAttention 风格前缀缓存树（C++ 版）：语义与 Python 的 RadixCache 一致。
//
// 核心思想：压缩基数树，每条边存一段 token；match 找最长前缀并刷新访问时间；
// insert 在边中途失配时分裂边；evict 反复删除 last_access 最小的叶子（LRU）。
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

namespace llm_infra {

struct RadixNode {
  std::vector<int> key;                             // 父节点到本节点的边标签
  std::vector<std::unique_ptr<RadixNode>> children; // 子边，按首 token 线性查找
  RadixNode* parent = nullptr;
  long long value = 0;                              // 教学用：任意数值载荷
  std::uint64_t last_access = 0;                    // 逻辑时钟，用于 LRU

  bool is_leaf() const { return children.empty(); }
};

class RadixTree {
 public:
  RadixTree();

  std::size_t total_tokens() const { return total_tokens_; }
  std::size_t num_nodes() const { return num_nodes_; }

  // 查找最长匹配前缀，返回 (matched_len, 最深完整匹配节点)。
  // 只匹配到边内部（含 tokens 比边短的情况）时节点为 nullptr；经过的子节点刷新 last_access。
  std::pair<std::size_t, const RadixNode*> match(const std::vector<int>& tokens);

  // 插入 token 序列与 value。新建叶子返回 true；仅更新已有节点返回 false；空序列返回 false。
  bool insert(const std::vector<int>& tokens, long long value);

  // 按 LRU 淘汰叶子节点，直到释放 token 数 >= num_tokens 或树为空；返回实际释放的 token 数。
  std::size_t evict(std::size_t num_tokens);

 private:
  RadixNode* find_child(RadixNode* node, int first_token);
  RadixNode* attach(RadixNode* parent, const std::vector<int>& tokens, std::size_t pos,
                    long long value);
  static std::size_t common_prefix_len(const std::vector<int>& edge,
                                       const std::vector<int>& tokens, std::size_t pos);
  std::uint64_t tick() { return ++clock_; }

  std::unique_ptr<RadixNode> root_;
  std::size_t total_tokens_ = 0;  // 所有边 token 数之和（不含根）
  std::size_t num_nodes_ = 1;     // 含根
  std::uint64_t clock_ = 0;
};

}  // namespace llm_infra