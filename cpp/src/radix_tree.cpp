#include "llm_infra/radix_tree.hpp"

#include <algorithm>

namespace llm_infra {

RadixTree::RadixTree() : root_(std::make_unique<RadixNode>()) {}

RadixNode* RadixTree::find_child(RadixNode* node, int first_token) {
  for (auto& child : node->children) {
    if (!child->key.empty() && child->key.front() == first_token) {
      return child.get();
    }
  }
  return nullptr;
}

std::size_t RadixTree::common_prefix_len(const std::vector<int>& edge,
                                         const std::vector<int>& tokens, std::size_t pos) {
  const std::size_t limit = std::min(edge.size(), tokens.size() - pos);
  std::size_t i = 0;
  while (i < limit && edge[i] == tokens[pos + i]) {
    ++i;
  }
  return i;
}

RadixNode* RadixTree::attach(RadixNode* parent, const std::vector<int>& tokens,
                             std::size_t pos, long long value) {
  auto node = std::make_unique<RadixNode>();
  node->key.assign(tokens.begin() + static_cast<std::ptrdiff_t>(pos), tokens.end());
  node->parent = parent;
  node->value = value;
  node->last_access = tick();
  RadixNode* raw = node.get();
  parent->children.push_back(std::move(node));
  total_tokens_ += raw->key.size();
  ++num_nodes_;
  return raw;
}

std::pair<std::size_t, const RadixNode*> RadixTree::match(const std::vector<int>& tokens) {
  RadixNode* node = root_.get();
  std::size_t pos = 0;
  const RadixNode* last_full = nullptr;
  while (pos < tokens.size()) {
    RadixNode* child = find_child(node, tokens[pos]);
    if (child == nullptr) {
      break;
    }
    const std::size_t common = common_prefix_len(child->key, tokens, pos);
    if (common < child->key.size()) {
      // 只匹配到边内部：无法复用该节点的完整 value
      child->last_access = tick();
      pos += common;
      return {pos, nullptr};
    }
    pos += common;
    child->last_access = tick();
    last_full = child;
    node = child;
  }
  if (last_full == nullptr) {
    return {0, nullptr};
  }
  return {pos, last_full};
}

bool RadixTree::insert(const std::vector<int>& tokens, long long value) {
  if (tokens.empty()) {
    return false;
  }
  RadixNode* node = root_.get();
  std::size_t pos = 0;
  while (pos < tokens.size()) {
    RadixNode* child = find_child(node, tokens[pos]);
    if (child == nullptr) {
      attach(node, tokens, pos, value);
      return true;
    }
    const std::size_t common = common_prefix_len(child->key, tokens, pos);
    if (common == child->key.size()) {
      child->last_access = tick();
      node = child;
      pos += common;
      continue;
    }

    // 在公共前缀 common 处分裂边：新建 mid 节点替换 node 中指向 child 的槽位
    std::size_t slot_index = node->children.size();
    for (std::size_t i = 0; i < node->children.size(); ++i) {
      if (node->children[i].get() == child) {
        slot_index = i;
        break;
      }
    }
    std::unique_ptr<RadixNode> child_owner = std::move(node->children[slot_index]);

    auto mid = std::make_unique<RadixNode>();
    mid->key.assign(child_owner->key.begin(),
                    child_owner->key.begin() + static_cast<std::ptrdiff_t>(common));
    mid->parent = node;
    mid->value = child_owner->value;
    mid->last_access = tick();

    // child 缩短为剩余后缀，并挂到 mid 下
    child_owner->key.erase(
        child_owner->key.begin(),
        child_owner->key.begin() + static_cast<std::ptrdiff_t>(common));
    child_owner->parent = mid.get();
    mid->children.push_back(std::move(child_owner));

    RadixNode* mid_raw = mid.get();
    node->children[slot_index] = std::move(mid);
    ++num_nodes_;

    pos += common;
    if (pos == tokens.size()) {
      mid_raw->value = value;  // 插入序列正好在分裂点结束
    } else {
      attach(mid_raw, tokens, pos, value);
    }
    return true;
  }
  // 走到已有节点末尾：只更新 value
  node->value = value;
  node->last_access = tick();
  return false;
}

std::size_t RadixTree::evict(std::size_t num_tokens) {
  if (num_tokens == 0) {
    return 0;
  }
  std::size_t freed = 0;
  while (freed < num_tokens) {
    // 1) 深度遍历找 last_access 最小的叶子
    RadixNode* leaf = nullptr;
    std::vector<RadixNode*> stack;
    stack.push_back(root_.get());
    while (!stack.empty()) {
      RadixNode* node = stack.back();
      stack.pop_back();
      if (node != root_.get() && node->is_leaf()) {
        if (leaf == nullptr || node->last_access < leaf->last_access) {
          leaf = node;
        }
      } else {
        for (auto& child : node->children) {
          stack.push_back(child.get());
        }
      }
    }
    if (leaf == nullptr) {
      break;
    }
    // 2) 从父节点中摘除该叶子
    const std::size_t leaf_tokens = leaf->key.size();
    RadixNode* parent = leaf->parent;
    for (std::size_t i = 0; i < parent->children.size(); ++i) {
      if (parent->children[i].get() == leaf) {
        parent->children.erase(parent->children.begin() + static_cast<std::ptrdiff_t>(i));
        break;
      }
    }
    total_tokens_ -= leaf_tokens;
    --num_nodes_;
    freed += leaf_tokens;
  }
  return freed;
}

}  // namespace llm_infra