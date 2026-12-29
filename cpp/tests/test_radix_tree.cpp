// RadixTree 单元测试（对应测试计划 CPP-T02）。
#include "llm_infra/radix_tree.hpp"

#include <vector>

#include "test_framework.hpp"

using llm_infra::RadixNode;
using llm_infra::RadixTree;

TEST_CASE(radix_tree_empty_and_insert) {
  RadixTree tree;
  auto [len0, node0] = tree.match({1, 2, 3});
  EXPECT_EQ(len0, 0u);
  EXPECT_TRUE(node0 == nullptr);
  EXPECT_EQ(tree.total_tokens(), 0u);
  EXPECT_EQ(tree.num_nodes(), 1u);
  EXPECT_FALSE(tree.insert({}, 1));
  EXPECT_EQ(tree.total_tokens(), 0u);
}

TEST_CASE(radix_tree_insert_and_match) {
  RadixTree tree;
  EXPECT_TRUE(tree.insert({1, 2, 3}, 11));
  EXPECT_EQ(tree.total_tokens(), 3u);
  EXPECT_EQ(tree.num_nodes(), 2u);

  auto [len1, node1] = tree.match({1, 2, 3});
  EXPECT_EQ(len1, 3u);
  EXPECT_TRUE(node1 != nullptr && node1->value == 11);

  auto [len2, node2] = tree.match({1, 2, 3, 4, 5});
  EXPECT_EQ(len2, 3u);
  EXPECT_TRUE(node2 != nullptr && node2->value == 11);

  // 比边短：只到边内部
  auto [len3, node3] = tree.match({1, 2});
  EXPECT_EQ(len3, 2u);
  EXPECT_TRUE(node3 == nullptr);

  auto [len4, node4] = tree.match({9, 9});
  EXPECT_EQ(len4, 0u);
  EXPECT_TRUE(node4 == nullptr);
}

TEST_CASE(radix_tree_edge_split) {
  RadixTree tree;
  EXPECT_TRUE(tree.insert({1, 2, 3, 4}, 100));
  EXPECT_TRUE(tree.insert({1, 2, 5}, 200));

  EXPECT_EQ(tree.total_tokens(), 5u);  // mid(1,2) + child(3,4) + leaf(5)
  EXPECT_EQ(tree.num_nodes(), 4u);     // root + mid + child + leaf

  auto [len1, node1] = tree.match({1, 2, 3, 4});
  EXPECT_EQ(len1, 4u);
  EXPECT_TRUE(node1 != nullptr && node1->value == 100);

  auto [len2, node2] = tree.match({1, 2, 5});
  EXPECT_EQ(len2, 3u);
  EXPECT_TRUE(node2 != nullptr && node2->value == 200);

  auto [len3, node3] = tree.match({1, 2, 3});
  EXPECT_EQ(len3, 3u);
  EXPECT_TRUE(node3 == nullptr);

  auto [len4, node4] = tree.match({1, 2});
  EXPECT_EQ(len4, 2u);
  EXPECT_TRUE(node4 != nullptr && node4->value == 100);
}

TEST_CASE(radix_tree_insert_existing_updates_value) {
  RadixTree tree;
  EXPECT_TRUE(tree.insert({1, 2, 3}, 1));
  const std::size_t nodes_before = tree.num_nodes();
  EXPECT_FALSE(tree.insert({1, 2, 3}, 2));
  EXPECT_EQ(tree.num_nodes(), nodes_before);
  EXPECT_EQ(tree.total_tokens(), 3u);
  auto [len, node] = tree.match({1, 2, 3});
  EXPECT_EQ(len, 3u);
  EXPECT_TRUE(node != nullptr && node->value == 2);
}

TEST_CASE(radix_tree_insert_ending_at_split_point) {
  RadixTree tree;
  EXPECT_TRUE(tree.insert({1, 2, 3, 4}, 1));
  EXPECT_TRUE(tree.insert({1, 2}, 2));
  EXPECT_EQ(tree.total_tokens(), 4u);

  auto [len1, node1] = tree.match({1, 2});
  EXPECT_EQ(len1, 2u);
  EXPECT_TRUE(node1 != nullptr && node1->value == 2);

  auto [len2, node2] = tree.match({1, 2, 3, 4});
  EXPECT_EQ(len2, 4u);
  EXPECT_TRUE(node2 != nullptr && node2->value == 1);
}

TEST_CASE(radix_tree_lru_evict) {
  RadixTree tree;
  tree.insert({1, 2}, 1);  // tick 1
  tree.insert({3, 4}, 2);  // tick 2
  tree.insert({5}, 3);     // tick 3
  tree.match({1, 2});      // 刷新 [1,2] 的访问时间

  EXPECT_EQ(tree.evict(2), 2u);  // 最久未访问的 [3,4] 被淘汰
  EXPECT_EQ(tree.total_tokens(), 3u);
  auto [len_gone, node_gone] = tree.match({3, 4});
  EXPECT_EQ(len_gone, 0u);
  EXPECT_TRUE(node_gone == nullptr);

  auto [len_a, node_a] = tree.match({1, 2});
  EXPECT_EQ(len_a, 2u);
  EXPECT_TRUE(node_a != nullptr);
  EXPECT_EQ(tree.match({5}).first, 1u);

  EXPECT_EQ(tree.evict(10), 3u);  // 剩余全部淘汰
  EXPECT_EQ(tree.total_tokens(), 0u);
  EXPECT_EQ(tree.num_nodes(), 1u);
  EXPECT_EQ(tree.evict(5), 0u);
}

TEST_CASE(radix_tree_evict_chains_up_to_parent) {
  RadixTree tree;
  tree.insert({1, 2}, 1);
  tree.insert({1, 2, 3, 4}, 2);
  EXPECT_EQ(tree.total_tokens(), 4u);
  EXPECT_EQ(tree.num_nodes(), 3u);

  // 先删叶子 (3,4) 释放 2 个 token；不足 3，父节点变成叶子继续被删
  EXPECT_EQ(tree.evict(3), 4u);
  EXPECT_EQ(tree.total_tokens(), 0u);
  EXPECT_EQ(tree.num_nodes(), 1u);
}