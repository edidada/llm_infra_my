// 极简 C++ 测试框架：只用标准库，避免引入 gtest/catch2 等第三方依赖。
// 用法：
//   TEST_CASE(my_case) { EXPECT_EQ(1 + 1, 2); }
// test_main.cpp 会按注册顺序运行全部用例并汇总。
#pragma once

#include <cmath>
#include <cstdio>
#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace llm_test {

struct TestCase {
  std::string name;
  std::function<void()> fn;
};

inline std::vector<TestCase>& registry() {
  static std::vector<TestCase> cases;
  return cases;
}

inline int& failures() {
  static int count = 0;
  return count;
}

inline int& checks() {
  static int count = 0;
  return count;
}

struct Registrar {
  Registrar(const char* name, std::function<void()> fn) {
    registry().push_back({name, std::move(fn)});
  }
};

}  // namespace llm_test

#define TEST_CASE(name)                                              \
  static void name();                                                \
  static ::llm_test::Registrar registrar_##name(#name, name);        \
  static void name()

#define EXPECT_TRUE(cond)                                                              \
  do {                                                                                 \
    ++::llm_test::checks();                                                            \
    if (!(cond)) {                                                                     \
      ++::llm_test::failures();                                                        \
      std::printf("  [FAIL] %s:%d EXPECT_TRUE(%s)\n", __FILE__, __LINE__, #cond);      \
    }                                                                                  \
  } while (0)

#define EXPECT_FALSE(cond) EXPECT_TRUE(!(cond))

#define EXPECT_EQ(actual, expected)                                                        \
  do {                                                                                     \
    ++::llm_test::checks();                                                                \
    const auto& _actual = (actual);                                                        \
    const auto& _expected = (expected);                                                    \
    if (!(_actual == _expected)) {                                                         \
      ++::llm_test::failures();                                                            \
      std::printf("  [FAIL] %s:%d EXPECT_EQ(%s, %s)\n", __FILE__, __LINE__, #actual,       \
                  #expected);                                                              \
    }                                                                                      \
  } while (0)

#define EXPECT_NEAR(actual, expected, eps)                                                 \
  do {                                                                                     \
    ++::llm_test::checks();                                                                \
    const double _actual = static_cast<double>(actual);                                    \
    const double _expected = static_cast<double>(expected);                                \
    if (std::fabs(_actual - _expected) > static_cast<double>(eps)) {                       \
      ++::llm_test::failures();                                                            \
      std::printf("  [FAIL] %s:%d EXPECT_NEAR(%s, %s, %s) got %.9f vs %.9f\n", __FILE__,   \
                  __LINE__, #actual, #expected, #eps, _actual, _expected);                 \
    }                                                                                      \
  } while (0)

#define EXPECT_THROW(stmt, exception_type)                                                 \
  do {                                                                                     \
    ++::llm_test::checks();                                                                \
    bool _caught = false;                                                                  \
    try {                                                                                  \
      stmt;                                                                                \
    } catch (const exception_type&) {                                                      \
      _caught = true;                                                                      \
    } catch (...) {                                                                        \
    }                                                                                      \
    if (!_caught) {                                                                        \
      ++::llm_test::failures();                                                            \
      std::printf("  [FAIL] %s:%d EXPECT_THROW(%s, %s)\n", __FILE__, __LINE__, #stmt,      \
                  #exception_type);                                                        \
    }                                                                                      \
  } while (0)