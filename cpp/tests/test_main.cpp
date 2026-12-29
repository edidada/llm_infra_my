// 测试主程序：运行所有通过 TEST_CASE 注册的用例并汇总结果。
#include <cstdio>
#include <exception>

#include "test_framework.hpp"

int main() {
  int failed_cases = 0;
  for (const auto& tc : llm_test::registry()) {
    const int before = llm_test::failures();
    try {
      tc.fn();
    } catch (const std::exception& e) {
      ++llm_test::failures();
      std::printf("  [FAIL] uncaught exception: %s\n", e.what());
    } catch (...) {
      ++llm_test::failures();
      std::printf("  [FAIL] uncaught unknown exception\n");
    }
    const bool ok = (llm_test::failures() == before);
    std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", tc.name.c_str());
    if (!ok) {
      ++failed_cases;
    }
  }
  std::printf("Total: %zu cases, %d checks, %d failed cases, %d failed checks\n",
              llm_test::registry().size(), llm_test::checks(), failed_cases,
              llm_test::failures());
  return failed_cases == 0 ? 0 : 1;
}