cmake_minimum_required(VERSION 3.20)
project(llm_infra_my_cpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# GLOB + CONFIGURE_DEPENDS：后续新增 .cpp 文件时无需修改 CMakeLists.txt
file(GLOB LLM_INFRA_SOURCES CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/*.cpp")
file(GLOB LLM_INFRA_TEST_SOURCES CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/*.cpp")

add_library(llm_infra_cpp STATIC ${LLM_INFRA_SOURCES})
target_include_directories(llm_infra_cpp PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_compile_options(llm_infra_cpp PRIVATE -Wall -Wextra)

enable_testing()
add_executable(test_llm_infra ${LLM_INFRA_TEST_SOURCES})
target_include_directories(test_llm_infra PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/tests")
target_link_libraries(test_llm_infra PRIVATE llm_infra_cpp)
target_compile_options(test_llm_infra PRIVATE -Wall -Wextra)
add_test(NAME cpp_tests COMMAND test_llm_infra)
