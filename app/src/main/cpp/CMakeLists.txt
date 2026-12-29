cmake_minimum_required(VERSION 3.22.1)
project(nova_llama LANGUAGES C CXX)

# Stable Android inference baseline for the affected Adreno device.
# The device's tombstones show a repeatable SIGSEGV in
# vulkan.adreno.so::vkCmdBindPipeline during ggml-vulkan graph execution.
# Do not compile or register Vulkan until a physical-device fix is verified.
set(GGML_VULKAN OFF CACHE BOOL "Disable unstable Adreno Vulkan backend" FORCE)
set(GGML_OPENCL OFF CACHE BOOL "" FORCE)
set(GGML_CUDA OFF CACHE BOOL "" FORCE)
set(GGML_HIP OFF CACHE BOOL "" FORCE)
set(GGML_SYCL OFF CACHE BOOL "" FORCE)
set(GGML_METAL OFF CACHE BOOL "" FORCE)
set(GGML_RPC OFF CACHE BOOL "" FORCE)
set(GGML_CANN OFF CACHE BOOL "" FORCE)
set(GGML_MUSA OFF CACHE BOOL "" FORCE)
set(GGML_BLAS OFF CACHE BOOL "" FORCE)
set(GGML_OPENMP OFF CACHE BOOL "" FORCE)
set(GGML_LLAMAFILE OFF CACHE BOOL "" FORCE)
set(GGML_NATIVE OFF CACHE BOOL "" FORCE)

if(ANDROID AND ANDROID_ABI STREQUAL "arm64-v8a")
  message(STATUS "NOVA: Android ARM64 inference uses the stable GGML CPU backend; Vulkan is disabled")
endif()

if(ANDROID)
  string(APPEND CMAKE_C_FLAGS_DEBUG " -O1")
  string(APPEND CMAKE_CXX_FLAGS_DEBUG " -O1")
endif()

include(FetchContent)
set(LLAMA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_SERVER OFF CACHE BOOL "" FORCE)

FetchContent_Declare(llama
  GIT_REPOSITORY https://github.com/ggml-org/llama.cpp.git
  GIT_TAG c89c2d1ab94b11845240b7d3313c87691ea18d88
)

FetchContent_MakeAvailable(llama)

if(GGML_VULKAN)
  message(FATAL_ERROR "NOVA stability guard: GGML_VULKAN must remain OFF for Android builds")
endif()

add_library(nova-llama SHARED nova_llama.cpp)
target_compile_features(nova-llama PRIVATE cxx_std_17)
target_include_directories(nova-llama PRIVATE ${llama_SOURCE_DIR}/include)
target_link_libraries(nova-llama PRIVATE llama android log)
