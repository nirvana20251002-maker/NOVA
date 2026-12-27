cmake_minimum_required(VERSION 3.22.1)
project(nova_llama LANGUAGES C CXX)

include(FetchContent)

# NOVA's first stable Android inference path is CPU-only. Explicitly disable
# every optional accelerator backend before llama.cpp is configured so that
# no Vulkan backend can be compiled, registered, or selected at runtime.
set(GGML_VULKAN OFF CACHE BOOL "Disable Vulkan on Android" FORCE)
set(GGML_OPENCL OFF CACHE BOOL "Disable OpenCL on Android" FORCE)
set(GGML_CUDA OFF CACHE BOOL "Disable CUDA on Android" FORCE)
set(GGML_HIP OFF CACHE BOOL "Disable HIP on Android" FORCE)
set(GGML_SYCL OFF CACHE BOOL "Disable SYCL on Android" FORCE)
set(GGML_METAL OFF CACHE BOOL "Disable Metal on Android" FORCE)
set(GGML_RPC OFF CACHE BOOL "Disable RPC backend on Android" FORCE)
set(GGML_CANN OFF CACHE BOOL "Disable CANN backend on Android" FORCE)
set(GGML_MUSA OFF CACHE BOOL "Disable MUSA backend on Android" FORCE)
set(GGML_BLAS OFF CACHE BOOL "Disable BLAS backend on Android" FORCE)
set(GGML_OPENMP OFF CACHE BOOL "Disable OpenMP on Android" FORCE)
set(GGML_LLAMAFILE OFF CACHE BOOL "Disable llamafile on Android" FORCE)
set(GGML_NATIVE OFF CACHE BOOL "Disable host-native tuning" FORCE)

set(LLAMA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_SERVER OFF CACHE BOOL "" FORCE)

message(STATUS "NOVA inference backend: CPU-only; GGML_VULKAN=OFF")

FetchContent_Declare(llama
  GIT_REPOSITORY https://github.com/ggml-org/llama.cpp.git
  GIT_TAG b5401
  GIT_SHALLOW TRUE
)
FetchContent_MakeAvailable(llama)

add_library(nova-llama SHARED nova_llama.cpp)
target_compile_features(nova-llama PRIVATE cxx_std_17)
target_include_directories(nova-llama PRIVATE ${llama_SOURCE_DIR}/include)
target_link_libraries(nova-llama PRIVATE llama android log)
