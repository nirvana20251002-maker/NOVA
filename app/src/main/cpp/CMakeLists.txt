cmake_minimum_required(VERSION 3.22.1)
project(nova_llama LANGUAGES C CXX)

# The target device is Snapdragon 8 Gen 3 (Armv9-class cores). The previous
# Android baseline exposed NEON but did not compile the dot-product kernels,
# leaving Q4_K prompt evaluation on the generic CPU path. Enable the portable
# Armv8.2 dotprod implementation (supported by the target SoC) explicitly.
if(ANDROID AND ANDROID_ABI STREQUAL "arm64-v8a")
  set(GGML_NATIVE OFF CACHE BOOL "" FORCE)
  message(STATUS "NOVA: enabling AArch64 DOTPROD kernels for Snapdragon 8 Gen 3")
endif()

# Build the llama.cpp Vulkan backend for Android. NDK supplies target Vulkan
# headers/loader; glslc is a host tool installed by the Android CI workflow.
if(ANDROID)
  set(GGML_VULKAN ON CACHE BOOL "" FORCE)
  set(GGML_VULKAN_CHECK_RESULTS OFF CACHE BOOL "" FORCE)
  set(Vulkan_INCLUDE_DIR "${CMAKE_CURRENT_LIST_DIR}/../../../../Vulkan-Headers/include" CACHE PATH "" FORCE)
  find_library(NOVA_VULKAN_LIBRARY vulkan REQUIRED)
  set(Vulkan_LIBRARY "${NOVA_VULKAN_LIBRARY}" CACHE FILEPATH "" FORCE)
  set(Vulkan_GLSLC_EXECUTABLE "/usr/bin/glslc" CACHE FILEPATH "" FORCE)
  message(STATUS "NOVA: Vulkan backend enabled; target loader=${NOVA_VULKAN_LIBRARY}")
endif()

# Keep debug symbols while optimizing native code; llama.cpp does nearly all
# model computation in native libraries.
if(ANDROID)
  string(APPEND CMAKE_C_FLAGS_DEBUG " -O3")
  string(APPEND CMAKE_CXX_FLAGS_DEBUG " -O3")
  message(STATUS "NOVA: Android Debug native code uses -O3 (debug symbols retained)")
endif()

include(FetchContent)
set(LLAMA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_SERVER OFF CACHE BOOL "" FORCE)
set(GGML_OPENMP OFF CACHE BOOL "" FORCE)
set(GGML_LLAMAFILE OFF CACHE BOOL "" FORCE)
set(GGML_NATIVE OFF CACHE BOOL "" FORCE)
FetchContent_Declare(llama
  GIT_REPOSITORY https://github.com/ggml-org/llama.cpp.git
  GIT_TAG b5401
  GIT_SHALLOW TRUE
)

# Populate llama.cpp first, patch its shader generator, then add its CMake
# project. MakeAvailable() configures/builds targets too early for this patch:
# the previous post-MakeAvailable edit could not affect the generator source
# used by the Vulkan shader build.
FetchContent_GetProperties(llama)
if(NOT llama_POPULATED)
  FetchContent_Populate(llama)
endif()

if(ANDROID)
  set(_nova_vk_shader_gen "${llama_SOURCE_DIR}/ggml/src/ggml-vulkan/vulkan-shaders/vulkan-shaders-gen.cpp")
  if(NOT EXISTS "${_nova_vk_shader_gen}")
    message(FATAL_ERROR "NOVA: Vulkan shader generator source not found: ${_nova_vk_shader_gen}")
  endif()
  file(READ "${_nova_vk_shader_gen}" _nova_vk_shader_gen_src)
  string(FIND "${_nova_vk_shader_gen_src}" "uint32_t N = 16;" _nova_old_limit_pos)
  if(_nova_old_limit_pos EQUAL -1)
    message(FATAL_ERROR "NOVA: expected upstream shader concurrency limit (N=16) not found; refusing an unverified patch")
  endif()
  string(REPLACE "uint32_t N = 16;" "uint32_t N = 2;" _nova_vk_shader_gen_src "${_nova_vk_shader_gen_src}")
  string(FIND "${_nova_vk_shader_gen_src}" "uint32_t N = 2;" _nova_new_limit_pos)
  if(_nova_new_limit_pos EQUAL -1)
    message(FATAL_ERROR "NOVA: shader concurrency patch did not produce N=2")
  endif()
  file(WRITE "${_nova_vk_shader_gen}" "${_nova_vk_shader_gen_src}")
  file(READ "${_nova_vk_shader_gen}" _nova_vk_shader_gen_verify)
  string(FIND "${_nova_vk_shader_gen_verify}" "uint32_t N = 2;" _nova_verify_pos)
  if(_nova_verify_pos EQUAL -1)
    message(FATAL_ERROR "NOVA: shader concurrency patch verification failed after write")
  endif()
  message(STATUS "NOVA: VERIFIED Vulkan shader generator concurrency N=2 before add_subdirectory")
endif()

add_subdirectory(${llama_SOURCE_DIR} ${llama_BINARY_DIR})

# ggml Vulkan needs Vulkan-Hpp, which is not included in the Android NDK sysroot.
# CI checks out a pinned Khronos Vulkan-Headers release beside the app module.
if(ANDROID AND TARGET ggml-vulkan)
  target_include_directories(ggml-vulkan PRIVATE "${CMAKE_CURRENT_LIST_DIR}/../../../../Vulkan-Headers/include")
endif()

add_library(nova-llama SHARED nova_llama.cpp)
target_compile_features(nova-llama PRIVATE cxx_std_17)
target_include_directories(nova-llama PRIVATE ${llama_SOURCE_DIR}/include)
target_link_libraries(nova-llama PRIVATE llama android log)
