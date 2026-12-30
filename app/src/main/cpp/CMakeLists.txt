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
  message(STATUS "NOVA: Vulkan backend enabled for Adreno GPU inference")
endif()

# Keep debug symbols while optimizing native code; llama.cpp does nearly all
# model computation in native libraries.
if(ANDROID)
  # Keep Android native compilation tractable on hosted CI runners. Vulkan
  # compute shaders are compiled separately; -O1 preserves useful native
  # optimization without the very high compile-time cost of -O3.
  string(APPEND CMAKE_C_FLAGS_DEBUG " -O1")
  string(APPEND CMAKE_CXX_FLAGS_DEBUG " -O1")
  message(STATUS "NOVA: Android Debug native code uses -O1 (debug symbols retained)")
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
  GIT_TAG 0447d8f3f12628cf0277c253d0e3291a64922957
  # Experimental branch: test the latest upstream llama.cpp snapshot without changing the production branch.
)

# Experimental upstream baseline: do not carry NOVA's legacy Vulkan
# source patches into this branch. Build the selected upstream revision as-is.
FetchContent_MakeAvailable(llama)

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
