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
  # Patch shader generator concurrency using a standalone CMake script.
  # This avoids nested shell/CMake quoting in ExternalProject PATCH_COMMAND.
  set(_nova_vk_cmake "${llama_SOURCE_DIR}/ggml/src/ggml-vulkan/CMakeLists.txt")
  set(_nova_vk_gen "${llama_SOURCE_DIR}/ggml/src/ggml-vulkan/vulkan-shaders/vulkan-shaders-gen.cpp")
  if(NOT EXISTS "${_nova_vk_cmake}" OR NOT EXISTS "${_nova_vk_gen}")
    message(FATAL_ERROR "NOVA: upstream Vulkan shader build files are missing")
  endif()

  set(_nova_patch_script "${CMAKE_CURRENT_BINARY_DIR}/nova_patch_vk_shader.cmake")
  file(WRITE "${_nova_patch_script}" [==[
if(NOT DEFINED NOVA_SHADER_SOURCE OR NOT EXISTS "${NOVA_SHADER_SOURCE}")
  message(FATAL_ERROR "NOVA: Vulkan shader generator source is missing")
endif()
file(READ "${NOVA_SHADER_SOURCE}" _source)
string(FIND "${_source}" "uint32_t N = 16;" _old_pos)
if(_old_pos EQUAL -1)
  message(FATAL_ERROR "NOVA: expected upstream shader concurrency declaration not found")
endif()
set(_replacement [=[
        uint32_t N = 16;
        // NOVA: cap glslc subprocesses to avoid fork() ENOMEM on CI runners.
        if (const char * env = std::getenv("GGML_VULKAN_SHADER_CONCURRENCY")) {
            int concurrency = std::atoi(env);
            if (concurrency > 0) {
                N = std::min(N, (uint32_t) concurrency);
            }
        }
]=])
string(REPLACE "uint32_t N = 16;" "${_replacement}" _source "${_source}")
file(WRITE "${NOVA_SHADER_SOURCE}" "${_source}")
file(READ "${NOVA_SHADER_SOURCE}" _verify)
string(FIND "${_verify}" "GGML_VULKAN_SHADER_CONCURRENCY" _new_pos)
if(_new_pos EQUAL -1)
  message(FATAL_ERROR "NOVA: environment-controlled shader concurrency patch verification failed")
endif()
message(STATUS "NOVA: Vulkan shader generator reads GGML_VULKAN_SHADER_CONCURRENCY")
]==])

  file(READ "${_nova_vk_cmake}" _nova_vk_cmake_src)
  # The shader generator runs later as a custom command in the Android
  # cross-build, not inside ExternalProject BUILD_COMMAND. Set the limit on
  # that exact process invocation so its getenv() sees the value.
  set(_nova_generator_command [=[COMMAND ${_ggml_vk_genshaders_cmd}]=])
  set(_nova_generator_command_limited [=[COMMAND ${CMAKE_COMMAND} -E env GGML_VULKAN_SHADER_CONCURRENCY=1 ${_ggml_vk_genshaders_cmd}]=])
  string(FIND "${_nova_vk_cmake_src}" "${_nova_generator_command}" _nova_generator_command_pos)
  if(_nova_generator_command_pos EQUAL -1)
    message(FATAL_ERROR "NOVA: upstream Vulkan shader generator COMMAND pattern changed")
  endif()
  string(REPLACE "${_nova_generator_command}" "${_nova_generator_command_limited}" _nova_vk_cmake_src "${_nova_vk_cmake_src}")
  set(_nova_build_command [=[BUILD_COMMAND ${CMAKE_COMMAND} --build .]=])
  string(FIND "${_nova_vk_cmake_src}" "${_nova_build_command}" _nova_build_command_pos)
  if(_nova_build_command_pos EQUAL -1)
    message(FATAL_ERROR "NOVA: upstream Vulkan ExternalProject BUILD_COMMAND pattern changed")
  endif()
  set(_nova_patch_command "PATCH_COMMAND ${CMAKE_COMMAND} -DNOVA_SHADER_SOURCE=${_nova_vk_gen} -P ${_nova_patch_script}")
  string(REPLACE
    "${_nova_build_command}"
    "${_nova_patch_command}\n        ${_nova_build_command_limited}"
    _nova_vk_cmake_src "${_nova_vk_cmake_src}")
  file(WRITE "${_nova_vk_cmake}" "${_nova_vk_cmake_src}")
  file(READ "${_nova_vk_cmake}" _nova_vk_cmake_verify)
  string(FIND "${_nova_vk_cmake_verify}" "${_nova_patch_command}" _nova_patch_hook_pos)
  if(_nova_patch_hook_pos EQUAL -1)
    message(FATAL_ERROR "NOVA: ExternalProject patch hook insertion failed")
  endif()
  string(FIND "${_nova_vk_cmake_verify}" "${_nova_generator_command_limited}" _nova_generator_command_verify)
  if(_nova_generator_command_verify EQUAL -1)
    message(FATAL_ERROR "NOVA: shader generator environment injection verification failed")
  endif()
  message(STATUS "NOVA: verified shader generator runtime concurrency limit")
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
