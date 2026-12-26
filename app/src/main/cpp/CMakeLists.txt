cmake_minimum_required(VERSION 3.22.1)
project(nova_llama LANGUAGES C CXX)

# Android's assembleDebug task otherwise leaves native C/C++ at the compiler's
# unoptimized default (-O0). llama.cpp performs most of the model's work in
# these native libraries, so this can make a debug APK dramatically slower
# than an optimized build. Keep debug symbols, but optimize ALL native targets
# (including ggml/llama.cpp fetched below) at -O3.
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
FetchContent_MakeAvailable(llama)

add_library(nova-llama SHARED nova_llama.cpp)
target_compile_features(nova-llama PRIVATE cxx_std_17)
target_include_directories(nova-llama PRIVATE ${llama_SOURCE_DIR}/include)
target_link_libraries(nova-llama PRIVATE llama android log)
