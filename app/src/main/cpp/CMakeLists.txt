cmake_minimum_required(VERSION 3.22.1)
project(nova_llama LANGUAGES C CXX)

include(FetchContent)
FetchContent_Declare(llama_headers
  GIT_REPOSITORY https://github.com/ggml-org/llama.cpp.git
  GIT_TAG b13815
  GIT_SHALLOW TRUE
)
FetchContent_GetProperties(llama_headers)
if(NOT llama_headers_POPULATED)
  FetchContent_Populate(llama_headers)
endif()

if(NOT ANDROID_ABI STREQUAL "arm64-v8a")
  message(FATAL_ERROR "The Snapdragon b13815 OpenCL package is arm64-v8a only")
endif()

set(NOVA_LLAMA_LIBDIR "${CMAKE_CURRENT_SOURCE_DIR}/../../jniLibs/arm64-v8a")
set(NOVA_LLAMA_LIBS
  llama ggml ggml-opencl ggml-cpu ggml-rpc ggml-hexagon ggml-base
)
foreach(lib IN LISTS NOVA_LLAMA_LIBS)
  add_library(nova-upstream-${lib} SHARED IMPORTED)
  set_target_properties(nova-upstream-${lib} PROPERTIES
    IMPORTED_LOCATION "${NOVA_LLAMA_LIBDIR}/lib${lib}.so"
  )
endforeach()

add_library(nova-llama SHARED nova_llama.cpp)
target_compile_features(nova-llama PRIVATE cxx_std_17)
target_include_directories(nova-llama PRIVATE
  ${llama_headers_SOURCE_DIR}/include
  ${llama_headers_SOURCE_DIR}/ggml/include
)
target_link_libraries(nova-llama PRIVATE
  nova-upstream-llama nova-upstream-ggml nova-upstream-ggml-opencl nova-upstream-ggml-cpu
  nova-upstream-ggml-rpc nova-upstream-ggml-hexagon nova-upstream-ggml-base
  android log dl
)
