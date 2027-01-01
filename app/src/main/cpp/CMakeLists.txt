cmake_minimum_required(VERSION 3.22.1)
project(nova_llama LANGUAGES C CXX)

if(NOT ANDROID_ABI STREQUAL "arm64-v8a")
  message(FATAL_ERROR "The official b13885 Snapdragon runtime is arm64-v8a only; received ${ANDROID_ABI}")
endif()

set(NOVA_OFFICIAL_RUNTIME_LIB_DIR "${CMAKE_CURRENT_LIST_DIR}/../jniLibs/${ANDROID_ABI}")

foreach(required_lib IN ITEMS libllama.so libggml.so libggml-base.so)
  if(NOT EXISTS "${NOVA_OFFICIAL_RUNTIME_LIB_DIR}/${required_lib}")
    message(FATAL_ERROR "Missing verified official b13885 runtime library: ${NOVA_OFFICIAL_RUNTIME_LIB_DIR}/${required_lib}")
  endif()
endforeach()

# Link NOVA's existing JNI bridge against the untouched official b13885
# Snapdragon shared libraries. Backend plugins are packaged beside these
# libraries and discovered from the directory containing libllama.so.
add_library(nova_official_llama SHARED IMPORTED GLOBAL)
set_target_properties(nova_official_llama PROPERTIES
  IMPORTED_LOCATION "${NOVA_OFFICIAL_RUNTIME_LIB_DIR}/libllama.so"
)

add_library(nova_official_ggml SHARED IMPORTED GLOBAL)
set_target_properties(nova_official_ggml PROPERTIES
  IMPORTED_LOCATION "${NOVA_OFFICIAL_RUNTIME_LIB_DIR}/libggml.so"
)

add_library(nova_official_ggml_base SHARED IMPORTED GLOBAL)
set_target_properties(nova_official_ggml_base PROPERTIES
  IMPORTED_LOCATION "${NOVA_OFFICIAL_RUNTIME_LIB_DIR}/libggml-base.so"
)

add_library(nova-llama SHARED nova_llama.cpp)
target_compile_features(nova-llama PRIVATE cxx_std_17)
target_include_directories(nova-llama PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/../../../../vendor/llama.cpp/include"
  "${CMAKE_CURRENT_LIST_DIR}/../../../../vendor/llama.cpp/ggml/include"
)
target_link_libraries(nova-llama PRIVATE
  nova_official_llama
  nova_official_ggml
  nova_official_ggml_base
  android
  log
  dl
)
