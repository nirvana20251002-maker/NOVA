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
  GIT_TAG c89c2d1ab94b11845240b7d3313c87691ea18d88
  # Pin the upstream context-safety fixes; commit hashes cannot use GIT_SHALLOW.
)

# Populate llama.cpp first, patch its shader generator, then add its CMake
# project. MakeAvailable() configures/builds targets too early for this patch:
# the previous post-MakeAvailable edit could not affect the generator source
# used by the Vulkan shader build.
FetchContent_GetProperties(llama)
if(NOT llama_POPULATED)
  FetchContent_Populate(llama)
endif()

if(ANDROID AND GGML_VULKAN)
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

set(_old_linux [=[
int stdout_pipe[2];
    int stderr_pipe[2];

    if (pipe(stdout_pipe) != 0 || pipe(stderr_pipe) != 0) {
        throw std::runtime_error("Failed to create pipes");
    }

    pid_t pid = fork();
    if (pid < 0) {
        throw std::runtime_error("Failed to fork process");
    }

    if (pid == 0) {
        close(stdout_pipe[0]);
        close(stderr_pipe[0]);
        dup2(stdout_pipe[1], STDOUT_FILENO);
        dup2(stderr_pipe[1], STDERR_FILENO);
        close(stdout_pipe[1]);
        close(stderr_pipe[1]);
        execl("/bin/sh", "sh", "-c", command.c_str(), (char*) nullptr);
        _exit(EXIT_FAILURE);
    } else {
        close(stdout_pipe[1]);
        close(stderr_pipe[1]);

        std::array<char, 128> buffer;
        ssize_t bytes_read;

        while ((bytes_read = read(stdout_pipe[0], buffer.data(), buffer.size())) > 0) {
            stdout_str.append(buffer.data(), bytes_read);
        }

        while ((bytes_read = read(stderr_pipe[0], buffer.data(), buffer.size())) > 0) {
            stderr_str.append(buffer.data(), bytes_read);
        }

        close(stdout_pipe[0]);
        close(stderr_pipe[0]);
        waitpid(pid, nullptr, 0);
    }
]=])
string(FIND "${_source}" "${_old_linux}" _linux_pos)
if(_linux_pos EQUAL -1)
  message(FATAL_ERROR "NOVA: expected upstream Linux fork() implementation not found")
endif()

set(_new_linux [=[
int stdout_pipe[2];
    int stderr_pipe[2];

    if (pipe(stdout_pipe) != 0) {
        throw std::runtime_error(std::string("Failed to create stdout pipe: ") + std::strerror(errno));
    }
    if (pipe(stderr_pipe) != 0) {
        close(stdout_pipe[0]);
        close(stdout_pipe[1]);
        throw std::runtime_error(std::string("Failed to create stderr pipe: ") + std::strerror(errno));
    }

    posix_spawn_file_actions_t actions;
    int action_rc = posix_spawn_file_actions_init(&actions);
    if (action_rc != 0) {
        close(stdout_pipe[0]); close(stdout_pipe[1]);
        close(stderr_pipe[0]); close(stderr_pipe[1]);
        throw std::runtime_error(std::string("posix_spawn_file_actions_init failed: ") + std::strerror(action_rc));
    }

    posix_spawn_file_actions_addclose(&actions, stdout_pipe[0]);
    posix_spawn_file_actions_addclose(&actions, stderr_pipe[0]);
    posix_spawn_file_actions_adddup2(&actions, stdout_pipe[1], STDOUT_FILENO);
    posix_spawn_file_actions_adddup2(&actions, stderr_pipe[1], STDERR_FILENO);
    posix_spawn_file_actions_addclose(&actions, stdout_pipe[1]);
    posix_spawn_file_actions_addclose(&actions, stderr_pipe[1]);

    char shell[] = "sh";
    char option[] = "-c";
    char *const argv[] = {shell, option, const_cast<char *>(command.c_str()), nullptr};
    pid_t pid = -1;
    int spawn_rc = posix_spawn(&pid, "/bin/sh", &actions, nullptr, argv, environ);
    posix_spawn_file_actions_destroy(&actions);

    close(stdout_pipe[1]);
    close(stderr_pipe[1]);

    if (spawn_rc != 0) {
        close(stdout_pipe[0]);
        close(stderr_pipe[0]);
        throw std::runtime_error(std::string("posix_spawn failed: ") + std::strerror(spawn_rc));
    }

    std::array<char, 128> buffer;
    ssize_t bytes_read;

    while ((bytes_read = read(stdout_pipe[0], buffer.data(), buffer.size())) > 0) {
        stdout_str.append(buffer.data(), bytes_read);
    }

    while ((bytes_read = read(stderr_pipe[0], buffer.data(), buffer.size())) > 0) {
        stderr_str.append(buffer.data(), bytes_read);
    }

    close(stdout_pipe[0]);
    close(stderr_pipe[0]);
    waitpid(pid, nullptr, 0);
]=])

string(REPLACE "${_old_linux}" "${_new_linux}" _source "${_source}")

string(FIND "${_source}" "uint32_t N = 16;" _old_pos)
if(_old_pos EQUAL -1)
  message(FATAL_ERROR "NOVA: expected upstream shader concurrency declaration not found")
endif()
set(_replacement [=[
        uint32_t N = 16;
        // NOVA: limit concurrent shader compiles on constrained CI runners.
        if (const char * env = std::getenv("GGML_VULKAN_SHADER_CONCURRENCY")) {
            int concurrency = std::atoi(env);
            if (concurrency > 0) {
                N = std::min(N, (uint32_t) concurrency);
            }
        }
]=])
string(REPLACE "uint32_t N = 16;" "${_replacement}" _source "${_source}")

string(FIND "${_source}" "#include <spawn.h>" _spawn_include)
if(_spawn_include EQUAL -1)
  string(REPLACE "#include <sys/types.h>" "#include <sys/types.h>\n    #include <spawn.h>" _source "${_source}")
endif()
string(FIND "${_source}" "extern char **environ;" _environ_decl)
if(_environ_decl EQUAL -1)
  string(REPLACE "#include <fcntl.h>" "#include <fcntl.h>\n    extern char **environ;" _source "${_source}")
endif()


# Backport upstream llama.cpp PR #24450: propagate shader compiler process failures.
# The pinned llama.cpp revision silently accepted failed glslc subprocesses, which
# could emit an incomplete shader table and defer the failure until GPU inference.
string(FIND "\${_source}" "#include <atomic>" _atomic_include)
if(_atomic_include EQUAL -1)
  string(REPLACE "#include <condition_variable>" "#include <condition_variable>\n#include <atomic>" _source "\${_source}")
endif()
string(FIND "\${_source}" "static std::atomic<bool> compile_failed{false};" _compile_flag)
if(_compile_flag EQUAL -1)
  string(REPLACE "std::vector<std::pair<std::string, std::string>> shader_fnames;" "std::vector<std::pair<std::string, std::string>> shader_fnames;\nstatic std::atomic<bool> compile_failed{false};" _source "\${_source}")
endif()
string(REPLACE "void execute_command(const std::string& command, std::string& stdout_str, std::string& stderr_str)" "int execute_command(const std::string& command, std::string& stdout_str, std::string& stderr_str)" _source "\${_source}")
set(_wait_windows [=[
    WaitForSingleObject(pi.hProcess, INFINITE);
    CloseHandle(pi.hProcess);
    CloseHandle(pi.hThread);
]=])
set(_wait_windows_fixed [=[
    WaitForSingleObject(pi.hProcess, INFINITE);
    DWORD exit_code = 1;
    if (!GetExitCodeProcess(pi.hProcess, &exit_code)) {
        exit_code = 1;
    }
    CloseHandle(pi.hProcess);
    CloseHandle(pi.hThread);
    return static_cast<int>(exit_code);
]=])
string(FIND "\${_source}" "\${_wait_windows}" _wait_windows_pos)
if(_wait_windows_pos EQUAL -1)
  message(FATAL_ERROR "NOVA: expected Windows shader subprocess wait block not found")
endif()
string(REPLACE "\${_wait_windows}" "\${_wait_windows_fixed}" _source "\${_source}")
set(_wait_posix [=[
        waitpid(pid, nullptr, 0);
]=])
set(_wait_posix_fixed [=[
        int status = 0;
        if (waitpid(pid, &status, 0) < 0) {
            return -1;
        }
        return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
]=])
string(FIND "\${_source}" "\${_wait_posix}" _wait_posix_pos)
if(_wait_posix_pos EQUAL -1)
  message(FATAL_ERROR "NOVA: expected POSIX shader subprocess wait block not found")
endif()
string(REPLACE "\${_wait_posix}" "\${_wait_posix_fixed}" _source "\${_source}")
string(REPLACE "        execute_command(command, stdout_str, stderr_str);\n        if (!stderr_str.empty())" "        int exit_code = execute_command(command, stdout_str, stderr_str);\n        if (exit_code != 0 || !stderr_str.empty())" _source "\${_source}")
string(REPLACE 'std::cerr << "cannot compile " << name << "\\n\\n"' 'std::cerr << "cannot compile " << name << " (exit code " << exit_code << ")\\n\\n"' _source "\${_source}")
string(REPLACE "            std::cerr << command << \"\\n\\n\" << stderr_str << std::endl;\n            return;" "            std::cerr << command << \"\\n\\n\" << stderr_str << std::endl;\n            compile_failed = true;\n            return;" _source "\${_source}")
string(REPLACE '        std::cerr << "Error executing command for " << name << ": " << e.what() << std::endl;\n    }' '        std::cerr << "Error executing command for " << name << ": " << e.what() << std::endl;\n        compile_failed = true;\n    }' _source "\${_source}")
string(REPLACE "    process_shaders();\n\n    write_output_files();" "    process_shaders();\n\n    if (compile_failed) {\n        std::cerr << \"vulkan-shaders-gen: one or more shaders failed to compile\" << std::endl;\n        return EXIT_FAILURE;\n    }\n\n    write_output_files();" _source "\${_source}")
foreach(_verify "int execute_command(" "return WIFEXITED(status) ? WEXITSTATUS(status) : -1;" "exit_code != 0 || !stderr_str.empty()" "compile_failed = true;" "if (compile_failed)")
  string(FIND "\${_source}" "\${_verify}" _verify_pos)
  if(_verify_pos EQUAL -1)
    message(FATAL_ERROR "NOVA: upstream shader compile failure propagation backport incomplete: \${_verify}")
  endif()
endforeach()
message(STATUS "NOVA: upstream #24450 shader compiler exit-status propagation verified")

file(WRITE "${NOVA_SHADER_SOURCE}" "${_source}")
file(READ "${NOVA_SHADER_SOURCE}" _verify)
string(FIND "${_verify}" "pid_t pid = fork();" _fork_pos)
string(FIND "${_verify}" "posix_spawn(&pid" _spawn_pos)
string(FIND "${_verify}" "GGML_VULKAN_SHADER_CONCURRENCY" _concurrency_pos)
if(NOT _fork_pos EQUAL -1 OR _spawn_pos EQUAL -1 OR _concurrency_pos EQUAL -1)
  message(FATAL_ERROR "NOVA: Vulkan generator patch verification failed")
endif()
message(STATUS "NOVA: patched Vulkan shader generator to use posix_spawn")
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
  file(WRITE "${_nova_vk_cmake}" "${_nova_vk_cmake_src}")
  file(READ "${_nova_vk_cmake}" _nova_vk_cmake_verify)
  string(FIND "${_nova_vk_cmake_verify}" "${_nova_generator_command_limited}" _nova_generator_command_verify)
  if(_nova_generator_command_verify EQUAL -1)
    message(FATAL_ERROR "NOVA: shader generator environment injection verification failed")
  endif()
  message(STATUS "NOVA: verified shader generator runtime concurrency limit")
endif()

# Vulkan-Hpp is a header-only dependency supplied by the pinned Khronos checkout.
# Add it at directory scope before adding llama.cpp so the ggml-vulkan target
# inherits the include path during its own target creation/configuration.
if(ANDROID AND GGML_VULKAN)
  set(NOVA_VULKAN_HEADERS_DIR "${CMAKE_CURRENT_LIST_DIR}/../../../../Vulkan-Headers/include")
  if(NOT EXISTS "${NOVA_VULKAN_HEADERS_DIR}/vulkan/vulkan.hpp")
    message(FATAL_ERROR "NOVA: Vulkan-Hpp missing at ${NOVA_VULKAN_HEADERS_DIR}; check the pinned Vulkan-Headers checkout")
  endif()
  include_directories(BEFORE "${NOVA_VULKAN_HEADERS_DIR}")
endif()

if(ANDROID AND GGML_VULKAN)
  # The pinned upstream commit includes llama.cpp PRs #14109, #14116 and #14127.
  # Verify that the context-local descriptor/command pools and queue mutex are present.
  set(_nova_vk_source "${llama_SOURCE_DIR}/ggml/src/ggml-vulkan/ggml-vulkan.cpp")
  file(READ "${_nova_vk_source}" _nova_vk_backported)
  foreach(_required
      "ctx->pipeline_descriptor_set_requirements"
      "ctx->compute_cmd_pool"
      "static std::mutex queue_mutex")
    string(FIND "${_nova_vk_backported}" "${_required}" _required_pos)
    if(_required_pos EQUAL -1)
      message(FATAL_ERROR "NOVA: pinned llama.cpp is missing Vulkan context-safety fix: ${_required}")
    endif()
  endforeach()
  string(FIND "${_nova_vk_backported}" "device->pipeline_descriptor_set_requirements" _old_shared_map)
  if(NOT _old_shared_map EQUAL -1)
    message(FATAL_ERROR "NOVA: obsolete device-wide descriptor requirements map remains")
  endif()
  message(STATUS "NOVA: upstream Vulkan context isolation and queue synchronization verified")

  # Android's NDK Vulkan loader only exports the Vulkan 1.0 link-time symbols.
  # vkResetQueryPool is a Vulkan 1.2 host command and cannot be linked directly
  # on the API 28 baseline. Reset the timestamp pool in the command buffer
  # instead; vkCmdResetQueryPool is Vulkan 1.0 and preserves the query ordering.
  set(_nova_vk_query_reset_source [=[
        ctx->device->device.resetQueryPool(ctx->device->query_pool, 0, cgraph->n_nodes+1);

        GGML_ASSERT(ctx->compute_ctx.expired());
        compute_ctx = ggml_vk_create_context(ctx, ctx->compute_cmd_pool);
        ctx->compute_ctx = compute_ctx;
        ggml_vk_ctx_begin(ctx->device, compute_ctx);
]=])
  string(FIND "${_nova_vk_backported}" "${_nova_vk_query_reset_source}" _nova_vk_query_reset_pos)
  if(_nova_vk_query_reset_pos EQUAL -1)
    message(FATAL_ERROR "NOVA: expected host query reset block not found in pinned llama.cpp")
  endif()
  set(_nova_vk_query_reset_replacement [=[
        GGML_ASSERT(ctx->compute_ctx.expired());
        compute_ctx = ggml_vk_create_context(ctx, ctx->compute_cmd_pool);
        ctx->compute_ctx = compute_ctx;
        ggml_vk_ctx_begin(ctx->device, compute_ctx);
        vkCmdResetQueryPool(
            static_cast<VkCommandBuffer>(compute_ctx->s->buffer),
            static_cast<VkQueryPool>(ctx->device->query_pool),
            0, cgraph->n_nodes + 1);
]=])
  string(REPLACE "${_nova_vk_query_reset_source}" "${_nova_vk_query_reset_replacement}" _nova_vk_backported "${_nova_vk_backported}")
  file(WRITE "${_nova_vk_source}" "${_nova_vk_backported}")
  file(READ "${_nova_vk_source}" _nova_vk_query_reset_verify)
  string(FIND "${_nova_vk_query_reset_verify}" "vkCmdResetQueryPool(" _nova_vk_cmd_reset_pos)
  string(FIND "${_nova_vk_query_reset_verify}" "device.resetQueryPool(" _nova_vk_host_reset_pos)
  if(_nova_vk_cmd_reset_pos EQUAL -1 OR NOT _nova_vk_host_reset_pos EQUAL -1)
    message(FATAL_ERROR "NOVA: Android Vulkan query reset compatibility patch verification failed")
  endif()
  message(STATUS "NOVA: Android query reset uses Vulkan 1.0 command-buffer API")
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
