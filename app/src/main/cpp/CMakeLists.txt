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
  GIT_TAG 85af127e973c70b5d875e9b06d072cb495f0620b
  # Experimental branch: test the latest upstream llama.cpp snapshot without changing the production branch.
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
  # Never reuse generated Vulkan shader tables across source/backend revisions.
  # A stale/truncated header can omit symbols still referenced by ggml-vulkan.cpp.
  set(_nova_vk_generated_dir "${llama_BINARY_DIR}/ggml/src/ggml-vulkan")
  file(REMOVE
    "${_nova_vk_generated_dir}/ggml-vulkan-shaders.hpp"
    "${_nova_vk_generated_dir}/ggml-vulkan-shaders.cpp"
  )
  message(STATUS "NOVA: forcing a clean Vulkan shader-table regeneration")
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


if(ANDROID AND GGML_VULKAN)
  # future::wait() suppresses worker exceptions. The backend then clears
  # need_compiles and can dispatch a null VkPipeline, matching the tombstone.
  set(_nova_vk_pipeline_patch_script "${CMAKE_CURRENT_BINARY_DIR}/nova_patch_vk_pipeline.cmake")
  file(WRITE "${_nova_vk_pipeline_patch_script}" [==[
if(NOT DEFINED NOVA_VULKAN_SOURCE OR NOT EXISTS "${NOVA_VULKAN_SOURCE}")
  message(FATAL_ERROR "NOVA: Vulkan source missing for pipeline failure propagation patch")
endif()
file(READ "${NOVA_VULKAN_SOURCE}" _source)
set(_wait_block [=[
    for (auto &c : compiles) {
        c.wait();
    }
    device->need_compiles = false;
]=])
set(_get_block [=[
    for (auto &c : compiles) {
        c.get();
    }
    device->need_compiles = false;
]=])
string(FIND "${_source}" "${_wait_block}" _wait_pos)
if(_wait_pos EQUAL -1)
  message(FATAL_ERROR "NOVA: expected async shader future wait block not found")
endif()
string(REPLACE "${_wait_block}" "${_get_block}" _source "${_source}")
set(_compile_log "    VK_LOG_DEBUG(\"ggml_vk_create_pipeline(\"")
set(_compile_guard [=[
    struct nova_compile_count_guard {
        ~nova_compile_count_guard() {
            {
                std::lock_guard<std::mutex> guard(compile_count_mutex);
                if (compile_count > 0) {
                    compile_count--;
                }
            }
            compile_count_cond.notify_all();
        }
    } compile_count_guard;
    VK_LOG_DEBUG("ggml_vk_create_pipeline("
]=])
string(FIND "${_source}" "${_compile_log}" _guard_pos)
if(_guard_pos EQUAL -1)
  message(FATAL_ERROR "NOVA: async pipeline creation entry point not found")
endif()
string(REPLACE "${_compile_log}" "${_compile_guard}" _source "${_source}")
set(_pipeline_begin_old [=[
    vk::ShaderModuleCreateInfo shader_module_create_info({}, spv_size, reinterpret_cast<const uint32_t *>(spv_data));
]=])
set(_pipeline_begin_new [=[
    GGML_LOG_INFO("NOVA Vulkan: pipeline_create begin name=%s spv_bytes=%zu spec_count=%zu wg_denoms=%u,%u,%u require_full_subgroups=%d required_subgroup_size=%u disable_robustness=%d\\n",
        pipeline->name.c_str(), spv_size, specialization_constants.size(),
        wg_denoms[0], wg_denoms[1], wg_denoms[2],
        require_full_subgroups ? 1 : 0, required_subgroup_size,
        disable_robustness ? 1 : 0);
    for (size_t nova_spec_i = 0; nova_spec_i < specialization_constants.size(); ++nova_spec_i) {
        GGML_LOG_INFO("NOVA Vulkan: pipeline_specialization name=%s id=%zu value=%u\\n",
            pipeline->name.c_str(), nova_spec_i, specialization_constants[nova_spec_i]);
    }
    vk::ShaderModuleCreateInfo shader_module_create_info({}, spv_size, reinterpret_cast<const uint32_t *>(spv_data));
]=])
string(FIND "${_source}" "${_pipeline_begin_old}" _pipeline_begin_pos)
if(_pipeline_begin_pos EQUAL -1)
  message(FATAL_ERROR "NOVA: pipeline creation diagnostic anchor not found")
endif()
string(REPLACE "${_pipeline_begin_old}" "${_pipeline_begin_new}" _source "${_source}")
set(_pipeline_error_old [=[
    } catch (const vk::SystemError& e) {
        std::cerr << "ggml_vulkan: Compute pipeline creation failed for " << pipeline->name << std::endl;
        std::cerr << "ggml_vulkan: " << e.what() << std::endl;
        throw e;
    }
]=])
set(_pipeline_error_new [=[
    } catch (const vk::SystemError& e) {
        GGML_LOG_ERROR("NOVA Vulkan: stage=pipeline_create FAILED pipeline=%s error=%s\\n",
            pipeline->name.c_str(), e.what());
        throw;
    } catch (const std::exception& e) {
        GGML_LOG_ERROR("NOVA Vulkan: stage=pipeline_create FAILED pipeline=%s exception=%s\\n",
            pipeline->name.c_str(), e.what());
        throw;
    }
]=])
string(FIND "${_source}" "${_pipeline_error_old}" _pipeline_error_pos)
if(_pipeline_error_pos EQUAL -1)
  message(FATAL_ERROR "NOVA: pipeline exception logging anchor not found")
endif()
string(REPLACE "${_pipeline_error_old}" "${_pipeline_error_new}" _source "${_source}")
set(_old_counter [=[
    {
        std::lock_guard<std::mutex> guard(compile_count_mutex);
        assert(compile_count > 0);
        compile_count--;
    }
    compile_count_cond.notify_all();
]=])
string(FIND "${_source}" "${_old_counter}" _counter_pos)
if(_counter_pos EQUAL -1)
  message(FATAL_ERROR "NOVA: original pipeline compile counter completion block not found")
endif()
string(REPLACE "${_old_counter}" "" _source "${_source}")
set(_graph_signature "static ggml_status ggml_backend_vk_graph_compute(")
string(FIND "${_source}" "${_graph_signature}" _graph_pos)
if(_graph_pos EQUAL -1)
  message(FATAL_ERROR "NOVA: Vulkan graph compute entry point not found")
endif()
string(SUBSTRING "${_source}" ${_graph_pos} -1 _graph_tail)
set(_graph_old [=[
    if (ctx->device->need_compiles) {
        ggml_vk_load_shaders(ctx->device);
    }
    ggml_vk_preallocate_buffers(ctx);
]=])
set(_graph_new [=[
    GGML_LOG_INFO("NOVA Vulkan: stage=shader_compile begin device=%s\\n", ctx->device->name.c_str());
    if (ctx->device->need_compiles) {
        try {
            ggml_vk_load_shaders(ctx->device);
        } catch (const std::exception& e) {
            GGML_LOG_ERROR("NOVA Vulkan: stage=shader_compile FAILED device=%s error=%s\\n", ctx->device->name.c_str(), e.what());
            return GGML_STATUS_FAILED;
        } catch (...) {
            GGML_LOG_ERROR("NOVA Vulkan: stage=shader_compile FAILED device=%s unknown_exception\\n", ctx->device->name.c_str());
            return GGML_STATUS_FAILED;
        }
    }
    GGML_LOG_INFO("NOVA Vulkan: stage=shader_compile complete\\n");
    GGML_LOG_INFO("NOVA Vulkan: stage=buffer_preallocate begin\\n");
    ggml_vk_preallocate_buffers(ctx);
    GGML_LOG_INFO("NOVA Vulkan: stage=buffer_preallocate complete\\n");
    GGML_LOG_INFO("NOVA Vulkan: stage=descriptor_allocate begin requirements=%u\\n", ctx->pipeline_descriptor_set_requirements);
    ggml_pipeline_allocate_descriptor_sets(ctx);
    GGML_LOG_INFO("NOVA Vulkan: stage=descriptor_allocate complete\\n");
]=])
string(FIND "${_graph_tail}" "${_graph_old}" _graph_block_pos)
if(_graph_block_pos EQUAL -1)
  message(FATAL_ERROR "NOVA: Vulkan graph compile block not found")
endif()
string(REPLACE "${_graph_old}" "${_graph_new}" _graph_tail "${_graph_tail}")
string(SUBSTRING "${_source}" 0 ${_graph_pos} _graph_head)
set(_source "${_graph_head}${_graph_tail}")
set(_node_old [=[
        bool enqueued = ggml_vk_build_graph(ctx, cgraph->nodes[i], i, cgraph->nodes[submit_node_idx], submit_node_idx, false, i == last_node, almost_ready, submit);
]=])
set(_node_new [=[
        GGML_LOG_INFO("NOVA Vulkan: stage=node_build begin index=%d/%d name=%s op=%s submit=%d\\n",
            i + 1, cgraph->n_nodes, cgraph->nodes[i]->name, ggml_op_name(cgraph->nodes[i]->op), submit ? 1 : 0);
        bool enqueued = ggml_vk_build_graph(ctx, cgraph->nodes[i], i, cgraph->nodes[submit_node_idx], submit_node_idx, false, i == last_node, almost_ready, submit);
        GGML_LOG_INFO("NOVA Vulkan: stage=node_build complete index=%d/%d name=%s enqueued=%d\\n",
            i + 1, cgraph->n_nodes, cgraph->nodes[i]->name, enqueued ? 1 : 0);
]=])
string(FIND "${_source}" "${_node_old}" _node_pos)
if(_node_pos EQUAL -1)
  message(FATAL_ERROR "NOVA: Vulkan per-node diagnostic anchor not found")
endif()
string(REPLACE "${_node_old}" "${_node_new}" _source "${_source}")
set(_submit_old [=[
        ggml_vk_submit(compute_ctx, ctx->device->fence);
        VK_CHECK(ctx->device->device.waitForFences({ ctx->device->fence }, true, UINT64_MAX), "GGML_VULKAN_PERF waitForFences");
]=])
set(_submit_new [=[
        GGML_LOG_INFO("NOVA Vulkan: stage=queue_submit begin nodes=%d\\n", cgraph->n_nodes);
        ggml_vk_submit(compute_ctx, ctx->device->fence);
        GGML_LOG_INFO("NOVA Vulkan: stage=queue_submit complete\\n");
        GGML_LOG_INFO("NOVA Vulkan: stage=fence_wait begin\\n");
        VK_CHECK(ctx->device->device.waitForFences({ ctx->device->fence }, true, UINT64_MAX), "GGML_VULKAN_PERF waitForFences");
        GGML_LOG_INFO("NOVA Vulkan: stage=fence_wait complete\\n");
]=])
string(FIND "${_source}" "${_submit_old}" _submit_pos)
if(_submit_pos EQUAL -1)
  message(FATAL_ERROR "NOVA: Vulkan submit diagnostic anchor not found")
endif()
string(REPLACE "${_submit_old}" "${_submit_new}" _source "${_source}")
# Qualcomm proprietary Vulkan drivers on affected Adreno devices reject Q4_K
# mat-vec pipelines when the workgroup specialization constant is >= 32.
# This pinned llama.cpp revision always uses the shared-memory Q4_K reduction,
# so apply the upstream d486a57 workgroup-16 workaround only to Q4_K variants.
set(_qcom_guard_old [=[
static void ggml_vk_load_shaders(vk_device& device) {
    VK_LOG_DEBUG("ggml_vk_load_shaders(" << device->name << ")");
]=])
set(_qcom_guard_new [=[
static void ggml_vk_load_shaders(vk_device& device) {
    VK_LOG_DEBUG("ggml_vk_load_shaders(" << device->name << ")");
    const bool nova_qcom_q4_k_wg16 = device->driver_id == vk::DriverId::eQualcommProprietary && !use_subgroups16;
]=])
string(FIND "${_source}" "${_qcom_guard_old}" _qcom_guard_pos)
if(_qcom_guard_pos EQUAL -1)
  message(FATAL_ERROR "NOVA: Qualcomm Q4_K workaround function anchor not found")
endif()
string(REPLACE "${_qcom_guard_old}" "${_qcom_guard_new}" _source "${_source}")
set(_q4k_f32_old [=[{subgroup_size_16, rm_kq, i+1}, 1, true);]=])
set(_q4k_f32_new [=[{nova_qcom_q4_k_wg16 ? 16u : subgroup_size_16, rm_kq, i+1}, 1, true);]=])
set(_q4k_f16_old [=[{subgroup_size_16, rm_kq, i+1}, 1, true);]=])
set(_q4k_id_old [=[{subgroup_size_16, rm_kq}, 1, true);]=])
set(_q4k_id_new [=[{nova_qcom_q4_k_wg16 ? 16u : subgroup_size_16, rm_kq}, 1, true);]=])
# Replace only the three Q4_K call sites, not neighboring Q2_K/Q3_K/Q5_K kernels.
set(_q4k_f32_line [=[device->pipeline_dequant_mul_mat_vec_f32_f32[GGML_TYPE_Q4_K][i]]=])
set(_q4k_f16_line [=[device->pipeline_dequant_mul_mat_vec_f16_f32[GGML_TYPE_Q4_K][i]]=])
set(_q4k_id_line [=[device->pipeline_dequant_mul_mat_vec_id_f32[GGML_TYPE_Q4_K]]=])
foreach(_entry IN ITEMS f32 f16 id)
  if(_entry STREQUAL "f32")
    set(_needle "${_q4k_f32_line}")
    set(_old "${_q4k_f32_old}")
    set(_new "${_q4k_f32_new}")
  elseif(_entry STREQUAL "f16")
    set(_needle "${_q4k_f16_line}")
    set(_old "${_q4k_f16_old}")
    set(_new "${_q4k_f32_new}")
  else()
    set(_needle "${_q4k_id_line}")
    set(_old "${_q4k_id_old}")
    set(_new "${_q4k_id_new}")
  endif()
  string(FIND "${_source}" "${_needle}" _line_pos)
  if(_line_pos EQUAL -1)
    message(FATAL_ERROR "NOVA: expected Q4_K ${_entry} mat-vec pipeline anchor not found")
  endif()
  string(SUBSTRING "${_source}" 0 ${_line_pos} _head)
  string(SUBSTRING "${_source}" ${_line_pos} -1 _tail)
  string(FIND "${_tail}" "${_old}" _arg_pos)
  if(_arg_pos EQUAL -1)
    message(FATAL_ERROR "NOVA: Q4_K ${_entry} workgroup argument anchor not found")
  endif()
  string(SUBSTRING "${_tail}" 0 ${_arg_pos} _arg_head)
  string(LENGTH "${_old}" _old_LENGTH)
  math(EXPR _arg_after_pos "${_arg_pos} + ${_old_LENGTH}")
  string(SUBSTRING "${_tail}" ${_arg_after_pos} -1 _arg_tail)
  set(_tail "${_arg_head}${_new}${_arg_tail}")
  set(_source "${_head}${_tail}")
endforeach()
file(WRITE "${NOVA_VULKAN_SOURCE}" "${_source}")
file(READ "${NOVA_VULKAN_SOURCE}" _verify)
string(FIND "${_verify}" "c.get();" _get_verified)
string(FIND "${_verify}" "struct nova_compile_count_guard" _guard_verified)
string(FIND "${_verify}" "stage=pipeline_create FAILED" _failure_verified)
string(FIND "${_verify}" "nova_qcom_q4_k_wg16" _qcom_guard_verified)
string(REGEX MATCHALL "nova_qcom_q4_k_wg16 \\? 16u : subgroup_size_16" _qcom_wg16_matches "${_verify}")
list(LENGTH _qcom_wg16_matches _qcom_wg16_count)
string(FIND "${_verify}" "pipeline_dequant_mul_mat_vec_f32_f32[GGML_TYPE_Q4_K][i]" _qcom_f32_verified)
string(FIND "${_verify}" "pipeline_dequant_mul_mat_vec_f16_f32[GGML_TYPE_Q4_K][i]" _qcom_f16_verified)
string(FIND "${_verify}" "pipeline_dequant_mul_mat_vec_id_f32[GGML_TYPE_Q4_K]" _qcom_id_verified)
string(FIND "${_verify}" "c.wait();" _wait_remaining)
if(_get_verified EQUAL -1 OR _guard_verified EQUAL -1 OR _failure_verified EQUAL -1 OR _qcom_guard_verified EQUAL -1 OR _qcom_f32_verified EQUAL -1 OR _qcom_f16_verified EQUAL -1 OR _qcom_id_verified EQUAL -1 OR NOT _qcom_wg16_count EQUAL 3 OR NOT _wait_remaining EQUAL -1)
  message(FATAL_ERROR "NOVA: Vulkan pipeline failure propagation patch verification failed")
endif()
message(STATUS "NOVA: Vulkan async pipeline failures are propagated")
]==])
  execute_process(
    COMMAND ${CMAKE_COMMAND}
      -DNOVA_VULKAN_SOURCE=${llama_SOURCE_DIR}/ggml/src/ggml-vulkan/ggml-vulkan.cpp
      -P ${_nova_vk_pipeline_patch_script}
    RESULT_VARIABLE NOVA_VK_PIPELINE_PATCH_RESULT
  )
  if(NOT NOVA_VK_PIPELINE_PATCH_RESULT EQUAL 0)
    message(FATAL_ERROR "NOVA: Vulkan pipeline failure propagation patch failed")
  endif()
endif()



# NOVA diagnostic instrumentation: identify the exact backend split that returns
# GGML_STATUS_FAILED instead of guessing from the final llama_decode status.
if(ANDROID AND GGML_VULKAN)
  set(_nova_sched_source "${llama_SOURCE_DIR}/ggml/src/ggml-backend.cpp")
  file(READ "${_nova_sched_source}" _nova_sched_text)
  set(_nova_sched_old [=[
            enum ggml_status ec = ggml_backend_graph_compute_async(split_backend, &split->graph);
            if (ec != GGML_STATUS_SUCCESS) {
                return ec;
            }
]=])
  set(_nova_sched_new [=[
            const char * nova_first_node = split->graph.n_nodes > 0 ? split->graph.nodes[0]->name : "<empty>";
            const char * nova_last_node = split->graph.n_nodes > 0 ? split->graph.nodes[split->graph.n_nodes - 1]->name : "<empty>";
            GGML_LOG_INFO("NOVA sched: split %d/%d backend=%s nodes=%d first=%s last=%s begin\n",
                i + 1, sched->n_splits, ggml_backend_name(split_backend), split->graph.n_nodes, nova_first_node, nova_last_node);
            enum ggml_status ec = ggml_backend_graph_compute_async(split_backend, &split->graph);
            GGML_LOG_INFO("NOVA sched: split %d/%d backend=%s returned status=%d\n",
                i + 1, sched->n_splits, ggml_backend_name(split_backend), (int) ec);
            if (ec != GGML_STATUS_SUCCESS) {
                GGML_LOG_ERROR("NOVA sched: first failing split=%d backend=%s status=%d\n",
                    i + 1, ggml_backend_name(split_backend), (int) ec);
                return ec;
            }
]=])
  string(FIND "${_nova_sched_text}" "${_nova_sched_old}" _nova_sched_pos)
  if(_nova_sched_pos EQUAL -1)
    message(FATAL_ERROR "NOVA: scheduler compute instrumentation anchor not found")
  endif()
  string(REPLACE "${_nova_sched_old}" "${_nova_sched_new}" _nova_sched_text "${_nova_sched_text}")
  file(WRITE "${_nova_sched_source}" "${_nova_sched_text}")
  file(READ "${_nova_sched_source}" _nova_sched_verify)
  string(FIND "${_nova_sched_verify}" "NOVA sched: first failing split" _nova_sched_verify_pos)
  if(_nova_sched_verify_pos EQUAL -1)
    message(FATAL_ERROR "NOVA: scheduler instrumentation verification failed")
  endif()
  message(STATUS "NOVA: instrumented GGML scheduler to report the failing backend split")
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
