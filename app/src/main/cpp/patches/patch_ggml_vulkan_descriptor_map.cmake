if(NOT DEFINED NOVA_VULKAN_SOURCE OR NOT EXISTS "\${NOVA_VULKAN_SOURCE}")
  message(FATAL_ERROR "NOVA: ggml Vulkan source missing for descriptor-map synchronization patch")
endif()

file(READ "\${NOVA_VULKAN_SOURCE}" _source)

set(_old_request [=[
static void ggml_pipeline_request_descriptor_sets(vk_device& device, vk_pipeline& pipeline, uint32_t n) {
    VK_LOG_DEBUG("ggml_pipeline_request_descriptor_sets(" << pipeline->name << ", " << n << ")");
    device->pipeline_descriptor_set_requirements[pipeline->name] += n;
    if (!pipeline->compiled) {
        pipeline->needed = true;
        device->need_compiles = true;
    }
}
]=])

set(_new_request [=[
static void ggml_pipeline_request_descriptor_sets(vk_device& device, vk_pipeline& pipeline, uint32_t n) {
    VK_LOG_DEBUG("ggml_pipeline_request_descriptor_sets(" << pipeline->name << ", " << n << ")");
    {
        // The device-wide maps are shared by backend contexts and shader compilation.
        // Serialize descriptor requirement updates with allocation and graph cleanup.
        std::lock_guard<std::mutex> guard(device->mutex);
        device->pipeline_descriptor_set_requirements[pipeline->name] += n;
    }
    if (!pipeline->compiled) {
        pipeline->needed = true;
        device->need_compiles = true;
    }
}
]=])

string(FIND "\${_source}" "\${_old_request}" _request_pos)
if(_request_pos EQUAL -1)
  message(FATAL_ERROR "NOVA: expected ggml_pipeline_request_descriptor_sets implementation not found")
endif()
string(REPLACE "\${_old_request}" "\${_new_request}" _source "\${_source}")

set(_old_cleanup [=[
    for (auto& dsr : ctx->device->pipeline_descriptor_set_requirements) {
        vk_pipeline_ref plr = ctx->device->pipelines[dsr.first];

        if (plr.expired()) {
            continue;
        }

        vk_pipeline pl = plr.lock();
        ggml_pipeline_cleanup(pl);
    }
]=])

set(_new_cleanup [=[
    {
        // Keep the shared requirement map and pipeline registry consistent while
        // graph cleanup resets per-pipeline descriptor cursors.
        std::lock_guard<std::mutex> guard(ctx->device->mutex);
        for (auto& dsr : ctx->device->pipeline_descriptor_set_requirements) {
            auto pipeline_it = ctx->device->pipelines.find(dsr.first);
            if (pipeline_it == ctx->device->pipelines.end()) {
                continue;
            }
            vk_pipeline pl = pipeline_it->second.lock();
            if (!pl) {
                continue;
            }
            ggml_pipeline_cleanup(pl);
        }
        // Clear atomically with iteration so a concurrent request cannot be
        // inserted between cleanup and clear and then silently discarded.
        ctx->device->pipeline_descriptor_set_requirements.clear();
    }
]=])

string(FIND "\${_source}" "\${_old_cleanup}" _cleanup_pos)
if(_cleanup_pos EQUAL -1)
  message(FATAL_ERROR "NOVA: expected ggml_vk_graph_cleanup descriptor loop not found")
endif()
string(REPLACE "\${_old_cleanup}" "\${_new_cleanup}" _source "\${_source}")

set(_old_clear "    ctx->device->pipeline_descriptor_set_requirements.clear();")
set(_new_clear [=[
    {
        std::lock_guard<std::mutex> guard(ctx->device->mutex);
        ctx->device->pipeline_descriptor_set_requirements.clear();
    }]=])
string(FIND "\${_source}" "\${_old_clear}" _clear_pos)
if(_clear_pos EQUAL -1)
  message(FATAL_ERROR "NOVA: expected descriptor requirement clear not found")
endif()
string(REPLACE "\${_old_clear}" "\${_new_clear}" _source "\${_source}")

file(WRITE "\${NOVA_VULKAN_SOURCE}" "\${_source}")
file(READ "\${NOVA_VULKAN_SOURCE}" _verify)

string(FIND "\${_verify}" "Serialize descriptor requirement updates" _request_verified)
string(FIND "\${_verify}" "Keep the shared requirement map and pipeline registry consistent" _cleanup_verified)
string(FIND "\${_verify}" "ctx->device->pipeline_descriptor_set_requirements.clear();" _clear_verified)
if(_request_verified EQUAL -1 OR _cleanup_verified EQUAL -1 OR _clear_verified EQUAL -1)
  message(FATAL_ERROR "NOVA: descriptor-map synchronization patch verification failed")
endif()

message(STATUS "NOVA: synchronized Vulkan descriptor-map request, allocation and cleanup")
