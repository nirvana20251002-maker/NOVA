if(NOT DEFINED NOVA_VULKAN_SOURCE OR NOT EXISTS "${NOVA_VULKAN_SOURCE}")
  message(FATAL_ERROR "NOVA: ggml Vulkan source missing for descriptor-map synchronization patch")
endif()

file(READ "${NOVA_VULKAN_SOURCE}" _source)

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
        // b5401 stores this map on the shared device; use its existing std::mutex.
        std::lock_guard<std::mutex> guard(device->mutex);
        device->pipeline_descriptor_set_requirements[pipeline->name] += n;
    }
    if (!pipeline->compiled) {
        pipeline->needed = true;
        device->need_compiles = true;
    }
}
]=])

string(FIND "${_source}" "${_old_request}" _request_pos)
if(_request_pos EQUAL -1)
  message(FATAL_ERROR "NOVA: expected b5401 descriptor request implementation not found")
endif()
string(REPLACE "${_old_request}" "${_new_request}" _source "${_source}")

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
        // Serialize lookup, descriptor cursor reset, and map clear against allocation.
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
        ctx->device->pipeline_descriptor_set_requirements.clear();
    }
]=])

string(FIND "${_source}" "${_old_cleanup}" _cleanup_pos)
if(_cleanup_pos EQUAL -1)
  message(FATAL_ERROR "NOVA: expected b5401 graph cleanup descriptor loop not found")
endif()
string(REPLACE "${_old_cleanup}" "${_new_cleanup}" _source "${_source}")

string(REGEX REPLACE "\\n    ctx->device->pipeline_descriptor_set_requirements.clear\\(\\);\\n" "\\n" _source "${_source}")

file(WRITE "${NOVA_VULKAN_SOURCE}" "${_source}")
file(READ "${NOVA_VULKAN_SOURCE}" _verify)
string(FIND "${_verify}" "std::lock_guard<std::mutex> guard(device->mutex);" _request_lock)
string(FIND "${_verify}" "auto pipeline_it = ctx->device->pipelines.find(dsr.first);" _safe_lookup)
string(FIND "${_verify}" "ctx->device->pipeline_descriptor_set_requirements.clear();" _atomic_clear)
string(REGEX MATCHALL "pipeline_descriptor_set_requirements\\.clear\\(\\);" _clear_calls "${_verify}")
list(LENGTH _clear_calls _clear_count)
if(_request_lock EQUAL -1 OR _safe_lookup EQUAL -1 OR _atomic_clear EQUAL -1 OR NOT _clear_count EQUAL 1)
  message(FATAL_ERROR "NOVA: descriptor-map synchronization patch verification failed")
endif()

message(STATUS "NOVA: serialized b5401 descriptor-map request and cleanup")
