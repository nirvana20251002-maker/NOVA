#include <jni.h>
#include <string>
#include <cstring>
#include <vector>
#include <algorithm>
#include <mutex>
#include <atomic>
#include <chrono>
#include <android/log.h>
#include <cstdarg>
#include <cstdio>
#include <thread>
#include <dlfcn.h>
#include "llama.h"

static std::mutex g_diag_mutex;
static std::string g_diag_log;
static void nova_log(int priority, const char * format, ...) {
    char line[1200];
    va_list args;
    va_start(args, format);
    vsnprintf(line, sizeof(line), format, args);
    va_end(args);
    __android_log_write(priority, "NOVA-LLAMA", line);
    std::lock_guard<std::mutex> lock(g_diag_mutex);
    g_diag_log.append(line).append("\n");
    if (g_diag_log.size() > 128 * 1024) g_diag_log.erase(0, g_diag_log.size() - 96 * 1024);
}
#define NOVA_LOGI(...) nova_log(ANDROID_LOG_INFO, __VA_ARGS__)
#define NOVA_LOGE(...) nova_log(ANDROID_LOG_ERROR, __VA_ARGS__)

static llama_model * g_model = nullptr;
static llama_context * g_ctx = nullptr;
static llama_sampler * g_sampler = nullptr;
static std::mutex g_mutex;
static std::once_flag g_backend_once;
// Keep the selected backend device list alive for the full model lifetime.
static ggml_backend_dev_t g_opencl_devices[2] = {nullptr, nullptr};
static std::atomic<bool> g_cancel_requested{false};
static constexpr int MAX_PROMPT_TOKENS = 1536;

static bool nova_abort_callback(void *) {
    return g_cancel_requested.load(std::memory_order_relaxed);
}


static std::string jstring_to_utf8(JNIEnv * env, jstring value) {
    if (!value) return {};
    const jchar * chars = env->GetStringChars(value, nullptr);
    if (!chars) return {};
    const jsize length = env->GetStringLength(value);
    std::string out;
    out.reserve(static_cast<size_t>(length) * 3);
    for (jsize i = 0; i < length; ++i) {
        uint32_t cp = chars[i];
        if (cp >= 0xD800 && cp <= 0xDBFF && i + 1 < length &&
            chars[i + 1] >= 0xDC00 && chars[i + 1] <= 0xDFFF) {
            cp = 0x10000 + ((cp - 0xD800) << 10) + (chars[++i] - 0xDC00);
        } else if (cp >= 0xD800 && cp <= 0xDFFF) {
            cp = 0xFFFD;
        }
        if (cp <= 0x7F) out.push_back(static_cast<char>(cp));
        else if (cp <= 0x7FF) {
            out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else if (cp <= 0xFFFF) {
            out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else {
            out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        }
    }
    env->ReleaseStringChars(value, chars);
    return out;
}

static jstring utf8_to_jstring(JNIEnv * env, const std::string & value) {
    std::vector<jchar> out;
    out.reserve(value.size());
    for (size_t i = 0; i < value.size();) {
        const unsigned char c = static_cast<unsigned char>(value[i++]);
        uint32_t cp = c;
        if ((c & 0xE0) == 0xC0 && i < value.size()) {
            cp = ((c & 0x1F) << 6) | (static_cast<unsigned char>(value[i++]) & 0x3F);
        } else if ((c & 0xF0) == 0xE0 && i + 1 < value.size()) {
            const uint32_t b1 = static_cast<unsigned char>(value[i++]) & 0x3F;
            const uint32_t b2 = static_cast<unsigned char>(value[i++]) & 0x3F;
            cp = ((c & 0x0F) << 12) | (b1 << 6) | b2;
        } else if ((c & 0xF8) == 0xF0 && i + 2 < value.size()) {
            const uint32_t b1 = static_cast<unsigned char>(value[i++]) & 0x3F;
            const uint32_t b2 = static_cast<unsigned char>(value[i++]) & 0x3F;
            const uint32_t b3 = static_cast<unsigned char>(value[i++]) & 0x3F;
            cp = ((c & 0x07) << 18) | (b1 << 12) | (b2 << 6) | b3;
        }
        if (cp <= 0xFFFF) out.push_back(static_cast<jchar>(cp));
        else {
            cp -= 0x10000;
            out.push_back(static_cast<jchar>(0xD800 + (cp >> 10)));
            out.push_back(static_cast<jchar>(0xDC00 + (cp & 0x3FF)));
        }
    }
    return env->NewString(out.data(), static_cast<jsize>(out.size()));
}

static size_t complete_utf8_prefix(const std::string &s) {
    if (s.empty()) return 0;
    size_t i = s.size();
    size_t start = i - 1;
    while (start > 0 && (static_cast<unsigned char>(s[start]) & 0xC0) == 0x80) --start;
    const unsigned char lead = static_cast<unsigned char>(s[start]);
    size_t expected = lead < 0x80 ? 1 : (lead & 0xE0) == 0xC0 ? 2 : (lead & 0xF0) == 0xE0 ? 3 : (lead & 0xF8) == 0xF0 ? 4 : 1;
    return (i - start) >= expected ? i : start;
}

extern "C" JNIEXPORT jboolean JNICALL
Java_ai_nova_privateassistant_NovaLlama_nativeLoad(JNIEnv *env, jobject, jstring path) {
    std::lock_guard<std::mutex> lock(g_mutex);
    if (g_sampler) { llama_sampler_free(g_sampler); g_sampler = nullptr; }
    if (g_ctx) { llama_free(g_ctx); g_ctx = nullptr; }
    if (g_model) { llama_model_free(g_model); g_model = nullptr; }

    std::call_once(g_backend_once, [] {
        void * opencl = dlopen("libOpenCL.so", RTLD_NOW | RTLD_LOCAL);
        if (opencl) {
            NOVA_LOGI("OpenCL loader: libOpenCL.so accessible in app linker namespace");
            dlclose(opencl);
        } else {
            const char * error = dlerror();
            NOVA_LOGE("OpenCL loader unavailable in app namespace: %s", error ? error : "unknown");
        }
        llama_backend_init();
        const size_t count = ggml_backend_dev_count();
        NOVA_LOGI("backend init complete; device_count=%zu", count);
        for (size_t i = 0; i < count; ++i) {
            ggml_backend_dev_t dev = ggml_backend_dev_get(i);
            const char * name = ggml_backend_dev_name(dev);
            NOVA_LOGI("backend device[%zu]: name=%s description=%s type=%d",
                i, name, ggml_backend_dev_description(dev),
                (int) ggml_backend_dev_type(dev));
        }
        // Match the upstream Snapdragon runner's explicit GPUOpenCL device selection.
        // Do not let llama.cpp choose among all registered devices (including HTP/NPU).
        g_opencl_devices[0] = ggml_backend_dev_by_name("GPUOpenCL");
        if (g_opencl_devices[0]) {
            NOVA_LOGI("selected inference backend: %s", ggml_backend_dev_name(g_opencl_devices[0]));
        } else {
            NOVA_LOGE("required backend GPUOpenCL was not registered; refusing implicit device fallback");
        }
    });
    if (!g_opencl_devices[0]) return JNI_FALSE;
    const std::string modelPath = jstring_to_utf8(env, path);
    if (modelPath.empty()) return JNI_FALSE;
    llama_model_params mp = llama_model_default_params();
    mp.devices = g_opencl_devices;
    mp.n_gpu_layers = -1; // b13815: negative means offload all eligible layers
    NOVA_LOGI("nativeLoad: begin model load");
    g_model = llama_model_load_from_file(modelPath.c_str(), mp);
    if (!g_model) { NOVA_LOGE("nativeLoad: model load failed"); return JNI_FALSE; }
    NOVA_LOGI("nativeLoad: model loaded with requested GPU layer offload");

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 2048;
    cp.n_batch = 256;
    const unsigned int detectedThreads = std::thread::hardware_concurrency();
    const int inferenceThreads = std::max(2, std::min(6, static_cast<int>(detectedThreads == 0 ? 4 : detectedThreads)));
    cp.n_threads = inferenceThreads;
    cp.n_threads_batch = inferenceThreads;
    cp.abort_callback = nova_abort_callback;
    NOVA_LOGI("nativeLoad: model params=%llu size_mb=%llu cpu_threads=%d",
        (unsigned long long) llama_model_n_params(g_model),
        (unsigned long long) (llama_model_size(g_model) / (1024 * 1024)),
        inferenceThreads);
    g_ctx = llama_init_from_model(g_model, cp);
    if (!g_ctx) { NOVA_LOGE("nativeLoad: context creation failed"); llama_model_free(g_model); g_model = nullptr; return JNI_FALSE; }
    NOVA_LOGI("nativeLoad: context ready n_ctx=%u n_batch=%u", llama_n_ctx(g_ctx), llama_n_batch(g_ctx));

    auto *chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
    if (!chain) {
        llama_free(g_ctx); g_ctx = nullptr;
        llama_model_free(g_model); g_model = nullptr;
        return JNI_FALSE;
    }
    // Qwen3 non-thinking defaults: top-k 20, top-p 0.8, temperature 0.7.
    llama_sampler_chain_add(chain, llama_sampler_init_top_k(20));
    llama_sampler_chain_add(chain, llama_sampler_init_top_p(0.8f, 1));
    llama_sampler_chain_add(chain, llama_sampler_init_temp(0.7f));
    llama_sampler_chain_add(chain, llama_sampler_init_dist(LLAMA_DEFAULT_SEED));
    g_sampler = chain;
    return JNI_TRUE;
}

extern "C" JNIEXPORT jstring JNICALL
Java_ai_nova_privateassistant_NovaLlama_nativeGenerate(JNIEnv *env, jobject, jstring prompt, jint maxTokens, jobject callback) {
    {
        std::lock_guard<std::mutex> diagLock(g_diag_mutex);
        g_diag_log.clear();
        g_diag_log.append("NOVA native inference diagnostics\\n");
    }
    g_cancel_requested.store(false, std::memory_order_relaxed);
    NOVA_LOGI("nativeGenerate: JNI entry; waiting for g_mutex");
    std::lock_guard<std::mutex> lock(g_mutex);
    NOVA_LOGI("nativeGenerate: acquired g_mutex");
    NOVA_LOGI("nativeGenerate: checking loaded model state");
    if (!g_model || !g_ctx || !g_sampler) return env->NewStringUTF("!NOVA_ERROR!模型尚未加载，请重新加载模型");
    NOVA_LOGI("nativeGenerate: reading prompt string");
    const std::string promptUtf8 = jstring_to_utf8(env, prompt);
    NOVA_LOGI("nativeGenerate: prompt string ready bytes=%zu", promptUtf8.size());
    if (promptUtf8.empty()) return env->NewStringUTF("!NOVA_ERROR!无法读取输入文本");

    const llama_vocab *vocab = llama_model_get_vocab(g_model);
    const int promptLength = static_cast<int>(promptUtf8.size());
    const char *p = promptUtf8.c_str();
    NOVA_LOGI("nativeGenerate: tokenizer sizing begin bytes=%d", promptLength);
    const int needed = -llama_tokenize(vocab, p, promptLength, nullptr, 0, true, true);
    NOVA_LOGI("nativeGenerate: tokenizer sizing complete needed=%d", needed);
    if (needed <= 0) {
        return env->NewStringUTF("!NOVA_ERROR!输入编码失败");
    }
    std::vector<llama_token> tokens(needed);
    NOVA_LOGI("nativeGenerate: tokenizer fill begin capacity=%d", needed);
    const int tokenized = llama_tokenize(vocab, p, promptLength, tokens.data(), (int)tokens.size(), true, true);
    NOVA_LOGI("nativeGenerate: tokenizer fill complete result=%d", tokenized);
    if (tokenized < 0) return env->NewStringUTF("!NOVA_ERROR!输入编码失败");
    tokens.resize(tokenized);
    NOVA_LOGI("nativeGenerate: prompt tokenized, tokens=%d", tokenized);

    if ((int)tokens.size() > MAX_PROMPT_TOKENS) return env->NewStringUTF("!NOVA_ERROR!对话过长，请减少历史消息后重试");
    if (tokens.empty() || tokens.size() >= 2048) return env->NewStringUTF("!NOVA_ERROR!对话过长，请缩短后重试");

    jclass callbackClass = callback ? env->GetObjectClass(callback) : nullptr;
    jmethodID onToken = callbackClass ? env->GetMethodID(callbackClass, "onToken", "(Ljava/lang/String;)V") : nullptr;
    if (env->ExceptionCheck()) { env->ExceptionClear(); onToken = nullptr; }

    llama_sampler_reset(g_sampler);
    llama_memory_clear(llama_get_memory(g_ctx), true);
    constexpr int PROMPT_CHUNK_TOKENS = 128;
    NOVA_LOGI("nativeGenerate: prompt decode begin chunks=%d chunk_size=%d", (tokenized + PROMPT_CHUNK_TOKENS - 1) / PROMPT_CHUNK_TOKENS, PROMPT_CHUNK_TOKENS);
    const auto promptStart = std::chrono::steady_clock::now();
    for (int offset = 0; offset < tokenized; offset += PROMPT_CHUNK_TOKENS) {
        if (g_cancel_requested.load(std::memory_order_relaxed)) {
            NOVA_LOGI("nativeGenerate: cancelled during prompt decode");
            if (callbackClass) env->DeleteLocalRef(callbackClass);
            return env->NewStringUTF("!NOVA_CANCELLED!");
        }
        const int count = std::min(PROMPT_CHUNK_TOKENS, tokenized - offset);
        llama_batch promptBatch = llama_batch_get_one(tokens.data() + offset, count);
        const auto chunkStart = std::chrono::steady_clock::now();
        const int decodeStatus = llama_decode(g_ctx, promptBatch);
        const auto chunkMs = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - chunkStart).count();
        NOVA_LOGI("nativeGenerate: prompt chunk offset=%d count=%d status=%d elapsed_ms=%lld", offset, count, decodeStatus, (long long) chunkMs);
        if (decodeStatus != 0) {
            if (g_cancel_requested.load(std::memory_order_relaxed)) {
                NOVA_LOGI("nativeGenerate: cancelled by abort callback during prompt decode");
                if (callbackClass) env->DeleteLocalRef(callbackClass);
                return env->NewStringUTF("!NOVA_CANCELLED!");
            }
            NOVA_LOGE("nativeGenerate: prompt decode failed at offset=%d count=%d status=%d", offset, count, decodeStatus);
            if (callbackClass) env->DeleteLocalRef(callbackClass);
            return env->NewStringUTF("!NOVA_ERROR!输入解码失败，请缩短对话后重试");
        }
    }
    const auto promptMs = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - promptStart).count();
    NOVA_LOGI("nativeGenerate: prompt decode complete total_ms=%lld, starting token generation", (long long) promptMs);

    std::string output;
    std::string pending;
    const int limit = std::max(1, std::min((int)maxTokens, 256));
    for (int i = 0; i < limit && !g_cancel_requested.load(std::memory_order_relaxed); ++i) {
        const auto sampleStart = std::chrono::steady_clock::now();
        llama_token id = llama_sampler_sample(g_sampler, g_ctx, -1);
        const auto sampleMs = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - sampleStart).count();
        if (i == 0) NOVA_LOGI("nativeGenerate: first token sampled id=%d elapsed_ms=%lld", (int) id, (long long) sampleMs);
        llama_sampler_accept(g_sampler, id);
        if (llama_vocab_is_eog(vocab, id)) break;
        char piece[512];
        int len = llama_token_to_piece(vocab, id, piece, sizeof(piece), 0, true);
        const bool isQwenThinkingMarker =
            (len == 7 && std::memcmp(piece, "<think>", 7) == 0) ||
            (len == 8 && std::memcmp(piece, "</think>", 8) == 0);
        if (len > 0 && !isQwenThinkingMarker) {
            output.append(piece, len);
            pending.append(piece, len);
            const size_t safe = complete_utf8_prefix(pending);
            if (safe > 0 && onToken) {
                jstring chunk = utf8_to_jstring(env, pending.substr(0, safe));
                if (chunk) {
                    env->CallVoidMethod(callback, onToken, chunk);
                    env->DeleteLocalRef(chunk);
                }
                pending.erase(0, safe);
                if (env->ExceptionCheck()) { env->ExceptionClear(); onToken = nullptr; }
            }
        }
        llama_token next = id;
        llama_batch batch = llama_batch_get_one(&next, 1);
        const auto tokenDecodeStart = std::chrono::steady_clock::now();
        const int tokenDecodeStatus = llama_decode(g_ctx, batch);
        const auto tokenDecodeMs = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - tokenDecodeStart).count();
        if (i < 3 || (i + 1) % 16 == 0) NOVA_LOGI("nativeGenerate: token decode index=%d status=%d elapsed_ms=%lld", i, tokenDecodeStatus, (long long) tokenDecodeMs);
        if (tokenDecodeStatus != 0) {
            if (g_cancel_requested.load(std::memory_order_relaxed)) {
                NOVA_LOGI("nativeGenerate: cancelled by abort callback during token decode index=%d", i);
                if (callbackClass) env->DeleteLocalRef(callbackClass);
                return env->NewStringUTF("!NOVA_CANCELLED!");
            }
            NOVA_LOGE("nativeGenerate: token decode failed index=%d status=%d", i, tokenDecodeStatus);
            if (callbackClass) env->DeleteLocalRef(callbackClass);
            return env->NewStringUTF("!NOVA_ERROR!生成阶段解码失败");
        }
    }
    if (g_cancel_requested.load(std::memory_order_relaxed)) {
        NOVA_LOGI("nativeGenerate: cancelled after output_chars=%zu", output.size());
        if (callbackClass) env->DeleteLocalRef(callbackClass);
        return env->NewStringUTF("!NOVA_CANCELLED!");
    }
    NOVA_LOGI("nativeGenerate: finished output_chars=%zu", output.size());
    if (!pending.empty() && onToken) {
        jstring chunk = utf8_to_jstring(env, pending);
        if (chunk) {
            env->CallVoidMethod(callback, onToken, chunk);
            env->DeleteLocalRef(chunk);
        }
        if (env->ExceptionCheck()) env->ExceptionClear();
    }
    if (callbackClass) env->DeleteLocalRef(callbackClass);
    return utf8_to_jstring(env, output);
}

extern "C" JNIEXPORT void JNICALL
Java_ai_nova_privateassistant_NovaLlama_nativeCancel(JNIEnv *, jobject) {
    g_cancel_requested.store(true, std::memory_order_relaxed);
    NOVA_LOGI("nativeCancel: cancellation requested");
}

extern "C" JNIEXPORT void JNICALL
Java_ai_nova_privateassistant_NovaLlama_nativeUnload(JNIEnv *, jobject) {
    std::lock_guard<std::mutex> lock(g_mutex);
    if (g_sampler) { llama_sampler_free(g_sampler); g_sampler = nullptr; }
    if (g_ctx) { llama_free(g_ctx); g_ctx = nullptr; }
    if (g_model) { llama_model_free(g_model); g_model = nullptr; }
}

extern "C" JNIEXPORT jstring JNICALL
Java_ai_nova_privateassistant_NovaLlama_nativeGetDiagnostics(JNIEnv *env, jobject) {
    std::string snapshot;
    {
        std::lock_guard<std::mutex> lock(g_diag_mutex);
        snapshot = g_diag_log;
    }
    if (snapshot.empty()) snapshot = "尚无原生推理日志。请先尝试发送一条消息。\\n";
    return utf8_to_jstring(env, snapshot);
}


// Minimal in-process OpenCL probe. It deliberately does not initialize llama.cpp
// or load a model, so failures are isolated to Android linker/OpenCL setup.
#include <cstdint>
typedef int32_t nova_cl_int;
typedef uint32_t nova_cl_uint;
typedef uint64_t nova_cl_device_type;
typedef intptr_t nova_cl_context_properties;
typedef struct _cl_platform_id * nova_cl_platform_id;
typedef struct _cl_device_id * nova_cl_device_id;
typedef struct _cl_context * nova_cl_context;
typedef struct _cl_command_queue * nova_cl_command_queue;
typedef void (*nova_cl_context_notify)(const char *, const void *, size_t, void *);
static constexpr nova_cl_device_type NOVA_CL_DEVICE_TYPE_GPU = (1ULL << 2);
static constexpr nova_cl_uint NOVA_CL_DEVICE_NAME = 0x102B;
static constexpr nova_cl_uint NOVA_CL_DEVICE_VENDOR = 0x102C;
static constexpr nova_cl_uint NOVA_CL_DEVICE_VERSION = 0x102F;

extern "C" JNIEXPORT jstring JNICALL
Java_ai_nova_privateassistant_NovaLlama_nativeProbeOpenCL(JNIEnv *env, jobject) {
    {
        std::lock_guard<std::mutex> lock(g_diag_mutex);
        g_diag_log.clear();
    }
    NOVA_LOGI("OPENCL_PROBE: begin; llama/model initialization is not called");
    dlerror();
    void *lib = dlopen("libOpenCL.so", RTLD_NOW | RTLD_LOCAL);
    if (!lib) {
        const char *e = dlerror();
        NOVA_LOGE("OPENCL_PROBE: dlopen failed: %s", e ? e : "unknown");
        return utf8_to_jstring(env, "OPENCL_PROBE FAILED: dlopen libOpenCL.so");
    }
    NOVA_LOGI("OPENCL_PROBE: dlopen succeeded");
    auto getPlatforms = reinterpret_cast<nova_cl_int (*)(nova_cl_uint, nova_cl_platform_id *, nova_cl_uint *)>(dlsym(lib, "clGetPlatformIDs"));
    auto getDevices = reinterpret_cast<nova_cl_int (*)(nova_cl_platform_id, nova_cl_device_type, nova_cl_uint, nova_cl_device_id *, nova_cl_uint *)>(dlsym(lib, "clGetDeviceIDs"));
    auto getDeviceInfo = reinterpret_cast<nova_cl_int (*)(nova_cl_device_id, nova_cl_uint, size_t, void *, size_t *)>(dlsym(lib, "clGetDeviceInfo"));
    auto createContext = reinterpret_cast<nova_cl_context (*)(const nova_cl_context_properties *, nova_cl_uint, const nova_cl_device_id *, nova_cl_context_notify, void *, nova_cl_int *)>(dlsym(lib, "clCreateContext"));
    auto createQueue = reinterpret_cast<nova_cl_command_queue (*)(nova_cl_context, nova_cl_device_id, uint64_t, nova_cl_int *)>(dlsym(lib, "clCreateCommandQueue"));
    auto releaseQueue = reinterpret_cast<nova_cl_int (*)(nova_cl_command_queue)>(dlsym(lib, "clReleaseCommandQueue"));
    auto releaseContext = reinterpret_cast<nova_cl_int (*)(nova_cl_context)>(dlsym(lib, "clReleaseContext"));
    if (!getPlatforms || !getDevices || !getDeviceInfo || !createContext || !createQueue || !releaseQueue || !releaseContext) {
        NOVA_LOGE("OPENCL_PROBE: required OpenCL symbol missing");
        dlclose(lib);
        return utf8_to_jstring(env, "OPENCL_PROBE FAILED: required OpenCL symbol missing");
    }
    nova_cl_uint platformCount = 0;
    nova_cl_int err = getPlatforms(0, nullptr, &platformCount);
    NOVA_LOGI("OPENCL_PROBE: clGetPlatformIDs status=%d count=%u", err, platformCount);
    if (err != 0 || platformCount == 0) { dlclose(lib); return utf8_to_jstring(env, "OPENCL_PROBE FAILED: no OpenCL platform"); }
    std::vector<nova_cl_platform_id> platforms(platformCount);
    err = getPlatforms(platformCount, platforms.data(), nullptr);
    if (err != 0) { dlclose(lib); return utf8_to_jstring(env, "OPENCL_PROBE FAILED: platform enumeration"); }
    nova_cl_device_id chosen = nullptr;
    for (nova_cl_uint p = 0; p < platformCount && !chosen; ++p) {
        nova_cl_uint count = 0;
        err = getDevices(platforms[p], NOVA_CL_DEVICE_TYPE_GPU, 0, nullptr, &count);
        NOVA_LOGI("OPENCL_PROBE: platform[%u] GPU enumeration status=%d count=%u", p, err, count);
        if (err != 0 || count == 0) continue;
        std::vector<nova_cl_device_id> devices(count);
        err = getDevices(platforms[p], NOVA_CL_DEVICE_TYPE_GPU, count, devices.data(), nullptr);
        if (err == 0) chosen = devices[0];
    }
    if (!chosen) { dlclose(lib); return utf8_to_jstring(env, "OPENCL_PROBE FAILED: no GPU device"); }
    char name[256] = {}, vendor[256] = {}, version[256] = {};
    getDeviceInfo(chosen, NOVA_CL_DEVICE_NAME, sizeof(name), name, nullptr);
    getDeviceInfo(chosen, NOVA_CL_DEVICE_VENDOR, sizeof(vendor), vendor, nullptr);
    getDeviceInfo(chosen, NOVA_CL_DEVICE_VERSION, sizeof(version), version, nullptr);
    NOVA_LOGI("OPENCL_PROBE: GPU name=%s vendor=%s version=%s", name, vendor, version);
    nova_cl_int createStatus = -999;
    nova_cl_context context = createContext(nullptr, 1, &chosen, nullptr, nullptr, &createStatus);
    NOVA_LOGI("OPENCL_PROBE: clCreateContext status=%d context=%p", createStatus, context);
    if (!context || createStatus != 0) { dlclose(lib); return utf8_to_jstring(env, "OPENCL_PROBE FAILED: clCreateContext"); }
    nova_cl_int queueStatus = -999;
    nova_cl_command_queue queue = createQueue(context, chosen, 0, &queueStatus);
    NOVA_LOGI("OPENCL_PROBE: clCreateCommandQueue status=%d queue=%p", queueStatus, queue);
    if (!queue || queueStatus != 0) {
        releaseContext(context);
        dlclose(lib);
        return utf8_to_jstring(env, "OPENCL_PROBE FAILED: command queue creation");
    }

    // Go beyond platform enumeration: compile and execute one tiny kernel.
    // This isolates the Adreno OpenCL compiler/queue path before llama.cpp loads a model.
    using nova_cl_program = struct _cl_program *;
    using nova_cl_kernel = struct _cl_kernel *;
    using nova_cl_mem = struct _cl_mem *;
    using nova_cl_mem_flags = uint64_t;
    auto createProgram = reinterpret_cast<nova_cl_program (*)(nova_cl_context, nova_cl_uint, const char **, const size_t *, nova_cl_int *)>(dlsym(lib, "clCreateProgramWithSource"));
    auto buildProgram = reinterpret_cast<nova_cl_int (*)(nova_cl_program, nova_cl_uint, const nova_cl_device_id *, const char *, void (*)(nova_cl_program, void *), void *)>(dlsym(lib, "clBuildProgram"));
    auto getBuildInfo = reinterpret_cast<nova_cl_int (*)(nova_cl_program, nova_cl_device_id, nova_cl_uint, size_t, void *, size_t *)>(dlsym(lib, "clGetProgramBuildInfo"));
    auto createKernel = reinterpret_cast<nova_cl_kernel (*)(nova_cl_program, const char *, nova_cl_int *)>(dlsym(lib, "clCreateKernel"));
    auto createBuffer = reinterpret_cast<nova_cl_mem (*)(nova_cl_context, nova_cl_mem_flags, size_t, void *, nova_cl_int *)>(dlsym(lib, "clCreateBuffer"));
    auto setKernelArg = reinterpret_cast<nova_cl_int (*)(nova_cl_kernel, nova_cl_uint, size_t, const void *)>(dlsym(lib, "clSetKernelArg"));
    auto enqueueKernel = reinterpret_cast<nova_cl_int (*)(nova_cl_command_queue, nova_cl_kernel, nova_cl_uint, const size_t *, const size_t *, const size_t *, nova_cl_uint, const void *, void *)>(dlsym(lib, "clEnqueueNDRangeKernel"));
    auto enqueueRead = reinterpret_cast<nova_cl_int (*)(nova_cl_command_queue, nova_cl_mem, nova_cl_uint, size_t, size_t, void *, nova_cl_uint, const void *, void *)>(dlsym(lib, "clEnqueueReadBuffer"));
    auto finishQueue = reinterpret_cast<nova_cl_int (*)(nova_cl_command_queue)>(dlsym(lib, "clFinish"));
    auto releaseMem = reinterpret_cast<nova_cl_int (*)(nova_cl_mem)>(dlsym(lib, "clReleaseMemObject"));
    auto releaseKernel = reinterpret_cast<nova_cl_int (*)(nova_cl_kernel)>(dlsym(lib, "clReleaseKernel"));
    auto releaseProgram = reinterpret_cast<nova_cl_int (*)(nova_cl_program)>(dlsym(lib, "clReleaseProgram"));
    if (!createProgram || !buildProgram || !getBuildInfo || !createKernel || !createBuffer ||
        !setKernelArg || !enqueueKernel || !enqueueRead || !finishQueue ||
        !releaseMem || !releaseKernel || !releaseProgram) {
        releaseQueue(queue);
        releaseContext(context);
        dlclose(lib);
        return utf8_to_jstring(env, "OPENCL_PROBE FAILED: compiler/execution API symbol missing");
    }

    const char *kernelSource = "__kernel void nova_probe(__global uint *out) { out[0] = 0x4e4f5641u; }";
    nova_cl_int programStatus = -999;
    nova_cl_program program = createProgram(context, 1, &kernelSource, nullptr, &programStatus);
    NOVA_LOGI("OPENCL_PROBE: clCreateProgramWithSource status=%d program=%p", programStatus, program);
    if (!program || programStatus != 0) {
        releaseQueue(queue); releaseContext(context); dlclose(lib);
        return utf8_to_jstring(env, "OPENCL_PROBE FAILED: program creation");
    }
    const nova_cl_int buildStatus = buildProgram(program, 1, &chosen, nullptr, nullptr, nullptr);
    NOVA_LOGI("OPENCL_PROBE: clBuildProgram status=%d", buildStatus);
    if (buildStatus != 0) {
        size_t logSize = 0;
        getBuildInfo(program, chosen, 0x1183 /* CL_PROGRAM_BUILD_LOG */, 0, nullptr, &logSize);
        std::vector<char> buildLog(logSize + 1, 0);
        if (logSize) getBuildInfo(program, chosen, 0x1183, logSize, buildLog.data(), nullptr);
        NOVA_LOGE("OPENCL_PROBE: compiler build log: %s", buildLog.data());
        releaseProgram(program); releaseQueue(queue); releaseContext(context); dlclose(lib);
        return utf8_to_jstring(env, "OPENCL_PROBE FAILED: kernel compilation");
    }

    nova_cl_int kernelStatus = -999;
    nova_cl_kernel kernel = createKernel(program, "nova_probe", &kernelStatus);
    nova_cl_int bufferStatus = -999;
    nova_cl_mem outputBuffer = createBuffer(context, 2 /* CL_MEM_WRITE_ONLY */, sizeof(uint32_t), nullptr, &bufferStatus);
    NOVA_LOGI("OPENCL_PROBE: create kernel status=%d buffer status=%d", kernelStatus, bufferStatus);
    if (!kernel || kernelStatus != 0 || !outputBuffer || bufferStatus != 0) {
        if (outputBuffer) releaseMem(outputBuffer);
        if (kernel) releaseKernel(kernel);
        releaseProgram(program); releaseQueue(queue); releaseContext(context); dlclose(lib);
        return utf8_to_jstring(env, "OPENCL_PROBE FAILED: kernel/buffer creation");
    }

    nova_cl_int argStatus = setKernelArg(kernel, 0, sizeof(outputBuffer), &outputBuffer);
    const size_t globalSize = 1;
    nova_cl_int enqueueStatus = argStatus == 0
        ? enqueueKernel(queue, kernel, 1, nullptr, &globalSize, nullptr, 0, nullptr, nullptr)
        : argStatus;
    nova_cl_int finishStatus = enqueueStatus == 0 ? finishQueue(queue) : enqueueStatus;
    uint32_t probeValue = 0;
    nova_cl_int readStatus = finishStatus == 0
        ? enqueueRead(queue, outputBuffer, 1, 0, sizeof(probeValue), &probeValue, 0, nullptr, nullptr)
        : finishStatus;
    NOVA_LOGI("OPENCL_PROBE: kernel arg=%d enqueue=%d finish=%d read=%d value=0x%08x",
        argStatus, enqueueStatus, finishStatus, readStatus, probeValue);

    releaseMem(outputBuffer);
    releaseKernel(kernel);
    releaseProgram(program);
    releaseQueue(queue);
    releaseContext(context);
    dlclose(lib);
    if (argStatus != 0 || enqueueStatus != 0 || finishStatus != 0 || readStatus != 0 || probeValue != 0x4e4f5641u) {
        return utf8_to_jstring(env, "OPENCL_PROBE FAILED: kernel execution or readback");
    }
    NOVA_LOGI("OPENCL_PROBE: PASS; platform/device/context/queue/compiler/kernel execution all succeeded");
    return utf8_to_jstring(env, std::string("OPENCL_PROBE PASS\\nGPU: ") + name + "\\nVendor: " + vendor + "\\nVersion: " + version + "\\nKernel compile/execute/readback: PASS");
}
