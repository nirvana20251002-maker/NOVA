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
#include <fstream>
#include <thread>
#include "llama.h"
#include "ggml-backend.h"
#include <dlfcn.h>

static std::mutex g_diag_mutex;
static std::string g_diag_log;
static std::mutex g_diag_path_mutex;
static std::string g_diag_path;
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
    std::string path;
    { std::lock_guard<std::mutex> pathLock(g_diag_path_mutex); path = g_diag_path; }
    if (!path.empty()) {
        std::ofstream file(path, std::ios::out | std::ios::app);
        if (file.is_open()) { file << line << "\\n"; file.flush(); }
    }
}
#define NOVA_LOGI(...) nova_log(ANDROID_LOG_INFO, __VA_ARGS__)
#define NOVA_LOGE(...) nova_log(ANDROID_LOG_ERROR, __VA_ARGS__)

// Capture llama.cpp / GGML backend diagnostics, including the detailed reason
// behind GGML_STATUS_FAILED returned by llama_decode().
static void nova_ggml_log(enum ggml_log_level level, const char * text, void *) {
    if (!text || !*text) return;
    const int priority = level >= GGML_LOG_LEVEL_ERROR ? ANDROID_LOG_ERROR :
        level == GGML_LOG_LEVEL_WARN ? ANDROID_LOG_WARN :
        level == GGML_LOG_LEVEL_DEBUG ? ANDROID_LOG_DEBUG : ANDROID_LOG_INFO;
    nova_log(priority, "GGML: %s", text);
}

static llama_model * g_model = nullptr;
static llama_context * g_ctx = nullptr;
static llama_sampler * g_sampler = nullptr;
static std::mutex g_mutex;
static std::once_flag g_backend_once;
static bool g_backend_ready = false;
static std::atomic<bool> g_cancel_requested{false};
static constexpr int MAX_PROMPT_TOKENS = 768; // 1024-token context minus 256-token generation budget

static bool nova_abort_callback(void *) {
    return g_cancel_requested.load(std::memory_order_relaxed);
}

// NOVA-side loader glue: discover the untouched official backend plugins beside
// the loaded libllama.so. JNI method names and signatures remain unchanged.
static bool nova_load_official_backends() {
    Dl_info info{};
    if (dladdr(reinterpret_cast<void *>(llama_backend_init), &info) == 0 || !info.dli_fname) {
        NOVA_LOGE("nativeLoad: dladdr could not locate official libllama.so");
        return false;
    }

    std::string runtimeLibDir(info.dli_fname);
    const size_t slash = runtimeLibDir.find_last_of('/');
    if (slash == std::string::npos) {
        NOVA_LOGE("nativeLoad: invalid libllama.so path: %s", runtimeLibDir.c_str());
        return false;
    }
    runtimeLibDir.resize(slash);

    NOVA_LOGI("nativeLoad: loading official GGML backend plugins from %s", runtimeLibDir.c_str());
    ggml_backend_load_all_from_path(runtimeLibDir.c_str());

    bool openclAvailable = false;
    for (size_t i = 0; i < ggml_backend_reg_count(); ++i) {
        ggml_backend_reg_t reg = ggml_backend_reg_get(i);
        const char *name = ggml_backend_reg_name(reg);
        NOVA_LOGI("nativeLoad: registered backend=%s", name ? name : "(unknown)");
        if (name && std::strcmp(name, "OpenCL") == 0) {
            const size_t deviceCount = ggml_backend_reg_dev_count(reg);
            NOVA_LOGI("nativeLoad: OpenCL device_count=%zu", deviceCount);
            for (size_t deviceIndex = 0; deviceIndex < deviceCount; ++deviceIndex) {
                ggml_backend_dev_t device = ggml_backend_reg_dev_get(reg, deviceIndex);
                NOVA_LOGI("nativeLoad: OpenCL device[%zu]=%s", deviceIndex, ggml_backend_dev_name(device));
            }
            openclAvailable = deviceCount > 0;
        }
    }
    if (!openclAvailable) {
        NOVA_LOGE("nativeLoad: official OpenCL backend did not register; refusing silent CPU-only fallback");
        return false;
    }
    return true;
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

extern "C" JNIEXPORT void JNICALL
Java_ai_nova_privateassistant_NovaLlama_nativeSetDiagnosticsPath(JNIEnv *env, jobject, jstring path) {
    const std::string value = jstring_to_utf8(env, path);
    std::lock_guard<std::mutex> lock(g_diag_path_mutex);
    g_diag_path = value;
    if (!g_diag_path.empty()) {
        std::ofstream file(g_diag_path, std::ios::out | std::ios::trunc);
        if (file.is_open()) file << "NOVA native diagnostics started\\n";
    }
}

extern "C" JNIEXPORT jboolean JNICALL
Java_ai_nova_privateassistant_NovaLlama_nativeLoad(JNIEnv *env, jobject, jstring path) {
    std::lock_guard<std::mutex> lock(g_mutex);
    if (g_sampler) { llama_sampler_free(g_sampler); g_sampler = nullptr; }
    if (g_ctx) { llama_free(g_ctx); g_ctx = nullptr; }
    if (g_model) { llama_model_free(g_model); g_model = nullptr; }

    std::call_once(g_backend_once, [] {
        // Install logging before loading the official dynamic backend plugins.
        llama_log_set(nova_ggml_log, nullptr);
        g_backend_ready = nova_load_official_backends();
        if (!g_backend_ready) return;
        llama_backend_init();
        NOVA_LOGI("nativeLoad: official llama.cpp/GGML backends initialized");
    });
    if (!g_backend_ready) return JNI_FALSE;
    const std::string modelPath = jstring_to_utf8(env, path);
    if (modelPath.empty()) return JNI_FALSE;
    llama_model_params mp = llama_model_default_params();
    // Request Adreno OpenCL offload while limiting the initial request to eight
    // layers. Official backend logs remain the authority for actual offload.
    constexpr int requestedGpuLayers = 8;
    mp.n_gpu_layers = requestedGpuLayers;
    NOVA_LOGI("nativeLoad: begin model load requested_gpu_layers=%d backend=OPENCL", requestedGpuLayers);
    g_model = llama_model_load_from_file(modelPath.c_str(), mp);
    if (!g_model) { NOVA_LOGE("nativeLoad: model load failed"); return JNI_FALSE; }
    NOVA_LOGI("nativeLoad: model loaded; requested_gpu_layers=%d", requestedGpuLayers);

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 1024;
    cp.n_batch = 256;
    // Avoid oversubscribing the Snapdragon 8 Gen 3 heterogeneous CPU.
    // Keep the prompt micro-batch explicit instead of inheriting llama.cpp defaults.
    constexpr int inferenceThreads = 4;
    cp.n_threads = inferenceThreads;
    cp.n_threads_batch = inferenceThreads;
    cp.n_batch = 64;
    cp.n_ubatch = 16;
    NOVA_LOGI("nativeLoad: llama.cpp system_info=%s", llama_print_system_info());
    cp.abort_callback = nova_abort_callback;
    NOVA_LOGI("nativeLoad: model params=%llu size_mb=%llu cpu_threads=%d",
        (unsigned long long) llama_model_n_params(g_model),
        (unsigned long long) (llama_model_size(g_model) / (1024 * 1024)),
        inferenceThreads);
    g_ctx = llama_init_from_model(g_model, cp);
    if (!g_ctx) { NOVA_LOGE("nativeLoad: context creation failed"); llama_model_free(g_model); g_model = nullptr; return JNI_FALSE; }
    NOVA_LOGI("nativeLoad: context ready n_ctx=%u n_batch=%u threads=%d micro_batch=%u",
        llama_n_ctx(g_ctx), llama_n_batch(g_ctx), inferenceThreads, cp.n_ubatch);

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
    { std::string path; { std::lock_guard<std::mutex> pathLock(g_diag_path_mutex); path = g_diag_path; } if (!path.empty()) { std::ofstream file(path, std::ios::out | std::ios::trunc); if (file.is_open()) file << "NOVA native inference diagnostics\\n"; } }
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

    const int contextTokens = static_cast<int>(llama_n_ctx(g_ctx));
    const int generationBudget = std::max(1, std::min((int) maxTokens, 256));
    const int promptLimit = std::min(MAX_PROMPT_TOKENS, contextTokens - generationBudget);
    NOVA_LOGI("nativeGenerate: context guard prompt_tokens=%d prompt_limit=%d context=%d generation_budget=%d",
        tokenized, promptLimit, contextTokens, generationBudget);
    if (tokens.empty()) return env->NewStringUTF("!NOVA_ERROR!输入内容为空");
    if (promptLimit <= 0 || tokenized > promptLimit)
        return env->NewStringUTF("!NOVA_ERROR!对话过长，当前上下文最多容纳约 768 个输入 token，请减少历史消息后重试");

    jclass callbackClass = callback ? env->GetObjectClass(callback) : nullptr;
    jmethodID onToken = callbackClass ? env->GetMethodID(callbackClass, "onToken", "(Ljava/lang/String;)V") : nullptr;
    if (env->ExceptionCheck()) { env->ExceptionClear(); onToken = nullptr; }

    NOVA_LOGI("nativeGenerate: sampler reset begin");
    llama_sampler_reset(g_sampler);
    NOVA_LOGI("nativeGenerate: sampler reset complete; KV clear begin");
    llama_memory_clear(llama_get_memory(g_ctx), false);
    NOVA_LOGI("nativeGenerate: KV clear complete");
    constexpr int PROMPT_CHUNK_TOKENS = 64;
    NOVA_LOGI("nativeGenerate: prompt decode begin chunks=%d chunk_size=%d", (tokenized + PROMPT_CHUNK_TOKENS - 1) / PROMPT_CHUNK_TOKENS, PROMPT_CHUNK_TOKENS);
    const auto promptStart = std::chrono::steady_clock::now();
    for (int offset = 0; offset < tokenized; offset += PROMPT_CHUNK_TOKENS) {
        if (g_cancel_requested.load(std::memory_order_relaxed)) {
            NOVA_LOGI("nativeGenerate: cancelled during prompt decode");
            if (callbackClass) env->DeleteLocalRef(callbackClass);
            return env->NewStringUTF("!NOVA_CANCELLED!");
        }
        const int count = std::min(PROMPT_CHUNK_TOKENS, tokenized - offset);
        // llama_batch_get_one tracks sequence-0 positions automatically across
        // consecutive llama_decode calls; do not restart positions per chunk.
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
            NOVA_LOGE("nativeGenerate: prompt decode failed at offset=%d count=%d status=%d; GGML_STATUS_FAILED=-3, GGML_STATUS_ALLOC_FAILED=-2", offset, count, decodeStatus);
            NOVA_LOGE("nativeGenerate: inspect preceding GGML/OpenCL lines for the first backend error before this status");
            if (callbackClass) env->DeleteLocalRef(callbackClass);
            return env->NewStringUTF("!NOVA_ERROR!输入解码失败，请缩短对话后重试");
        }
    }
    const auto promptMs = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - promptStart).count();
    NOVA_LOGI("nativeGenerate: prompt decode complete total_ms=%lld, starting token generation", (long long) promptMs);

    std::string output;
    std::string pending;
    const int limit = generationBudget;
    NOVA_LOGI("nativeGenerate: token generation begin max_tokens=%d", limit);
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
