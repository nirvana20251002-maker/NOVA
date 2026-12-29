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
#include <exception>
#include "llama.h"
#include "ggml-backend.h"

static std::mutex g_diag_mutex;
static std::string g_diag_log;
static FILE * g_log_file = nullptr; // survives a native crash
static void nova_log(int priority, const char * format, ...) {
    char line[1200];
    va_list args;
    va_start(args, format);
    vsnprintf(line, sizeof(line), format, args);
    va_end(args);
    __android_log_write(priority, "NOVA-LLAMA", line);
    std::lock_guard<std::mutex> lock(g_diag_mutex);
    g_diag_log.append(line).append("\n");
    if (g_log_file) { fprintf(g_log_file, "%s\n", line); fflush(g_log_file); }
    if (g_diag_log.size() > 128 * 1024) g_diag_log.erase(0, g_diag_log.size() - 96 * 1024);
}
#define NOVA_LOGI(...) nova_log(ANDROID_LOG_INFO, __VA_ARGS__)
#define NOVA_LOGE(...) nova_log(ANDROID_LOG_ERROR, __VA_ARGS__)

static void nova_llama_log(ggml_log_level level, const char * text, void *) {
    if (level != GGML_LOG_LEVEL_DEBUG && level != GGML_LOG_LEVEL_CONT) nova_log(ANDROID_LOG_INFO, "%s", text);
}

static llama_model * g_model = nullptr;
static llama_context * g_ctx = nullptr;
static llama_sampler * g_sampler = nullptr;
static std::mutex g_mutex;
static std::once_flag g_backend_once;
static std::atomic<bool> g_cancel_requested{false};
static constexpr int MAX_PROMPT_TOKENS = 1536;

static bool nova_abort_callback(void *) {
    return g_cancel_requested.load(std::memory_order_relaxed);
}


static int nova_decode(llama_batch batch) {
    try { return llama_decode(g_ctx, batch); }
    catch (const std::exception & e) { NOVA_LOGE("decode exception: %s", e.what()); return -1; }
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

    std::call_once(g_backend_once, [] { llama_backend_init(); });
    const std::string modelPath = jstring_to_utf8(env, path);
    if (modelPath.empty()) return JNI_FALSE;
    {
        // <files>/models/x.gguf -> <files>/nova-opencl.log
        const std::string dir = modelPath.substr(0, modelPath.find_last_of('/'));
        const std::string logPath = dir + "/../nova-opencl.log";
        std::lock_guard<std::mutex> diagLock(g_diag_mutex);
        if (g_log_file) fclose(g_log_file);
        // Append, so a crash log survives the automatic reload on next start.
        g_log_file = fopen(logPath.c_str(), "a");
        if (g_log_file && fseek(g_log_file, 0, SEEK_END) == 0 && ftell(g_log_file) > 1024 * 1024) {
            g_log_file = freopen(logPath.c_str(), "w", g_log_file);
        }
        if (g_log_file) { fputs("\n===== new session =====\n", g_log_file); fflush(g_log_file); }
    }
    llama_log_set(nova_llama_log, nullptr);
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 18; // diagnostic: offload about half of the layers
    static int lastStep;
    lastStep = -1;
    mp.progress_callback = [](float p, void *) -> bool {
        const int step = static_cast<int>(p * 20);
        if (step != lastStep) { lastStep = step; NOVA_LOGI("load progress %d%%", step * 5); }
        return true;
    };
    NOVA_LOGI("gpu layers requested: %d", mp.n_gpu_layers);
    // Android killed the app for low memory: map CPU weights from the file
    // (reclaimable) and do not make a second, repacked copy of them in RAM.
    mp.load_mode = LLAMA_LOAD_MODE_MMAP;
    mp.use_extra_bufts = false;
    NOVA_LOGI("memory saving: mmap on, repack off");
    bool hasGpu = false;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        NOVA_LOGI("device %zu: %s (%s)", i, ggml_backend_dev_name(dev), ggml_backend_dev_description(dev));
        if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU) hasGpu = true;
    }
    if (!hasGpu) { NOVA_LOGE("nativeLoad: no OpenCL GPU found"); return JNI_FALSE; }
    NOVA_LOGI("nativeLoad: begin model load");
    try { g_model = llama_model_load_from_file(modelPath.c_str(), mp); }
    catch (const std::exception & e) { NOVA_LOGE("model load exception: %s", e.what()); }
    if (!g_model) { NOVA_LOGE("nativeLoad: model load failed"); return JNI_FALSE; }
    NOVA_LOGI("nativeLoad: model loaded");

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 2048;
    cp.n_batch = 256;
    // Avoid oversubscribing the Snapdragon 8 Gen 3 heterogeneous CPU.
    // Keep the prompt micro-batch explicit instead of inheriting llama.cpp defaults.
    constexpr int inferenceThreads = 4;
    cp.n_threads = inferenceThreads;
    cp.n_threads_batch = inferenceThreads;
    cp.n_batch = 128;
    cp.n_ubatch = 32;
    NOVA_LOGI("nativeLoad: llama.cpp system_info=%s", llama_print_system_info());
    cp.abort_callback = nova_abort_callback;
    // Test: the Adreno E031 compiler has known trouble with OpenCL flash attention.
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    NOVA_LOGI("flash attention: disabled");
    NOVA_LOGI("nativeLoad: model params=%llu size_mb=%llu cpu_threads=%d",
        (unsigned long long) llama_model_n_params(g_model),
        (unsigned long long) (llama_model_size(g_model) / (1024 * 1024)),
        inferenceThreads);
    NOVA_LOGI("model loaded, creating context");
    try { g_ctx = llama_init_from_model(g_model, cp); }
    catch (const std::exception & e) { NOVA_LOGE("context exception: %s", e.what()); }
    if (g_ctx) NOVA_LOGI("context ready");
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
        const int decodeStatus = nova_decode(promptBatch);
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
        if (i < 3) NOVA_LOGI("nativeGenerate: token decode begin index=%d", i);
        llama_batch batch = llama_batch_get_one(&next, 1);
        const auto tokenDecodeStart = std::chrono::steady_clock::now();
        const int tokenDecodeStatus = nova_decode(batch);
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
