#include <jni.h>
#include <string>
#include <cstring>
#include <vector>
#include <algorithm>
#include <mutex>
#include "llama.h"

static llama_model * g_model = nullptr;
static llama_context * g_ctx = nullptr;
static llama_sampler * g_sampler = nullptr;
static std::mutex g_mutex;
static constexpr int MAX_PROMPT_TOKENS = 1536;

extern "C" JNIEXPORT jboolean JNICALL
Java_ai_nova_privateassistant_NovaLlama_nativeLoad(JNIEnv *env, jobject, jstring path) {
    std::lock_guard<std::mutex> lock(g_mutex);
    if (g_sampler) { llama_sampler_free(g_sampler); g_sampler = nullptr; }
    if (g_ctx) { llama_free(g_ctx); g_ctx = nullptr; }
    if (g_model) { llama_model_free(g_model); g_model = nullptr; }

    const char *p = env->GetStringUTFChars(path, nullptr);
    if (!p) return JNI_FALSE;
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    g_model = llama_model_load_from_file(p, mp);
    env->ReleaseStringUTFChars(path, p);
    if (!g_model) return JNI_FALSE;

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 2048;
    cp.n_batch = 2048;
    cp.n_threads = 2;
    cp.n_threads_batch = 2;
    g_ctx = llama_init_from_model(g_model, cp);
    if (!g_ctx) { llama_model_free(g_model); g_model = nullptr; return JNI_FALSE; }

    auto *chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
    if (!chain) {
        llama_free(g_ctx); g_ctx = nullptr;
        llama_model_free(g_model); g_model = nullptr;
        return JNI_FALSE;
    }
    llama_sampler_chain_add(chain, llama_sampler_init_temp(0.7f));
    llama_sampler_chain_add(chain, llama_sampler_init_dist(LLAMA_DEFAULT_SEED));
    g_sampler = chain;
    return JNI_TRUE;
}

extern "C" JNIEXPORT jstring JNICALL
Java_ai_nova_privateassistant_NovaLlama_nativeGenerate(JNIEnv *env, jobject, jstring prompt, jint maxTokens) {
    std::lock_guard<std::mutex> lock(g_mutex);
    if (!g_model || !g_ctx || !g_sampler) return env->NewStringUTF("模型尚未加载");
    const char *p = env->GetStringUTFChars(prompt, nullptr);
    if (!p) return env->NewStringUTF("无法读取输入文本");

    const llama_vocab *vocab = llama_model_get_vocab(g_model);
    const int promptLength = (int)strlen(p);
    const int needed = -llama_tokenize(vocab, p, promptLength, nullptr, 0, true, true);
    if (needed <= 0) {
        env->ReleaseStringUTFChars(prompt, p);
        return env->NewStringUTF("输入编码失败");
    }
    std::vector<llama_token> tokens(needed);
    const int tokenized = llama_tokenize(vocab, p, promptLength, tokens.data(), (int)tokens.size(), true, true);
    env->ReleaseStringUTFChars(prompt, p);
    if (tokenized < 0) return env->NewStringUTF("输入编码失败");
    tokens.resize(tokenized);

    // Keep the newest part of the conversation so the active question is retained.
    if ((int)tokens.size() > MAX_PROMPT_TOKENS) {
        tokens.erase(tokens.begin(), tokens.end() - MAX_PROMPT_TOKENS);
    }
    if (tokens.empty() || tokens.size() >= 2048) return env->NewStringUTF("对话过长，请缩短后重试");

    llama_memory_clear(llama_get_memory(g_ctx), true);
    llama_batch batch = llama_batch_get_one(tokens.data(), (int)tokens.size());
    if (llama_decode(g_ctx, batch) != 0) return env->NewStringUTF("输入解码失败，请缩短对话后重试");

    std::string output;
    const int limit = std::max(1, std::min((int)maxTokens, 128));
    for (int i = 0; i < limit; ++i) {
        llama_token id = llama_sampler_sample(g_sampler, g_ctx, -1);
        if (llama_vocab_is_eog(vocab, id)) break;
        char piece[256];
        int len = llama_token_to_piece(vocab, id, piece, sizeof(piece), 0, true);
        if (len > 0) output.append(piece, len);
        llama_sampler_accept(g_sampler, id);
        llama_token next = id;
        batch = llama_batch_get_one(&next, 1);
        if (llama_decode(g_ctx, batch) != 0) break;
    }
    return env->NewStringUTF(output.c_str());
}

extern "C" JNIEXPORT void JNICALL
Java_ai_nova_privateassistant_NovaLlama_nativeUnload(JNIEnv *, jobject) {
    std::lock_guard<std::mutex> lock(g_mutex);
    if (g_sampler) { llama_sampler_free(g_sampler); g_sampler = nullptr; }
    if (g_ctx) { llama_free(g_ctx); g_ctx = nullptr; }
    if (g_model) { llama_model_free(g_model); g_model = nullptr; }
}
