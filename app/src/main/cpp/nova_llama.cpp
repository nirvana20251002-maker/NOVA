#include <jni.h>
#include <string>
#include <cstring>
#include <vector>
#include "llama.h"

static llama_model * g_model = nullptr;
static llama_context * g_ctx = nullptr;
static llama_sampler * g_sampler = nullptr;

extern "C" JNIEXPORT jboolean JNICALL
Java_ai_nova_privateassistant_NovaLlama_nativeLoad(JNIEnv *env, jobject, jstring path) {
    const char *p = env->GetStringUTFChars(path, nullptr);
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0; // First milestone is a portable CPU baseline.
    g_model = llama_model_load_from_file(p, mp);
    env->ReleaseStringUTFChars(path, p);
    if (!g_model) return JNI_FALSE;

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 2048;
    cp.n_batch = 512;
    cp.n_threads = 4;
    g_ctx = llama_init_from_model(g_model, cp);
    if (!g_ctx) { llama_model_free(g_model); g_model = nullptr; return JNI_FALSE; }

    auto *chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
    llama_sampler_chain_add(chain, llama_sampler_init_temp(0.7f));
    llama_sampler_chain_add(chain, llama_sampler_init_dist(LLAMA_DEFAULT_SEED));
    g_sampler = chain;
    return JNI_TRUE;
}

extern "C" JNIEXPORT jstring JNICALL
Java_ai_nova_privateassistant_NovaLlama_nativeGenerate(JNIEnv *env, jobject, jstring prompt, jint maxTokens) {
    if (!g_model || !g_ctx || !g_sampler) return env->NewStringUTF("模型尚未加载");
    const char *p = env->GetStringUTFChars(prompt, nullptr);
    const llama_vocab *vocab = llama_model_get_vocab(g_model);
    const int n = -llama_tokenize(vocab, p, (int)strlen(p), nullptr, 0, true, true);
    std::vector<llama_token> tokens(n);
    if (llama_tokenize(vocab, p, (int)strlen(p), tokens.data(), (int)tokens.size(), true, true) < 0) {
        env->ReleaseStringUTFChars(prompt, p); return env->NewStringUTF("输入编码失败");
    }
    env->ReleaseStringUTFChars(prompt, p);
    llama_memory_clear(llama_get_memory(g_ctx), true);
    llama_batch batch = llama_batch_get_one(tokens.data(), (int)tokens.size());
    if (llama_decode(g_ctx, batch) != 0) return env->NewStringUTF("模型解码失败");

    std::string output;
    for (int i = 0; i < maxTokens; ++i) {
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
    if (g_sampler) { llama_sampler_free(g_sampler); g_sampler = nullptr; }
    if (g_ctx) { llama_free(g_ctx); g_ctx = nullptr; }
    if (g_model) { llama_model_free(g_model); g_model = nullptr; }
}
