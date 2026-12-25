package ai.nova.privateassistant

import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.io.File

/**
 * CPU baseline adapter. GPU acceleration is intentionally not enabled in this milestone.
 */
class LlamaCppEngine : InferenceEngine {
    override val id: String = "llama.cpp-cpu"
    private var bridge: NovaLlama? = null
    private var loaded = false

    override suspend fun isAvailable(): Boolean = withContext(Dispatchers.IO) {
        runCatching { System.loadLibrary("nova-llama") }.isSuccess
    }

    override suspend fun load(modelPath: String): Result<Unit> = withContext(Dispatchers.IO) {
        runCatching {
            if (loaded) {
                bridge?.nativeUnload()
                bridge = null
                loaded = false
            }
            require(File(modelPath).let { it.exists() && it.isFile && it.canRead() }) {
                "找不到可读取的 GGUF 模型文件"
            }
            val native = NovaLlama()
            check(native.nativeLoad(modelPath)) { "模型加载失败，请检查 GGUF 格式和设备内存" }
            bridge = native
            loaded = true
        }
    }

    override suspend fun generate(
        messages: List<ChatMessage>,
        onToken: (String) -> Unit
    ): Result<String> = withContext(Dispatchers.IO) {
        runCatching {
            check(loaded) { "请先加载模型" }
            // Qwen3 uses the ChatML-style message boundary tokens.
            // Keep role boundaries explicit so the model sees a real conversation.
            val prompt = buildString {
                append("<|im_start|>system\\n")
                append("你是 NOVA，一个严谨、诚实的中文私人 AI 助手。请直接回答用户的问题。")
                append("<|im_end|>\\n")
                messages.takeLast(12).forEach { message ->
                    val role = when (message.role) {
                        "user" -> "user"
                        "assistant" -> "assistant"
                        else -> "user"
                    }
                    append("<|im_start|>").append(role).append('\\n')
                    append(message.content)
                    append("<|im_end|>\\n")
                }
                append("<|im_start|>assistant\\n")
            }
            val answer = requireNotNull(bridge).nativeGenerate(prompt, 512)
            onToken(answer)
            answer
        }
    }

    override suspend fun cancel() { /* Native generation cancellation will be added with streaming. */ }

    override suspend fun unload() = withContext(Dispatchers.IO) {
        bridge?.nativeUnload()
        bridge = null
        loaded = false
    }
}
