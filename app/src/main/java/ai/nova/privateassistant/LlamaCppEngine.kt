package ai.nova.privateassistant

import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.io.File

/** llama.cpp adapter using the bundled Snapdragon OpenCL backend with GPU-layer offload requested. */
class LlamaCppEngine : InferenceEngine {
    override val id: String = "llama.cpp-snapdragon-opencl"
    private var bridge: NovaLlama? = null
    private var loaded = false
    @Volatile private var lastStage: String = "尚未开始推理"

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
        lastStage = "generate: 已进入引擎"
        runCatching {
            check(loaded) { "请先加载模型" }
            lastStage = "generate: 正在构建提示词"
            val prompt = buildString {
                append("<|im_start|>system\n")
                append("你是 NOVA，一个严谨、诚实的中文私人 AI 助手。请直接回答用户的问题。\n/no_think")
                append("<|im_end|>\n")
                messages.asSequence()
                    .filter { it.content.isNotBlank() }
                    .filter { it.role == "user" || it.role == "assistant" }
                    .toList()
                    .takeLast(12)
                    .forEach { message ->
                    val role = if (message.role == "assistant") "assistant" else "user"
                    append("<|im_start|>").append(role).append('\n')
                    append(message.content)
                    append("<|im_end|>\n")
                }
                append("<|im_start|>assistant\n")
            }
            lastStage = "generate: 提示词完成，准备进入 JNI"
            val callback = object : NativeTokenCallback {
                override fun onToken(token: String) {
                    if (token.isNotEmpty()) onToken.invoke(token)
                }
            }
            lastStage = "generate: 已调用 nativeGenerate，等待原生推理返回"
            val answer = requireNotNull(bridge).nativeGenerate(prompt, 256, callback)
            lastStage = "generate: 原生推理已返回，正在处理结果"
            when {
                answer.startsWith("!NOVA_ERROR!") -> error(answer.removePrefix("!NOVA_ERROR!"))
                answer == "!NOVA_CANCELLED!" -> throw kotlinx.coroutines.CancellationException("生成已停止")
                else -> answer
            }
        }
    }

    override suspend fun cancel() {
        withContext(Dispatchers.IO) { bridge?.nativeCancel() }
    }

    suspend fun probeOpenCL(): String = withContext(Dispatchers.IO) {
        NovaLlama().nativeProbeOpenCL()
    }

    suspend fun diagnostics(): String = withContext(Dispatchers.IO) {
        val nativeLog = runCatching { bridge?.nativeGetDiagnostics() }.getOrNull()
            ?: "原生推理日志暂不可用；请确认模型已加载并至少尝试发送一次消息。\n"
        "NOVA 诊断报告\n时间：${java.time.Instant.now()}\n引擎：$id\n模型状态：${if (loaded) "已加载" else "未加载"}\n最近阶段：$lastStage\n\n$nativeLog"
    }

    override suspend fun unload() = withContext(Dispatchers.IO) {
        bridge?.nativeUnload()
        bridge = null
        loaded = false
    }
}
