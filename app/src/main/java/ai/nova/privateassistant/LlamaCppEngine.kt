package ai.nova.privateassistant

import android.content.Context
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.io.File

/** llama.cpp adapter; GPU offload is requested by the native model parameters. */
class LlamaCppEngine(context: Context) : InferenceEngine {
    private val appContext = context.applicationContext
    private val diagnosticPrefs = appContext.getSharedPreferences("nova_diagnostics", Context.MODE_PRIVATE)
    override val id: String = "llama.cpp-vulkan-requested"
    private var bridge: NovaLlama? = null
    private var loaded = false
    @Volatile private var lastStage: String =
        diagnosticPrefs.getString("last_stage", "尚未开始推理") ?: "尚未开始推理"

    private fun markStage(value: String) {
        lastStage = value
        // Persist before entering JNI so the last stage survives a native process crash.
        diagnosticPrefs.edit().putString("last_stage", value)
            .putString("build_commit", BuildConfig.GIT_COMMIT)
            .putString("version_name", BuildConfig.VERSION_NAME)
            .putInt("version_code", BuildConfig.VERSION_CODE)
            .commit()
    }

    override suspend fun isAvailable(): Boolean = withContext(Dispatchers.IO) {
        runCatching { System.loadLibrary("nova-llama") }.isSuccess
    }

    override suspend fun load(modelPath: String): Result<Unit> = withContext(Dispatchers.IO) {
        runCatching {
            markStage("nativeLoad: 开始加载模型")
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
            markStage("nativeLoad: 模型与上下文加载完成")
        }
    }

    override suspend fun generate(
        messages: List<ChatMessage>,
        onToken: (String) -> Unit
    ): Result<String> = withContext(Dispatchers.IO) {
        markStage("generate: 已进入引擎，准备检查模型状态")
        runCatching {
            check(loaded) { "请先加载模型" }
            markStage("generate: 正在构建提示词")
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
            markStage("generate: 提示词完成，准备进入 JNI")
            val callback = object : NativeTokenCallback {
                override fun onToken(token: String) {
                    if (token.isNotEmpty()) onToken.invoke(token)
                }
            }
            markStage("generate: 已调用 nativeGenerate，等待原生推理返回")
            val answer = requireNotNull(bridge).nativeGenerate(prompt, 256, callback)
            markStage("generate: 原生推理已返回，正在处理结果")
            when {
                answer.startsWith("!NOVA_ERROR!") -> error(answer.removePrefix("!NOVA_ERROR!"))
                answer == "!NOVA_CANCELLED!" -> throw kotlinx.coroutines.CancellationException("生成已停止")
                else -> {
                    markStage("generate: 推理完成")
                    answer
                }
            }
        }
    }

    override suspend fun cancel() {
        withContext(Dispatchers.IO) { bridge?.nativeCancel() }
    }

    suspend fun diagnostics(): String = withContext(Dispatchers.IO) {
        val nativeLog = runCatching { bridge?.nativeGetDiagnostics() }.getOrNull()
            ?: "原生推理日志暂不可用；如果应用刚刚发生过闪退，请查看下方持久化阶段。\n"
        val savedStage = diagnosticPrefs.getString("last_stage", lastStage) ?: lastStage
        """
        NOVA 诊断报告
        时间：${java.time.Instant.now()}
        应用版本：${BuildConfig.VERSION_NAME}
        versionCode：${BuildConfig.VERSION_CODE}
        Git commit：${BuildConfig.GIT_COMMIT}
        引擎标识：$id
        模型状态：${if (loaded) "已加载" else "未加载（若刚发生闪退，进程已重启）"}
        最近持久化阶段：$savedStage

        $nativeLog
        """.trimIndent()
    }

    override suspend fun unload() = withContext(Dispatchers.IO) {
        markStage("nativeUnload: 正在释放模型")
        bridge?.nativeUnload()
        bridge = null
        loaded = false
        markStage("nativeUnload: 模型已卸载")
    }
}
