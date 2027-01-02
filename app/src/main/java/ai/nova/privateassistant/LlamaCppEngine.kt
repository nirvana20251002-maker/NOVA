package ai.nova.privateassistant

import android.content.Context
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.io.File

/** llama.cpp adapter using the official b13885 Snapdragon runtime with OpenCL backend. */
class LlamaCppEngine(context: Context) : InferenceEngine {
    private val appContext = context.applicationContext
    private val diagnosticPrefs = appContext.getSharedPreferences("nova_diagnostics", Context.MODE_PRIVATE)
    override val id: String = "llama.cpp-b13885-snapdragon-opencl"
    private var bridge: NovaLlama? = null
    private var loaded = false
    @Volatile private var lastStage: String =
        diagnosticPrefs.getString("last_stage", "尚未开始推理") ?: "尚未开始推理"

    private fun markStage(value: String) {
        lastStage = value
        // commit() is intentional: the checkpoint must survive a native SIGSEGV/process death.
        diagnosticPrefs.edit()
            .putString("last_stage", value)
            .putString("last_stage_time", java.time.Instant.now().toString())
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
            if (loaded) {
                bridge?.nativeUnload()
                bridge = null
                loaded = false
            }
            require(File(modelPath).let { it.exists() && it.isFile && it.canRead() }) {
                "找不到可读取的 GGUF 模型文件"
            }
            val native = NovaLlama()
            native.nativeSetDiagnosticsPath(File(appContext.filesDir, "nova-native.log").absolutePath)
            check(native.nativeLoad(modelPath)) { "模型加载失败，请检查 GGUF 格式和设备内存" }
            bridge = native
            loaded = true
            // Do not overwrite last generation checkpoint here. On restart this is
            // often an automatic model reload after a crash; preserve the failed stage.
            lastStage = "nativeLoad: 模型与上下文加载完成（本次进程）"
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
                answer.startsWith("!NOVA_ERROR!") -> {
                    markStage("generate: JNI 正常返回错误结果")
                    error(answer.removePrefix("!NOVA_ERROR!"))
                }
                answer == "!NOVA_CANCELLED!" -> {
                    markStage("generate: JNI 正常返回取消结果")
                    throw kotlinx.coroutines.CancellationException("生成已停止")
                }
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
        val nativeLog = runCatching {
            val persisted = File(appContext.filesDir, "nova-native.log")
            if (persisted.isFile) persisted.readText() else bridge?.nativeGetDiagnostics().orEmpty()
        }.getOrDefault("原生诊断日志当前不可用。")
        val savedStage = diagnosticPrefs.getString("last_stage", lastStage) ?: lastStage
        val savedTime = diagnosticPrefs.getString("last_stage_time", "未知")
        val savedVersion = diagnosticPrefs.getString("version_name", BuildConfig.VERSION_NAME) ?: BuildConfig.VERSION_NAME
        val savedCommit = diagnosticPrefs.getString("build_commit", BuildConfig.GIT_COMMIT) ?: BuildConfig.GIT_COMMIT
        """
        NOVA 诊断报告
        时间：${java.time.Instant.now()}
        当前应用版本：${BuildConfig.VERSION_NAME}
        当前 versionCode：${BuildConfig.VERSION_CODE}
        当前 Git commit：${BuildConfig.GIT_COMMIT}
        上次阶段记录版本：$savedVersion
        上次阶段记录 commit：$savedCommit
        引擎标识：$id
        当前进程模型状态：${if (loaded) "已加载" else "未加载"}
        最近持久化推理阶段：$savedStage
        阶段记录时间：$savedTime

        $nativeLog
        """.trimIndent()
    }

    override suspend fun unload() = withContext(Dispatchers.IO) {
        bridge?.nativeUnload()
        bridge = null
        loaded = false
    }
}
