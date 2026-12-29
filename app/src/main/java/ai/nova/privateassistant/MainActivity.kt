package ai.nova.privateassistant

import android.content.Context
import android.net.Uri
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import android.os.SystemClock
import java.io.File
import java.util.concurrent.atomic.AtomicReference

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        val store = ConversationStore(this)
        val savedPath = getSharedPreferences("nova_settings", MODE_PRIVATE).getString("model_path", null)
        setContent { MaterialTheme { NovaApp(store, savedPath) } }
    }
}

@Composable
private fun NovaApp(store: ConversationStore, savedModelPath: String?) {
    val context = LocalContext.current
    val scope = rememberCoroutineScope()
    val engine = remember { LlamaCppEngine() }
    val messages = remember { mutableStateListOf<ChatMessage>() }
    var draft by remember { mutableStateOf("") }
    var modelPath by remember { mutableStateOf(savedModelPath) }
    var status by remember { mutableStateOf("尚未加载模型") }
    var busy by remember { mutableStateOf(false) }
    var generating by remember { mutableStateOf(false) }

    suspend fun loadModel(path: String) {
        busy = true
        status = "正在加载模型…"
        val prefs = context.getSharedPreferences("nova_settings", Context.MODE_PRIVATE)
        // Stays true if the process crashes during load, to avoid a crash loop.
        prefs.edit().putBoolean("loading_v2", true).commit()
        val result = engine.load(path)
        prefs.edit().putBoolean("loading_v2", false).commit()
        if (result.isSuccess) {
            modelPath = path
            context.getSharedPreferences("nova_settings", Context.MODE_PRIVATE)
                .edit().putString("model_path", path).apply()
            status = "模型已加载 · OpenCL GPU 测试"
        } else {
            status = "加载失败：${result.exceptionOrNull()?.message ?: "未知错误"}"
        }
        busy = false
    }

    val diagnosticExporter = rememberLauncherForActivityResult(ActivityResultContracts.CreateDocument("text/plain")) { uri ->
        if (uri != null) scope.launch {
            val log = File(context.filesDir, "nova-opencl.log")
            val report = engine.diagnostics() + "\n--- 日志文件 ---\n" +
                withContext(Dispatchers.IO) { if (log.exists()) log.readText().takeLast(200_000) else "无" } +
                "\n--- 系统记录的退出原因 ---\n" +
                withContext(Dispatchers.IO) { exitReasons(context) }
            val saved = withContext(Dispatchers.IO) {
                runCatching {
                    requireNotNull(context.contentResolver.openOutputStream(uri)) { "无法创建诊断文件" }
                        .bufferedWriter().use { it.write(report) }
                }
            }
            status = if (saved.isSuccess) "诊断日志已导出" else "导出失败：${saved.exceptionOrNull()?.message}"
        }
    }

    val picker = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { uri: Uri? ->
        if (uri != null) scope.launch {
            busy = true
            status = "正在导入模型文件…"
            val result = withContext(Dispatchers.IO) {
                runCatching {
                    val dir = File(context.filesDir, "models").apply { mkdirs() }
                    val name = (uri.lastPathSegment ?: "model.gguf")
                        .substringAfterLast('/').substringAfterLast(':')
                        .replace(Regex("[^A-Za-z0-9._-]"), "_")
                    require(name.endsWith(".gguf", true)) { "请选择 .gguf 模型文件" }
                    val target = File(dir, name)
                    val temp = File(dir, "$name.importing")
                    val input = requireNotNull(context.contentResolver.openInputStream(uri)) { "无法读取文件" }
                    input.use { source -> temp.outputStream().buffered().use { it -> source.copyTo(it) } }
                    if (target.exists()) target.delete()
                    check(temp.renameTo(target)) { "模型文件保存失败" }
                    target.absolutePath
                }
            }
            result.onSuccess { loadModel(it) }.onFailure {
                status = "导入失败：${it.message ?: "未知错误"}"
                busy = false
            }
        }
    }

    LaunchedEffect(store) {
        messages.addAll(withContext(Dispatchers.IO) { store.getMessages() })
    }
    LaunchedEffect(savedModelPath) {
        val crashed = context.getSharedPreferences("nova_settings", Context.MODE_PRIVATE).getBoolean("loading_v2", false)
        if (crashed) status = "上次加载时闪退了，请先导出诊断日志"
        else if (!savedModelPath.isNullOrBlank() && File(savedModelPath).canRead()) loadModel(savedModelPath)
    }

    Surface(Modifier.fillMaxSize(), color = MaterialTheme.colorScheme.background) {
        Column(Modifier.fillMaxSize().padding(16.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
            Text("NOVA", style = MaterialTheme.typography.headlineLarge)
            Text("私人 AI · 本地优先", style = MaterialTheme.typography.titleMedium)
            Text("模型状态：$status", color = MaterialTheme.colorScheme.secondary)
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                OutlinedButton(onClick = { diagnosticExporter.launch("NOVA-diagnostics.txt") }, enabled = !busy) {
                    Text("导出诊断日志")
                }
                Button(onClick = { picker.launch(arrayOf("*/*")) }, enabled = !busy && !generating) {
                    Text(if (modelPath == null) "导入 GGUF 模型" else "更换模型")
                }
                if (modelPath != null) Button(
                    enabled = !busy && !generating,
                    onClick = { scope.launch {
                        engine.unload()
                        modelPath = null
                        context.getSharedPreferences("nova_settings", Context.MODE_PRIVATE)
                            .edit().remove("model_path").apply()
                        status = "模型已卸载"
                    } }
                ) { Text("卸载") }
            }
            LazyColumn(Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                items(messages, key = { it.id }) { message ->
                    Surface(color = MaterialTheme.colorScheme.surfaceVariant, shape = MaterialTheme.shapes.medium) {
                        Text(
                            if (message.role == "user") "你：${message.content}" else "NOVA：${message.content}",
                            Modifier.fillMaxWidth().padding(12.dp)
                        )
                    }
                }
            }
            Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                TextField(
                    value = draft, onValueChange = { draft = it },
                    modifier = Modifier.weight(1f), placeholder = { Text("输入消息") },
                    singleLine = true, enabled = !generating
                )
                if (generating) {
                    OutlinedButton(onClick = {
                        status = "正在请求停止生成…"
                        scope.launch { engine.cancel() }
                    }) { Text("停止") }
                }
                Button(
                    enabled = draft.isNotBlank() && !busy && !generating,
                    onClick = {
                        val value = draft.trim()
                        if (value.isNotEmpty()) {
                            val id = maxOf(System.currentTimeMillis(), (messages.lastOrNull()?.id ?: 0L) + 1L)
                            val user = ChatMessage(id, "user", value, id)
                            messages.add(user)
                            draft = ""
                            generating = true
                            scope.launch {
                                try {
                                    status = "正在保存消息…"
                                    withContext(Dispatchers.IO) { store.insert(user) }
                                    if (modelPath == null) {
                                        status = "请先导入 GGUF 模型；消息已保存"
                                    } else {
                                        val replyId = maxOf(System.currentTimeMillis(), (messages.last().id + 1L))
                                        val streamed = AtomicReference("")
                                        var lastUiUpdate = 0L
                                        messages.add(ChatMessage(replyId, "assistant", "", replyId))
                                        status = "正在生成 · 已收到 0 字"
                                        val promptMessages = messages.filter { it.content.isNotBlank() }
                                        status = "正在进入本地推理…"
                                        val result = engine.generate(promptMessages) { token ->
                                            val preview = streamed.updateAndGet { it + token }
                                            val now = SystemClock.elapsedRealtime()
                                            if (now - lastUiUpdate >= 150L) {
                                                lastUiUpdate = now
                                                scope.launch {
                                                    val index = messages.indexOfFirst { it.id == replyId }
                                                    if (index >= 0) {
                                                        messages[index] = ChatMessage(replyId, "assistant", preview, replyId)
                                                    }
                                                    status = "正在生成 · 已收到 ${preview.length} 字"
                                                }
                                            }
                                        }
                                        val failure = result.exceptionOrNull()
                                        val answer = result.getOrNull()?.takeIf { it.isNotBlank() } ?: streamed.get()
                                        if (answer.isNotBlank()) {
                                            val reply = ChatMessage(replyId, "assistant", answer, replyId)
                                            val index = messages.indexOfFirst { it.id == replyId }
                                            if (index >= 0) messages[index] = reply
                                            withContext(Dispatchers.IO) { store.insert(reply) }
                                            status = when {
                                                failure is kotlinx.coroutines.CancellationException -> "已停止生成 · 已保存已生成内容"
                                                failure != null -> "生成中断 · 已保存已生成内容：${failure.message ?: "未知错误"}"
                                                else -> "模型已加载 · OpenCL GPU 测试"
                                            }
                                        } else {
                                            val index = messages.indexOfFirst { it.id == replyId }
                                            if (index >= 0) messages.removeAt(index)
                                            status = when {
                                                failure is kotlinx.coroutines.CancellationException -> "已停止生成"
                                                failure != null -> "推理失败：${failure.message ?: "未知错误"}"
                                                else -> "推理结束，但模型没有返回文本"
                                            }
                                        }
                                    }
                                } catch (e: Exception) {
                                    status = "发送异常：${e.message ?: e.javaClass.simpleName}"
                                } finally {
                                    generating = false
                                }
                            }
                        }
                    }
                ) { Text(if (generating) "思考中" else "发送") }
            }
        }
    }
}

/** Why Android says earlier processes of this app ended (Android 11+). */
private fun exitReasons(context: android.content.Context): String {
    if (android.os.Build.VERSION.SDK_INT < 30) return "系统版本过低"
    return try {
        val am = context.getSystemService(android.content.Context.ACTIVITY_SERVICE) as android.app.ActivityManager
        val out = StringBuilder()
        var traces = 0
        for (info in am.getHistoricalProcessExitReasons(context.packageName, 0, 8)) {
            // reason: 2=signal 3=low memory 4=Java crash 5=native crash 6=ANR
            out.append("time=${info.timestamp} reason=${info.reason} status=${info.status} ")
                .append("rssKB=${info.rss} description=${info.description}\n")
            if ((info.reason == 4 || info.reason == 5 || info.reason == 6) && traces < 2) {
                val bytes = info.traceInputStream?.use { it.readBytes() } ?: continue
                traces++
                // The native tombstone is binary; keep its readable strings.
                Regex("[\\x20-\\x7E]{4,}").findAll(String(bytes, Charsets.ISO_8859_1))
                    .take(500).forEach { out.append("  ").append(it.value).append('\n') }
            }
        }
        if (out.isEmpty()) "无记录" else out.toString()
    } catch (e: Exception) {
        "读取失败：$e"
    }
}
