package ai.nova.privateassistant

import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.weight
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextField
import androidx.compose.material3.Button
import androidx.compose.runtime.*
import androidx.compose.ui.Modifier
import androidx.compose.ui.unit.dp

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContent { MaterialTheme { NovaApp() } }
    }
}

@Composable
private fun NovaApp() {
    var draft by remember { mutableStateOf("") }
    val messages = remember { mutableStateListOf("NOVA 项目界面已启动。当前尚未连接本地或云端模型。") }

    Surface(modifier = Modifier.fillMaxSize(), color = MaterialTheme.colorScheme.background) {
        Column(
            modifier = Modifier.fillMaxSize().padding(20.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp)
        ) {
            Text("NOVA", style = MaterialTheme.typography.headlineLarge)
            Text("私人 AI · 本地优先", style = MaterialTheme.typography.titleMedium)
            Text("模型状态：尚未接入", color = MaterialTheme.colorScheme.secondary)
            LazyColumn(modifier = Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                items(messages) { message ->
                    Surface(
                        color = MaterialTheme.colorScheme.surfaceVariant,
                        shape = MaterialTheme.shapes.medium
                    ) {
                        Text(message, modifier = Modifier.fillMaxWidth().padding(12.dp))
                    }
                }
            }
            Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                TextField(
                    value = draft,
                    onValueChange = { draft = it },
                    modifier = Modifier.weight(1f),
                    placeholder = { Text("输入消息（模型接入后可对话）") },
                    singleLine = true
                )
                Button(onClick = {
                    val value = draft.trim()
                    if (value.isNotEmpty()) {
                        messages.add("你：$value")
                        messages.add("当前版本尚未接入推理引擎，暂不能生成 AI 回复。")
                        draft = ""
                    }
                }) { Text("发送") }
            }
        }
    }
}
