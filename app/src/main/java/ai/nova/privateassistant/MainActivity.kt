package ai.nova.privateassistant

import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.weight
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.material3.Button
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextField
import androidx.compose.runtime.*
import androidx.compose.ui.Modifier
import androidx.compose.ui.unit.dp
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        val store = ConversationStore(this)
        setContent { MaterialTheme { NovaApp(store) } }
    }
}

@Composable
private fun NovaApp(store: ConversationStore) {
    var draft by remember { mutableStateOf("") }
    val messages = remember { mutableStateListOf<ChatMessage>() }
    val scope = rememberCoroutineScope()

    LaunchedEffect(store) {
        val saved = withContext(Dispatchers.IO) { store.getMessages() }
        messages.clear()
        messages.addAll(saved)
    }

    Surface(modifier = Modifier.fillMaxSize(), color = MaterialTheme.colorScheme.background) {
        Column(
            modifier = Modifier.fillMaxSize().padding(20.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp)
        ) {
            Text("NOVA", style = MaterialTheme.typography.headlineLarge)
            Text("私人 AI · 本地优先", style = MaterialTheme.typography.titleMedium)
            Text("模型状态：尚未接入", color = MaterialTheme.colorScheme.secondary)
            LazyColumn(modifier = Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                items(messages, key = { it.id }) { message ->
                    Surface(
                        color = MaterialTheme.colorScheme.surfaceVariant,
                        shape = MaterialTheme.shapes.medium
                    ) {
                        Text(
                            text = if (message.role == "user") "你：${message.content}" else "NOVA：${message.content}",
                            modifier = Modifier.fillMaxWidth().padding(12.dp)
                        )
                    }
                }
            }
            Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                TextField(
                    value = draft,
                    onValueChange = { draft = it },
                    modifier = Modifier.weight(1f),
                    placeholder = { Text("输入消息") },
                    singleLine = true
                )
                Button(onClick = {
                    val value = draft.trim()
                    if (value.isNotEmpty()) {
                        val now = System.currentTimeMillis()
                        val message = ChatMessage(
                            id = now,
                            role = "user",
                            content = value,
                            createdAt = now
                        )
                        messages.add(message)
                        scope.launch(Dispatchers.IO) { store.insert(message) }
                        draft = ""
                    }
                }) { Text("发送") }
            }
        }
    }
}
