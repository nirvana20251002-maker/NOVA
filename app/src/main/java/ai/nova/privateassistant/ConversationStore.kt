package ai.nova.privateassistant

import android.content.ContentValues
import android.content.Context
import android.database.sqlite.SQLiteDatabase
import android.database.sqlite.SQLiteOpenHelper

data class ChatMessage(
    val id: Long,
    val role: String,
    val content: String,
    val createdAt: Long
)

class ConversationStore(context: Context) :
    SQLiteOpenHelper(context, "nova_local.db", null, 1) {

    override fun onCreate(db: SQLiteDatabase) {
        db.execSQL(
            """
            CREATE TABLE messages (
                id INTEGER PRIMARY KEY,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at INTEGER NOT NULL
            )
            """.trimIndent()
        )
    }

    override fun onUpgrade(db: SQLiteDatabase, oldVersion: Int, newVersion: Int) {
        // Add explicit, non-destructive migrations when the schema changes.
    }

    fun insert(message: ChatMessage) {
        val values = ContentValues().apply {
            put("id", message.id)
            put("role", message.role)
            put("content", message.content)
            put("created_at", message.createdAt)
        }
        writableDatabase.insertOrThrow("messages", null, values)
    }

    fun getMessages(): List<ChatMessage> {
        val result = mutableListOf<ChatMessage>()
        readableDatabase.query(
            "messages",
            arrayOf("id", "role", "content", "created_at"),
            null, null, null, null,
            "created_at ASC"
        ).use { cursor ->
            while (cursor.moveToNext()) {
                result += ChatMessage(
                    id = cursor.getLong(0),
                    role = cursor.getString(1),
                    content = cursor.getString(2),
                    createdAt = cursor.getLong(3)
                )
            }
        }
        return result
    }
}
