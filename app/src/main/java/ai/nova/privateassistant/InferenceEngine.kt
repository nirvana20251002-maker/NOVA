package ai.nova.privateassistant

/**
 * Runtime boundary for on-device language models.
 * Implementations must report real availability and must never return canned replies.
 */
interface InferenceEngine {
    val id: String
    suspend fun isAvailable(): Boolean
    suspend fun load(modelPath: String): Result<Unit>
    suspend fun generate(
        messages: List<ChatMessage>,
        onToken: (String) -> Unit
    ): Result<String>
    suspend fun cancel()
    suspend fun unload()
}
