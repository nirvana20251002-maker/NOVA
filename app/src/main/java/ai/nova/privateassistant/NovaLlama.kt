package ai.nova.privateassistant

/**
 * Minimal JNI bridge for the CPU-first llama.cpp milestone.
 * Native library is packaged for arm64-v8a by the Android CMake build.
 */
class NovaLlama {
    companion object {
        init { System.loadLibrary("nova-llama") }
    }

    external fun nativeLoad(modelPath: String): Boolean
    external fun nativeGenerate(prompt: String, maxTokens: Int): String
    external fun nativeUnload()
}
