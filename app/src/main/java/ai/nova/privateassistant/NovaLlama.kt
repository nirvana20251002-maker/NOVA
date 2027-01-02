package ai.nova.privateassistant

interface NativeTokenCallback {
    fun onToken(token: String)
}

/** JNI bridge for the on-device llama.cpp runtime. */
class NovaLlama {
    companion object {
        init { System.loadLibrary("nova-llama") }
    }

    external fun nativeSetDiagnosticsPath(path: String)
    external fun nativeLoad(modelPath: String): Boolean
    external fun nativeGenerate(prompt: String, maxTokens: Int, callback: NativeTokenCallback): String
    external fun nativeCancel()
    external fun nativeUnload()
    external fun nativeGetDiagnostics(): String
}
