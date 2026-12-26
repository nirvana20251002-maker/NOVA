package ai.nova.privateassistant

import android.util.Log
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import java.io.File

@RunWith(AndroidJUnit4::class)
class NativeInferenceSmokeTest {
    @Test
    fun qwen3GgufLoadsAndGeneratesChineseAnswer() {
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        val model = File(requireNotNull(context.getExternalFilesDir(null)), "Qwen3-0.6B-Q4_0.gguf")
        assertTrue("CI GGUF fixture is missing: ${model.absolutePath}", model.isFile && model.canRead())

        val engine = NovaLlama()
        Log.i("NOVA_INFERENCE_TEST", "MODEL_LOAD_BEGIN path=${model.absolutePath} bytes=${model.length()}")
        assertTrue("llama.cpp failed to load the Qwen3 GGUF fixture", engine.nativeLoad(model.absolutePath))
        Log.i("NOVA_INFERENCE_TEST", "MODEL_LOAD_OK")

        val output = StringBuilder()
        val prompt = "<|im_start|>system\n你是一个严谨的中文助手。请直接回答，不要展示思考过程。/no_think<|im_end|>\n" +
            "<|im_start|>user\n请用中文回答：1加1等于几？只回答结果。<|im_end|>\n" +
            "<|im_start|>assistant\n"
        try {
            Log.i("NOVA_INFERENCE_TEST", "GENERATION_BEGIN")
            val answer = engine.nativeGenerate(prompt, 48, object : NativeTokenCallback {
                override fun onToken(token: String) { output.append(token) }
            })
            Log.i("NOVA_INFERENCE_TEST", "GENERATION_RESULT answer_chars=${answer.length} callback_chars=${output.length}")
            assertFalse("Native inference returned an error: $answer", answer.startsWith("!NOVA_ERROR!"))
            assertFalse("Native inference was unexpectedly cancelled", answer == "!NOVA_CANCELLED!")
            assertTrue("Qwen3 generated no text. answer='$answer' callback='$output'", answer.isNotBlank() || output.isNotBlank())
        } finally {
            engine.nativeUnload()
        }
    }
}
