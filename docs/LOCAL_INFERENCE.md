# NOVA Local Inference Integration

Status: engineering decision recorded; runtime is not yet integrated or verified in NOVA.

## Selected baseline

Use the official `ggml-org/llama.cpp` Android binding as the first integration candidate instead of inventing a JNI layer. The upstream sample provides:
- An Android Kotlin inference facade with model lifecycle state.
- GGUF metadata reading and app-private model storage.
- Streaming token generation through Kotlin Flow.
- A CMake/JNI bridge to llama.cpp.

Upstream references:
- https://github.com/ggml-org/llama.cpp/tree/master/examples/llama.android
- https://github.com/ggml-org/llama.cpp/blob/master/docs/android.md
- https://github.com/ggml-org/llama.cpp/blob/master/docs/backend/OPENCL.md

## Device target

Initial target: HONOR 300 Ultra, Snapdragon 8 Gen 3, Adreno 750, Android 16, 12 GB physical RAM.

Build target: `arm64-v8a`, Android API 28 minimum for the existing NOVA app. The upstream sample currently sets a higher minSdk, so its Gradle configuration must be adapted rather than copied blindly.

## Backend strategy

1. First produce a portable arm64-v8a CPU build and verify end-to-end inference.
2. Add the llama.cpp OpenCL backend as a separate Android build variant after the CPU path works.
3. Detect backend availability at runtime; never claim GPU acceleration unless the selected backend is actually active.
4. Keep CPU fallback available when OpenCL is unavailable or unstable.

The upstream OpenCL backend documentation lists Android support verified on Snapdragon 8 Gen 3. Device-specific performance still requires testing on the actual HONOR handset.

## NOVA integration contract

Adapt the upstream engine behind NOVA's existing `InferenceEngine` interface:
- Load/unload a selected GGUF model from app-private storage.
- Keep inference off the main thread.
- Stream generated text to the Compose UI.
- Support cancellation and explicit error states.
- Persist both user and assistant messages in the existing SQLite store.
- Keep model files outside the APK; import through Android's document picker and copy into app-private model storage.
- Never return canned or placeholder answers as if they were model output.

## Initial model and memory policy

Start with a small 1B–3B-class instruct model in a suitable GGUF quantization, with a conservative context length (initially 2K–4K). Confirm actual RAM use, load time, generation speed, thermal behavior, and stability before increasing model size or context. Do not count Android RAM expansion as physical memory.

## Build and acceptance gates

- CI builds the native arm64 library and debug APK reproducibly.
- APK installs and launches on the target phone.
- User can import a GGUF file and see model metadata.
- Model loads without crashing or exhausting memory.
- A Chinese prompt produces a real streamed answer with networking disabled.
- Both sides of the exchange survive app restart.
- Backend status is reported honestly (CPU or OpenCL).
- Cancellation and unload release native resources.

Until these gates pass on the physical phone, local inference remains marked as experimental and not yet supported.
