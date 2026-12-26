# NOVA Local Inference Integration

Status: the Android CPU inference path is implemented in the application source, but real model loading and generation have not yet passed acceptance on the HONOR 300 Ultra.

## Current implementation

- Kotlin runtime adapter: `LlamaCppEngine`, behind the `InferenceEngine` interface.
- JNI bridge: `NovaLlama` and `app/src/main/cpp/nova_llama.cpp`.
- Native dependency: upstream `ggml-org/llama.cpp`, pinned to `b5401` through CMake FetchContent.
- Model handling: Android document picker imports a user-selected GGUF into app-private storage; model files are not bundled in the APK.
- Runtime mode: CPU-only baseline (`n_gpu_layers = 0`); the app must not claim GPU acceleration.
- Generation: prompt tokenization, chunked prompt decode, token streaming, cancellation, unload, and native diagnostics are implemented.

## Target device and model

Primary device: HONOR 300 Ultra, Snapdragon 8 Gen 3, Adreno 750, Android 16, 12 GB physical RAM.

Primary model target: Qwen3-8B Instruct in GGUF Q4_K_M quantization, subject to measured memory use and thermal stability on the actual phone. The model is not included in the APK or repository; it must be imported separately.

Build ABIs: `arm64-v8a` for the phone and `x86_64` for emulator diagnostics. Android API 28 is the current minimum SDK.

## Current CI coverage

The Android Emulator Diagnostics workflow currently:
1. Builds the debug APK.
2. Checks that both `arm64-v8a` and `x86_64` JNI libraries are packaged.
3. Installs and launches the app in an Android x86_64 emulator.
4. Checks for fatal crashes and ANRs.

The next CI gate also loads `libnova-llama.so` from the running app and asserts a `NATIVE_RUNTIME_READY=true` log marker. This verifies dynamic library loading/linkage, not model inference.

## Remaining acceptance gates

- [ ] CI proves the native library loads in the emulator.
- [ ] Import the target Qwen3-8B Q4_K_M GGUF on the HONOR 300 Ultra.
- [ ] Model loads without crash or memory exhaustion.
- [ ] With networking disabled, a Chinese prompt produces a real streamed model answer.
- [ ] Measure load time, first-token latency, generation speed, RAM use, and thermal behavior.
- [ ] Confirm conversation persistence after app restart.
- [ ] Verify cancellation and unload release native resources.
- [ ] Report CPU/OpenCL backend honestly; OpenCL is not implemented in this CPU baseline.

A successful APK build, emulator launch, or native-library load is not a substitute for the real on-device Qwen3-8B response test. Local inference remains experimental until the physical-device gates pass.
