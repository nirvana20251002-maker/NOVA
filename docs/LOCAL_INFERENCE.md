# NOVA Local Inference Integration

Status: the Android CPU inference path is implemented in the application source. The x86_64 emulator has now passed APK build, native-library packaging, app launch, and dynamic JNI library-load checks. Real Qwen3-8B model loading and generation have not yet passed acceptance on the HONOR 300 Ultra.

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

The Android Emulator Diagnostics workflow has passed on commit `1166eacb60a2de278ba4f66835b4c9be66831799` (run [#40](https://github.com/nirvana20251002-maker/NOVA/actions/runs/51986531133)):

1. Builds the debug APK.
2. Checks that both `arm64-v8a` and `x86_64` JNI libraries are packaged.
3. Boots an Android x86_64 emulator, installs and launches NOVA.
4. Checks for fatal crashes and ANRs.
5. Loads `libnova-llama.so` from the running app and asserts `NATIVE_RUNTIME_READY=true`.

This verifies dynamic library loading/linkage only. The emulator workflow explicitly does not test a real Qwen3-8B response.

## Remaining acceptance gates

- [x] CI proves the native library loads in the x86_64 emulator.
- [ ] Import the target Qwen3-8B Q4_K_M GGUF on the HONOR 300 Ultra.
- [ ] Model loads without crash or memory exhaustion.
- [ ] With networking disabled, a Chinese prompt produces a real streamed model answer.
- [ ] Measure load time, first-token latency, generation speed, RAM use, and thermal behavior.
- [ ] Confirm conversation persistence after app restart.
- [ ] Verify cancellation and unload release native resources.
- [ ] Report CPU/OpenCL backend honestly; OpenCL is not implemented in this CPU baseline.

A successful APK build, emulator launch, or native-library load is not a substitute for the real on-device Qwen3-8B response test. Local inference remains experimental until the physical-device gates pass.
