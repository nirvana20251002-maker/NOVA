# NOVA Local Inference Integration

Status: Adreno Vulkan quarantined by default; CPU fallback build is the current stability baseline. Physical-device inference acceptance is still required.

## Current crash containment

The HONOR 300 Ultra crash report identifies an uncaught C++ `std::out_of_range: unordered_map::at: key not found` from the `ggml-vulkan` path during `llama_decode`. The matching Adreno Vulkan failure class is documented in upstream llama.cpp issue #12421: a Vulkan compute-pipeline creation failure followed by the same uncaught map lookup exception.

The safe-fallback branch therefore makes two explicit changes:

- `NOVA_ENABLE_VULKAN` is OFF by default; the Android build does not package/activate the ggml Vulkan backend unless explicitly opted in.
- `n_gpu_layers` is set to zero and diagnostics identify the backend as `CPU_STABLE_FALLBACK`.
- Native model/context creation and each decode call are guarded against C++ exceptions so exceptions that reach the JNI caller are converted to logged failures rather than escaping the JNI boundary.

This is a containment/stability fix, not a claim that Adreno Vulkan is repaired. GPU acceleration must remain disabled until a patched backend passes real-device load, prompt-decode, generation, cancellation, and thermal tests.

## Device and model

Target: HONOR 300 Ultra, Snapdragon 8 Gen 3, Adreno 750, Android 16, 12 GB RAM.
Model target: Qwen3-8B Instruct GGUF Q4_K_M; the model is imported separately and is not bundled in the APK.

## Acceptance gates

- [ ] CI builds the arm64 APK with Vulkan disabled by default.
- [ ] APK installs and launches on the HONOR 300 Ultra.
- [ ] Qwen3-8B Q4_K_M loads without crash or memory exhaustion.
- [ ] With networking disabled, a Chinese prompt produces a real streamed answer.
- [ ] Diagnostics report `CPU_STABLE_FALLBACK` and zero GPU layers.
- [ ] Cancellation and unload release native resources.
- [ ] A separate Vulkan experiment passes on-device before Vulkan is re-enabled.

## Re-enabling Vulkan

Only set `-DNOVA_ENABLE_VULKAN=ON` for a dedicated experiment build after the Adreno backend fix is verified. Do not use that build as the stable daily driver before the physical-device acceptance gates pass.
