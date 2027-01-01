# MLC-LLM Adreno 750 isolated smoke test

This branch builds the upstream MLC-LLM Android demo independently of NOVA's Vulkan implementation. It is a hardware/runtime experiment only; no NOVA inference-engine integration is included until a physical-device test confirms the OpenCL GPU path.

Target device: HONOR 300 Ultra, Snapdragon 8 Gen 3, Adreno 750.

Upstream MLC-LLM source is pinned in `.github/workflows/mlc-llm-adreno750-build.yml`.
