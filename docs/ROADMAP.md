# NOVA Delivery Roadmap

This roadmap is acceptance-driven. A stage is complete only when its exit criteria are demonstrated.

## Stage 0 — Repository and build baseline
- Native Android project structure, reproducible Gradle build, CI build.
- Architecture and privacy boundaries documented.
- Exit: CI produces a debug APK artifact from the repository.

## Stage 1 — Native app foundation
- Compose chat shell, conversation list, settings, model status.
- Local database and migrations; app lifecycle and offline state.
- Exit: install and launch on HONOR 300 Ultra; create and reopen a conversation offline.

## Stage 2 — On-device inference
- Runtime adapter and model manager; model import/download with integrity checks.
- Benchmark candidate quantized models and runtime backends on Snapdragon 8 Gen 3.
- Exit: generate a response in airplane mode; publish measured memory, speed, thermal and battery results. No mock output accepted.

## Stage 3 — Memory and files
- User-approved durable memory with inspect/edit/delete controls.
- Local document import, extraction, indexing, retrieval and source citations.
- Exit: answer from an imported document offline with source attribution; memory persists across restarts and can be deleted.

## Stage 4 — Online capabilities and sync
- Optional web search and cloud inference, clearly labeled.
- Encrypted cross-device sync and browser/desktop companion.
- Exit: online features work when enabled; local chat remains available with network disabled; sync conflicts are recoverable.

## Stage 5 — Hardening and release
- Permission review, threat model, data export/deletion, crash/thermal testing, accessibility and performance.
- Signed release APK and installation/update documentation.
- Exit: end-to-end acceptance suite passes on target phone and desktop/browser companion.

## Out of scope by default
- Sales/customer/collections management.
- Autonomous financial trading. Any future trading component must be separate, disabled by default, separately authorized, risk-limited, and independently stoppable.
