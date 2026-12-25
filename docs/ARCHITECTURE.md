# NOVA Architecture

## Product boundary
NOVA is a private, local-first personal AI for Android first, with browser/desktop access and optional cloud services. The Android application is the primary trusted client. A web interface is a companion, not a substitute for the native application.

## System layers
1. **Native Android client** — Kotlin, Jetpack Compose, lifecycle-aware UI, explicit permissions, background-work controls, and secure local storage.
2. **Inference runtime** — replaceable runtime interface. Evaluate llama.cpp/GGUF, Qualcomm AI runtimes, and MLC on the target Snapdragon 8 Gen 3 device. Select a production runtime only after measuring compatibility, memory use, thermal behavior, token throughput, and battery impact.
3. **Local data** — conversations, user-approved memories, settings, and file metadata stored locally. Encrypt sensitive persisted data; keep secrets out of source control and logs.
4. **Capability layer** — chat, writing, file extraction, retrieval, and tool invocation exposed through narrow interfaces. Tools require explicit permission scopes and confirmation for consequential actions.
5. **Optional cloud layer** — online search, remote inference, and encrypted synchronization. Cloud features must be independently switchable; offline core functions must degrade gracefully.
6. **Companion clients** — browser/desktop clients authenticate to the user's NOVA service and synchronize only explicitly selected data.

## Core interfaces
- `InferenceEngine`: load/unload model, generate response, stream tokens, cancel generation, report runtime capabilities.
- `ConversationRepository`: create/read/search conversations and append messages.
- `MemoryRepository`: propose, approve, revise, and delete durable memories with provenance.
- `DocumentPipeline`: import with user permission, extract text/metadata, index locally, and remove source/index together.
- `SyncProvider`: encrypted, conflict-aware synchronization; disabled by default until configured.
- `ToolRegistry`: capability declarations, permission checks, confirmation gates, audit events.

## Privacy and safety invariants
- Local inference and local data remain usable without network access.
- No file access beyond user-granted Android picker permissions.
- No silent upload of conversations, files, or memories.
- Cloud inference/search clearly indicates when content leaves the device.
- Tool execution is deny-by-default; financial transactions and other irreversible actions require separate opt-in, limits, and a kill switch. No autonomous trading is part of the default product.
- Provide export and deletion paths for user data.

## Target-device validation
Initial target: HONOR 300 Ultra, Snapdragon 8 Gen 3 / Adreno 750, 12 GB physical RAM, Android 16. The runtime/model combination is not considered supported until on-device tests pass. RAM expansion is not counted as physical memory.

## Delivery principle
A capability is "implemented" only after code exists, builds, and its acceptance test passes on a real target device. Planned interfaces and mock responses must never be presented as working AI functionality.
