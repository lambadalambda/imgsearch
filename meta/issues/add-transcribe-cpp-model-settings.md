# Add transcribe.cpp and transcription model selection

## Summary

Add the upstream transcribe.cpp CLI as an optional local transcription engine. Select the model in Settings while keeping the existing Parakeet ONNX configuration as the default.

## Requirements

- Pin upstream source and provide a reproducible local CLI build task.
- Keep transcribe.cpp in a separate process from llama.cpp to avoid ggml conflicts.
- Decode video audio safely and preserve no-audio/long-audio handling and cancellation.
- Offer a small supported GGUF model list with on-demand downloads and persisted model selection.
- Apply changes to subsequent jobs, not in-flight jobs. Do not replace existing transcripts automatically.
- Keep disabled/unavailable transcription honest in worker scheduling and capability reports.

## Acceptance Criteria

- Adapter tests cover CLI invocation, output handling, errors, and cancellation.
- Settings validation, persistence, UI and runtime model selection have regression tests.
- Build the pinned CLI and transcribe real sample audio with one selected model.
- Go/frontend tests, frontend type check and build pass; document any known broad browser-suite failure.

## Verification

- Built pinned upstream `adfc50210a3f026a655a3e19937d90ef2bf0728c` locally with static native libraries and Metal support.
- Real adapter test extracted and transcribed upstream JFK audio with Whisper Tiny Q8_0 on CPU in 5.39 seconds.
- Go suite, 94 frontend unit tests, frontend type check/build, script tests, duplicates browser checks, settings browser checks and navigation/scope browser checks pass. Focused worker/jobs/live/cmd/transcription race tests also pass.
- Independent source reviews found no remaining blockers after fixing live availability, upload/reconciliation timing, and the kindless retry path.
- The broad browser smoke still stops at the pre-existing mixed-library results timeout, after settings checks pass.
- Not deployed. Other offered models and GPU inference were not exercised with real audio. Release archives and container images do not bundle the optional CLI yet; source setup is documented in `docs/video-transcription.md`.

## Notes

Source: https://github.com/handy-computer/transcribe.cpp (MIT). Use its text output file rather than parsing log output. Build its native dependencies separately from the search embedder.
