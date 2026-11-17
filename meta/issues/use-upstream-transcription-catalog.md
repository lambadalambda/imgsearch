# Use the upstream transcription model catalog and deploy it

## Summary

Replace the arbitrary transcription-model shortlist with the pinned transcribe.cpp ASR catalog, including Parakeet Unified. Deploy the updated UI/server and CLI to the home instance without changing the selected model or replacing existing transcripts.

## Requirements

- Use upstream records with transcription support; exclude VAD, diarization-only and language-ID-only models.
- Use one catalog for server validation, model downloads and the Settings selector.
- Keep existing model IDs and the Parakeet ONNX default compatible.
- Build the CLI on CT107 and verify it as the service user before cutover.

## Acceptance Criteria

- Tests cover catalog inclusion/exclusion, Parakeet Unified selection and catalog-backed Settings options.
- Go/frontend tests and focused browser checks pass; record any existing broad browser failure.
- Live instance serves the catalog selector and unchanged saved selection, with healthy API and rollback artifacts.

## Implementation and checks

- One embedded projection covers all 74 upstream ASR records and exact Q8_0 downloads; Settings adds the existing ONNX option.
- Catalog/settings regression tests and desktop/mobile Unified save checks pass. Full Go suite, 94 frontend tests, Svelte check, script suite and focused navigation checks pass. Independent review found no blockers.
- Known broad browser smoke timeout in mixed-library results predates this change. Not changed here.
- Upstream audio/output caps and Canary's English default are documented in `docs/video-transcription.md`; chunking and language controls remain follow-up work.

## Deployment

- Deployed `d34e4974502b19bd376e29edf2c87f28d7c1950b` to CT107 as `/opt/imgsearch/releases/d34e497-vulkan`.
- Built the pinned CLI with Vulkan. A real Whisper Tiny/JFK probe as `imgsearch` used the Radeon 780M and produced the expected text. Candidate Go tests, service-user binary and SQLite extension checks passed.
- Added `transcribe-cpp.conf` systemd drop-in with the release CLI, Vulkan backend and persistent writable `/var/lib/imgsearch/models/transcribe.cpp` directory. No existing unit flags or saved settings changed.
- Public Settings shows 75 options and Unified's 731 MB label. API catalog, health, stats and public JS/CSS checks pass; public assets match the local build. Raw saved annotation JSON is unchanged; selected model remains `parakeet-onnx`. ONNX remains unavailable until its runtime is configured or a GGUF model is selected. No model selection or transcript replacement was requested or performed.
- Service active with zero restarts; search embedder still uses Vulkan, 25/25 layers offloaded.
- Rollback: binary `/opt/imgsearch/bin/imgsearch.backup-20261117T054553Z`, previous release `a6122fe-vulkan`, snapshot `/var/lib/imgsearch/data/imgsearch.sqlite.before-d34e497-vulkan-20261117T054553Z`. Remove the new transcription drop-in on rollback and reload systemd. Normal code rollback keeps the live database.
