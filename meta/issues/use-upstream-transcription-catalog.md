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
