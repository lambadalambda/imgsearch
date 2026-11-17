# Reject empty model annotations before replacing metadata

## Priority

P1

## Summary

The shared parser accepts `{}`, `null`, and JSON error objects as successful empty annotations. A reannotation job can then clear useful descriptions and tags and mark the job done.

## Requirements

- Require usable normalized annotation content while keeping the supported legacy description fallback.
- Treat invalid output as a generation failure so retry/error handling can run.
- Preserve existing metadata on rejected output.

## Acceptance Criteria

- Parser tests reject empty and error-shaped JSON and retain valid legacy output.
- Image and video worker tests show that rejected responses do not replace existing annotations or mark the requested replacement successful.

## Notes

`internal/annotation/parse.go:27–48`; `internal/worker/queue.go:1108–1124,1157–1173`. A temporary Go overlay test reproduced all three accepted empty outputs. Image/video metadata replacement paths were reviewed in source; no end-to-end metadata-loss reproduction or production reannotation was performed.

Found in [the application quality audit](../../docs/reviews/2026-11-17-app-quality-audit.md).

## Resolution

Shared and native generation validation reject empty/error-only output. Parser, native retry and worker tests pass, including preservation of image/video metadata, manual edits and replacement state.
