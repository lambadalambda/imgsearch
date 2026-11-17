# Make media deletion safe across UI and storage

## Priority

P1

## Summary

The Lightbox Delete confirmation does not own a fixed target. Arrow keys can move to another item while the confirmation stays open, and confirmation deletes the current pin. Separately, image/video deletion commits the row removal before unlinking digest-based paths. A concurrent re-upload can reuse that path before the old delete removes it.

## Requirements

- Capture the confirmation target and stop Lightbox navigation while a confirmation is open.
- Serialize storage removal against same-content imports, or retain unreferenced files until safe cleanup. Do not use an unprotected reference-check-then-remove sequence.
- Preserve existing collection/derived-frame protections.

## Acceptance Criteria

- Arrow keys cannot change a pending deletion target; cancel and close clear pending confirmation.
- A controlled concurrent delete/re-upload leaves every successful upload readable.
- Tests cover both image and video storage paths.

## Notes

`frontend/src/components/Lightbox.svelte:137–162,430–435`; `ConfirmDialog.svelte:17–22`; `internal/images/http.go:518–528`; `internal/videos/http.go:613–624`; `internal/upload/service.go:397–406,531–540`. UI target change reproduced live without confirming deletion. Storage race is source-confirmed, not run against production.

Found in [the application quality audit](../../docs/reviews/2026-11-17-app-quality-audit.md).

## Resolution

Delete now captures its target in a native modal. Image/video deletion retains originals, frames and thumbnails, so no deletion can unlink a concurrent publication. Retention and re-upload tests pass; browser tests cover keys, cancel and focus restoration. Files remain on disk with no automatic reclamation.
