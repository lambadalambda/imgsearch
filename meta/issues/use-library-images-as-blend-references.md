# Use library images as Blend references

## Summary

Blend currently accepts only external files. Let users select images already in the library without downloading or uploading them again.

## Requirements

- Add an "Add to Blend" action to image cards and the image Lightbox.
- Reuse the selected image's embedding for the active model; support library-only and mixed library/file references.
- Keep the combined maximum of eight references and the 64 MiB external-file limit.
- Preserve draft references, steering text and balance when adding an image. Do not search until Search/Apply.
- Keep the draft while the user browses Library to add further references. Give clear feedback for duplicates and limits.
- Respect reference visibility and missing/deleted/not-indexed states; do not silently drop references or fall back to another model.
- Keep existing single-image, Blend, history and temporary-file behavior working.

## Acceptance Criteria

- API tests check stored-vector reuse without image inference, mixed/reference weighting, invalid IDs and unavailable/hidden references.
- Desktop/mobile browser tests cover entry from a card and Lightbox, selecting several images, draft preservation, duplicate/removal and correct submitted IDs.
- Full tests and independent reviews pass. No deployment is included.

## Resolution

Implemented visible Add to Blend buttons on image cards and the same action under Lightbox More. A shared in-memory draft keeps references, steering text and balance while browsing. Library and uploaded references can be mixed; selection does not submit. Browse Library to add more keeps the draft intact. Duplicate and limit feedback are shown without discarding selections.

The API validates reference visibility and reuses active-model vectors. Tests cover mixed equal weighting, no image inference for library references, invalid/duplicate IDs, missing/deleted/hidden references and missing active-model embeddings.

`mise run test:full` passes, including 107 frontend unit tests and library Blend browser checks at 390px and 1280px. Svelte check reports no errors or warnings; search race tests pass. Independent backend and frontend source reviews found no blockers. The existing history regression now explicitly submits the retained draft when selecting query B.

No deployment was performed. Drafts remain in memory only; reload keeps the safe Library fallback.
