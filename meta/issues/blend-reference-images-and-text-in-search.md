# Blend reference images and text in search

## Summary

Combine several reference images and optional text into one search vector. Keep existing single-image and text search working.

## Requirements

- Accept one to eight query images, with a 64 MiB combined upload limit.
- Normalize image embeddings, average them with equal weights, normalize the image group, then blend it with normalized text using a user-selected text weight from 0 to 1.
- Ignore text weight when no text is supplied. Preserve existing single-image callers and do not persist query images.
- Provide multi-file pick/drop/paste, reference previews/removal, steering text and an Images/Text balance slider. Apply edits through an explicit search action.
- Preserve cancellation, late-response protection, result refresh and safe in-session history/reload behavior.
- No negative references, match-any mode, per-image weights or deployment in this change.

## Acceptance Criteria

- API tests verify multi-image blend direction, text balance endpoints, rejected invalid input and temporary-file cleanup without library writes.
- Browser tests cover selection, reference removal, steering text/balance submission and mobile layout.
- Existing single-image/history, frontend and backend tests pass.

## Resolution

Implemented repeated-image multipart queries, normalized equal-weight image blending and optional weighted text. The search bar supports picker/drop/paste, reference previews/removal, draft edits and explicit Search/Apply. Initial single-image selection keeps its immediate search behavior. The native range control has a label and a text description of its value, following the forms/accessibility guides.

Go tests, 100 frontend unit tests, script tests, Svelte check and search race tests pass. The complete browser suite passed on rerun, including Blend multipart, limits, draft/apply, history, late-response and mobile checks. The first run encountered the existing intermittent masonry-rank assertion; no rank behavior or assertion was changed. Independent backend and frontend source reviews found no remaining blockers.

No production deployment or model-backed relevance calibration was performed. The default 50/50 balance is marked as an approximation in code and documented. Query images do not create library records.
