# Add Avoid and video-frame references to Blend

## Summary

Users need to steer image searches away from unwanted results, and use video results as visual references. Keep the current Blend draft and explicit Apply behavior.

## Requirements

- Add positive and Avoid actions on image/video results and in the Lightbox. Videos use their displayed/matched or preview frame, with a visible explanation.
- Give each reference a Use/Avoid role, including uploaded files. Keep references, text and balance when adding an unwanted result.
- Reuse active-model library frame/image vectors; do not include transcripts or process whole clips.
- Normalize the current positive image/text query, then subtract 0.5 times the normalized mean of Avoid vectors and normalize again. Mark the uncalibrated strength as APPROXIMATION in code.
- One to eight image references in total, including both roles; 64 MiB combined uploaded bytes. Require a positive image reference or steering text. Do not accept an all-negative query without text.
- Exclude explicitly avoided library images/videos from results, in addition to vector steering. No guaranteed semantic exclusion of other similar content.
- Keep visibility/model checks, cleanup, duplicate/role-conflict handling, safe history and late-response guards.

## Acceptance Criteria

- Test vector direction, equal negative-group weight, mixed uploads/IDs, cancellation/zero vectors, validation and exact avoided-item exclusion, including video frames.
- Desktop/mobile tests cover positive video selection, Avoid from a result while retaining the search basis, role changes, text-only basis, removal, history and multipart submission.
- Full suites and independent review pass. No deployment is part of this change.

## Completion

- Added Use/Avoid roles, video-frame references, exact library-media exclusion and search-basis retention. Videos without indexed frames are rejected without changing references.
- Added API, store and desktop/mobile browser regression tests.
- Verified with `mise run test:full`, `mise run check:frontend` and `go test -race ./internal/search`. Independent backend and frontend reviews found no remaining blockers.
- Avoid strength remains an uncalibrated approximation. No deployment was made.
