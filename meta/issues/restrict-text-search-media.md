# Restrict text search by media type

## Summary

Add Images + videos, Images only, and Videos only to text search. Reuse the existing media selector and keep relevance ordering.

## Requirements

- Apply `media=all|images|videos` on the server before the final result limit; default to all and reject invalid values.
- Images-only excludes sampled video frames and transcript matches. Videos-only includes frame and transcript matches, once per video.
- Changing the selector clears stale results and rejects responses from the previous media scope.
- Keep NSFW filtering independent. Keep Sort limited to Library.

## Acceptance Criteria

- API regression covers each selection, default behavior, transcript matches, invalid media, and filtering before the final limit.
- Frontend tests cover the media summary, outgoing request, and replacement scope.
- Frontend build/type check and Go/frontend tests pass.

## Verification

Go tests and all 93 frontend unit tests pass. Frontend type check/build, navigation browser checks, and the new mobile media-switch/late-response regression pass. Independent source review found no issues. The full browser suite still stops at the pre-existing mixed-library timeout in `ui_smoke_test_atelier.mjs`; it occurs before search-filter checks.

## Notes

The selection shares the existing device-local Library media preference. It does not change tag, similar, or image-query search modes. Ranked results remain a capped candidate batch, not an exhaustive count.
