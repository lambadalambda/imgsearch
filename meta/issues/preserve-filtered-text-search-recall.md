# Preserve text-search recall under media and tag filters

## Priority

P2

## Summary

Text search fetches at most 200 nearest image-vector candidates from the whole library before applying media/tag filters. A video-heavy candidate window can hide all matching standalone images, or a selective tag can leave an empty result despite indexed matches.

## Requirements

- Apply supported filters during candidate selection, or widen the candidate window when post-filter results are short.
- Keep a bounded-work policy explicit rather than treating a truncated window as proof of no matching media.
- Keep candidate-window calculations in one helper.

## Acceptance Criteria

- A fixture with more than 200 closer frame vectors still returns an eligible standalone image for media=images.
- Selective-tag coverage verifies that eligible candidates outside the first window can be returned.
- Keep NSFW behavior and relevance ordering unchanged.

## Notes

`internal/search/http.go:152–195`. Source-confirmed candidate-window limitation. The live coffee search and Videos only switch worked; this issue concerns candidate recall, not that dropdown or filter predicate.

Found in [the application quality audit](../../docs/reviews/2026-11-17-app-quality-audit.md).
