# Reject non-positive media item IDs

## Priority

P2

## Summary

The common ID parser accepts zero and negative values. In videos.GetItem, zero disables the ID predicate, so GET /api/videos/0 returns an unrelated real video.

## Requirements

- Require positive IDs in the shared item/action parser.
- Guard exported single-video lookup independently from list-query sentinel behavior.

## Acceptance Criteria

- Item/action routes reject zero and negative IDs consistently.
- videos.GetItem(0) cannot return a real item; valid item lookups remain unchanged.

## Notes

`internal/httputil/path.go:12–17`; `internal/videos/http.go:78–85,223,302–309`. Live read-only GET /api/videos/0 returned HTTP 200 with a real video-shaped response.

Found in [the application quality audit](../../docs/reviews/2026-11-17-app-quality-audit.md).

## Resolution

The shared parser and exported video lookup reject non-positive IDs. Parser and image/video route tests pass.
