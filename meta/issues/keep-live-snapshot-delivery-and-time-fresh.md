# Keep live snapshot delivery and time-based statistics current

## Priority

P2

## Summary

A new WebSocket client's initial snapshot can rebuild the shared cache before the broadcast loop, suppressing delivery to existing clients. Separately, cached statistics do not change when retry/lease deadlines pass without a database write.

## Requirements

- Separate cache generation from the last generation broadcast to each visibility variant.
- Refresh time-dependent statistics at a bounded interval or next deadline, without rebuilding all media lists solely for elapsed time.

## Acceptance Criteria

- An existing client receives a committed update when a second same-visibility client connects before the next tick.
- Retry readiness, expired-lease processing and runnable age agree with fresh stats after deadlines pass without writes.
- Retain snapshot sharing and NSFW separation.

## Notes

`internal/live/http.go:150–155,259–264,291–318`; `internal/stats/http.go:236–263`. Separate temporary overlay tests reproduced both defects. The connection test used clients with the same includeNSFW setting. This is separate from the existing NSFW visibility issue.

Found in [the application quality audit](../../docs/reviews/2026-11-17-app-quality-audit.md).

## Resolution

Broadcast delivery is tracked separately from cache freshness. Time-dependent statistics refresh once per second per visibility variant without rebuilding media lists. Regression and race tests pass.
