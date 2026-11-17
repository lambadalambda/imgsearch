# Align browser smoke fixtures with random-library ordering

## Priority

P2

## Summary

The broad smoke API returns no random_rank values. The current merge therefore ties all ranks and orders images before videos; the first 48 records contain no videos. The test nevertheless waits for both media types and times out.

## Requirements

- Make the mock image/video APIs return ranks and ordering that follow the backend contract.
- Use fixture ranks that exercise a genuinely mixed first page.
- Do not increase the timeout or restore forced alternation in application code.

## Acceptance Criteria

- The mixed-library assertion passes with representative fixture ranks.
- Random/shuffle/recent-history tests follow the request seed and recent_ids contract as applicable.
- Run the full browser suite beyond this assertion and record any later independent failure.

## Notes

`scripts/ui_smoke_test_atelier.mjs:63–108,484–510,1143–1151`; `frontend/src/lib/library.ts:42–46`; `App.svelte:290–306`. Reproduced broad-suite timeout at line 1143. Distinct from the existing visual-search-rank/masonry issue.

Found in [the application quality audit](../../docs/reviews/2026-11-17-app-quality-audit.md).

## Resolution

Fixtures follow seeded random ranks and recent-history ordering, apply server-side deletion, and honor pagination. Named-item checks use stable scopes; navigation still checks the first-result boundary unconditionally. The complete integrated browser suite passes beyond the original mixed-page failure.
