# Keep result pagination and history consistent

## Priority

P2

## Summary

Three result-state defects remain: deleting a displayed item does not invalidate its pagination offset; mixed Date taken pages use string-key ties while the API uses numeric IDs; browser Back cannot restore an image search even when its file still exists in memory.

## Requirements

- Use one result invalidation path after deletion, including totals, offsets and collection state.
- Align mixed-list ordering with the API, including numeric ID ties and fallback timestamps.
- Restore in-session image-search history when its query file exists, while retaining the deliberate reload fallback.

## Acceptance Criteria

- Delete from a 48-item page, then Load more: no item is skipped and totals are current.
- Equal-timestamp IDs across digit boundaries keep stable prefixes and produce no missing/repeated pages.
- Image search → tag → Back restores image results; a full reload still falls back safely.

## Notes

`frontend/src/lib/mediaActions.ts:91–99`; `App.svelte:224–320`; `lib/library.ts:23–32`; `lib/stores.ts:43–47,96–110`; `lib/urlState.ts:24–25`. A direct probe using the current merge helper repeated IDs 55/54/53/100 and missed 9/8/7/6 from the first 96 equal-timestamp records. Other scenarios are source-confirmed, not exercised through live deletion/upload.

Found in [the application quality audit](../../docs/reviews/2026-11-17-app-quality-audit.md).

## Resolution

Deletion resets and reloads the active result scope and collections. Backend timestamp/ID order matches mixed merges. Unit, API and browser tests cover pagination boundaries and retained/replaced image-query history.
