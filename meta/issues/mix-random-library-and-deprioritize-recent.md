# Mix random library order and deprioritize recent items

## Summary

Random library browsing alternates images and videos and does not account for items displayed on previous shuffles.

## Requirements

- Merge media with seeded backend ranks and distinct media salts, not fixed alternation.
- Keep a bounded browser history and freeze it for each shuffle, including retries and load-more.
- Put unseen items before recent items without removing items or changing NSFW filtering or totals.

## Acceptance Criteria

- Regression tests cover ranked mixed prefixes, single-media pagination, recent-item fallback, and bounded history.
- Frontend check/build and focused tests pass; report any broad-suite environment blockers.

## Notes

- Keep the current two-list prefix fetch. The first N items of each list contain the first N items of their merged order for a fixed seed and history snapshot.
- Do not commit before the user's independent review.

## Verification

- Focused Go packages, frontend unit tests, frontend check, and asset-validated build pass.
- `mise run test` cannot finish: HTTP-server tests cannot bind local ports in this restricted environment.
- Implementation is not committed; independent review is left to the user.
