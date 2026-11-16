# Random library browsing

Random library order uses one seed for both media types. Image and video list APIs use distinct salts and the same 31-bit rank calculation in `internal/libraryorder`. For `order=random`, each item has a numeric `random_rank` and, when true, `recent`.

Each endpoint accepts `recent_ids`, a comma-separated list of IDs for that media type. It reads at most 200 entries, ignores invalid or duplicate IDs, and orders the full filtered library by:

1. Unseen items before recent items.
2. Random rank, ascending.
3. Media ID, ascending.

Recent IDs do not exclude items. Small libraries still return all visible items, including when every item is recent. Counts and NSFW rules are unchanged; video NSFW rules still include sampled frames. Non-random orders ignore recent IDs.

## Mixed pagination

The browser merges the two ordered lists by recent status, rank, media type, then numeric ID. It does not alternate media types or calculate a separate random hash. For a displayed prefix of N items, the first N items from each media list contain the first N items of the global order. The browser fetches those prefixes, merges them, and selects the requested displayed page. Prefixes longer than the API's 200-item limit use multiple requests.

This keeps load-more prefixes stable for a fixed seed, history snapshot, and library. It retains the existing cost of fetching prefixes again on load-more. Concurrent library changes can still move offset-based pages; this is not a database snapshot.

## Browser history

`localStorage["atelier.library.recent.v1"]` contains at most 200 distinct media keys, oldest first, such as `image:12` and `video:12`. Video history uses video IDs, not preview-image IDs. History stays in the browser; it is not synchronized between devices. Clear this key to reset it. If storage is blocked or corrupt, browsing still works without stored recent history.

A new shuffle or replacement request takes a copy of this history along with its new seed. Retries and load-more keep both unchanged. Recording new displayed pages does not change the active shuffle's snapshot.

History is updated only after a successful library response passes the current-request check and its page is accepted into the displayed grid. Failed, aborted, stale, and fetched-but-not-displayed items are not recorded. Accepted library pages in Newest and Captured order also update history; searches and collections do not.
