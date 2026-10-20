# Allow arbitrary batch sizes and folder uploads in the Upload modal

## Priority

P2

## Status

Completed.

## Summary

The Upload modal capped a selection at 32 files (mirroring the backend's
files-per-request guard) and could only take individual files. Users importing a
photo library want to drop a whole folder and pick hundreds of files without
splitting batches by hand.

## Requirements

- Remove the client-side 32-file ceiling: a selection of any size is accepted
  and the UI uploads it as a series of sequential `/api/upload` requests
  (bounded by files per request and by total request bytes).
- Show batch progress while a multi-request upload runs.
- Accept folders: a "Choose a folder" picker (`webkitdirectory`) and
  folder drag-and-drop (`DataTransferItem.webkitGetAsEntry()` recursive walk).
- Show the relative path for folder-sourced files so
  `trip/day2/img.jpg` is distinguishable from `trip/day3/img.jpg`; send only
  the base name to the backend (originals are stored by content hash).
- Match upload results to rows by submission index per request instead of by
  filename.
- Skip unsupported files (extension/MIME predicate shared by picker, drop and
  folder walk) and report how many were skipped — this closes issue 063.

## Resolution

`frontend/src/lib/uploadQueue.ts` holds the pure parts (accept predicate,
per-file limits, candidate queue with de-duplication, batch planner,
per-request outcome mapping, drag-and-drop entry walk, hidden-path check) with
unit tests in `uploadQueue.test.ts`. `Upload.svelte` renders one row per
candidate (stable per-row ids, matched to results by index within each
request), uploads the queue with `planUploadBatches` (8 files or 4 GiB per
request) through an `AbortController`, and reports "`n` of `m` processed` while
it runs. Closing the dialog or pressing Cancel during a run aborts it, so a
thousand-file import can always be stopped. Re-selecting a file whose row
failed queues it again ("`n` ready to retry") instead of treating it as
already present, and failed rows can be removed. A one-click Retry failed
action is tracked separately as `offer-upload-retry-failed.md`. The Go
handlers are unchanged.

## Acceptance Criteria

- [x] Picking more files than one request can carry sends several requests in
      order and every row ends in a terminal state. The smoke test picks 34
      files and asserts the request sizes `[8,8,8,8,2]`.
- [x] Dropping or picking a folder enqueues its supported media files, with
      relative paths shown and unsupported/hidden files skipped. Covered by
      the folder picker in the smoke test; the drag-and-drop entry walk is
      covered by unit tests (Playwright cannot synthesise a directory drop).
- [x] Unsupported drop files are rejected client-side with a clear message.
- [x] Unit tests cover the accept predicate, per-file limits, candidate keys,
      chunk planning, per-request outcomes, hidden paths and entry traversal;
      the Playwright smoke test covers a multi-request batch, a folder pick,
      revival of a failed row and cancelling a run in flight.
- [x] Backend caps stay unchanged as a safety valve.

## Notes

- Per-request budget: 8 files or 4 GiB, whichever comes first. The backend's
  32-file and 32x video-limit request guards remain the outer boundary.
- Strict near-duplicate replacement (`-dedup-strict-images`) is remapped per
  request only; a superseded row in an earlier request keeps its returned ID.
- Firefox supports `webkitdirectory` and `webkitGetAsEntry()`, so no
  vendor-specific UI branch is needed.
- Rows are matched to results by index within each request, which is exact for
  same-named files from different folders (the old filename FIFO queue was not).
- Review findings addressed before the commit: dropped entries are captured
  synchronously before the first `await` (the drop data store dies with the
  event), generic MIME types (`application/octet-stream` for `.mkv`/`.avif`)
  fall back to the extension like the server's sniffing, `UPLOAD_ACCEPT` lists
  the same extensions the predicate understands, hidden files are skipped on
  every path (picker, drop, walk), `uploading` is cleared in a `finally`,
  backdrop clicks and Escape cannot cancel a run by accident, a cancelled run
  still refreshes the library for the files that landed, and non-file drops are
  ignored. The revival merge keeps its key map in sync so a repeated candidate
  cannot write past the array.

## Related Files

- `frontend/src/components/Upload.svelte`
- `frontend/src/lib/uploadQueue.ts`
- `frontend/src/lib/uploadQueue.test.ts`
- `frontend/src/lib/api.ts`
- `scripts/ui_smoke_test_atelier.mjs`
