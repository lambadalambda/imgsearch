# Recover the video duplicate lookup before returning a result

## Summary

The video upload path checks for an existing hash before starting its recovering
transaction. If SQLite has an unfinished transaction containing an uncommitted
matching video row, this query can report a duplicate that disappears when the
connection is later discarded. Its files or jobs can also be missing.

This is a pre-existing edge case found during review of upload transaction recovery.
It is separate from the image upload failure reported on the home instance.

## Requirements

- Recover the connection before trusting the video duplicate lookup.
- Preserve the fast path for committed duplicates without resampling video frames.
- Close any lookup transaction before frame sampling starts.
- Keep normal deduplication and concurrent duplicate upload handling unchanged.

## Acceptance criteria

- A file-backed, single-connection test with an uncommitted matching video row
  does not return a false duplicate.
- A committed duplicate still returns its existing ID without sampling.
- Upload and duplicate handling tests pass.

## Notes

- Source: `internal/upload/service.go`, the initial lookup in `storeVideo`.
- Found in independent review of
  [upload transaction recovery](recover-uploads-from-stuck-transactions.md).
- Not implemented as part of the reported HTTP 400 fix; needs separate approval.
