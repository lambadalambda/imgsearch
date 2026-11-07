# Recover uploads from stuck SQLite transactions

## Status

Completed. The service restart is verified; the code fix is local and is not yet deployed.

## Summary

The home instance rejected every 4chan upload with HTTP 400 on 2026-11-07.
The service log reports `begin tx: cannot start a transaction within a transaction`.
The worker also cannot claim jobs on the same pooled connection. The repository
already has transaction recovery for the worker, but uploads use plain `BeginTx`.

## Requirements

- Restart `imgsearch.service` in CT107 as approved and verify one real upload.
- Use the existing bounded SQLite transaction recovery in image and video upload paths.
- Prevent failed upload transaction cleanup from leaving a bad idle connection reusable.
- Preserve committed data, upload deduplication, and normal error reporting.
- Keep the fix focused on uploads and shared transaction helpers as needed.

## Acceptance criteria

- A file-backed, single-connection SQLite regression test reproduces the stuck
  transaction failure before the fix and confirms upload recovery after the fix.
- Image and video upload transaction paths use the recovery behavior.
- Tests cover failed transaction cleanup without hiding the original error.
- Relevant tests, repository checks, and independent review pass.
- The changelog and transaction-recovery documentation describe the change.

## Resolution

Image and video transaction starts use `db.BeginTxRecovering`. Both paths defer
rollback on all exits. A failed commit or rollback discards idle connections;
rollback failures are logged, and `sql.ErrTxDone` does not discard healthy state.
The existing strict-import commit-failure test now uses a file-backed database.

Verification passed:

- `mise run test:full` with locally installed Playwright/Chromium (Go, frontend
  unit tests, script tests, Atelier build validation, and browser smoke tests).
- `mise run check:frontend` (zero errors and warnings).
- `mise exec -- go vet ./...`.
- `mise exec -- go test -race ./internal/upload ./internal/db ./internal/worker`.
- Go formatting and `git diff --check`.
- Independent correctness and architecture review found no blocking issue. Its
  file-cleanup test gap was addressed; the pre-existing early video lookup edge
  case is tracked [separately](recover-video-duplicate-lookup.md).

## Notes

- Related completed issue: [Worker transaction recovery](worker-stuck-transaction-recovery.md).
- Restarted `imgsearch.service` in CT107 on 2026-11-07 at 10:01:08 UTC. The same
  `1793925452376711.jpg` upload then succeeded through the downloader. No new
  transaction errors appeared in the checked post-restart journal.
- The regression tests reproduce the production `BEGIN` failure for image and
  video uploads before the fix. Deferred foreign-key violations force commit
  failures; a manual SQLite rollback forces a cleanup failure. Both failure
  paths discard the connection, and successful/finished transactions retain it.
- Restart recovery and a local code fix are in scope. A new production deployment is
  not required to close this issue unless separately requested.
