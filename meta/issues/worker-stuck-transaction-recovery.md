# Recover the worker from a connection stuck in an aborted SQLite transaction

## Priority

P1

## Status

Completed.

## Summary

On 2026-10-20 the production worker stopped claiming jobs permanently. It logged
`worker process error: begin claim batch tx: cannot start a transaction within a
transaction` once per second for ~16 minutes, `annotate_image` stayed at
`pending=343`, and only a service restart recovered it. Annotations and
embeddings after that point were silently stuck.

## Context

- `internal/app/runtime.go` configures the SQLite pool with `SetMaxOpenConns(1)`,
  so the whole process shares one connection.
- When the driver's `COMMIT` or `ROLLBACK` itself fails (for example
  `cannot rollback - SQL statements in progress`), `database/sql` returns the
  connection to the pool for any error other than `driver.ErrBadConn`, while
  SQLite is still inside the transaction. It believes the transaction ended, so
  nothing ever rolls it back. (A cancelled context does not cause this:
  `sql.Tx` discards the connection in that case.)
- Every later `BEGIN` on that connection then fails with
  `cannot start a transaction within a transaction`, which is what the worker
  kept logging. Nothing recovers because the poison lives in the pooled
  connection, not in the job.

## Requirements

- Detect that state and repair the pool instead of failing forever.
- Do not mask unrelated database errors.
- Keep the change local to the DB/worker layers.

## Acceptance Criteria

- [x] A poisoned connection is detected by its SQLite error text.
- [x] Discarding idle connections restores a working pool.
- [x] The worker's claim path recovers on the first attempt after a poison.
- [x] Unit tests cover detection, recovery and the worker claim path.

## Resolution

`internal/db/tx.go` adds `IsStuckTransaction`, `DiscardIdle` and
`BeginTxRecovering`, which discards idle connections and retries once when the
pool hands back a stuck connection. `internal/worker/queue.go` now uses `beginTx`/`commitTx`
helpers on every transaction path: a failed commit discards the idle connections
so the next transaction starts clean, and a stuck `BEGIN` is healed in place, so
the claim loop recovers on its next tick instead of requiring a restart.

Tests: `internal/db/tx_test.go` (poisoning via `driver.Execer`, detection,
recovery, unrelated errors) and
`TestClaimRecoversFromConnectionStuckInAbortedTransaction` in
`internal/worker/queue_test.go`, which fails with the production message when the
recovery is removed.

- Recovery is logged through `db.RecoverHook` (`internal/app` sets it) and
  `commitTx`, so a healed connection is visible in the journal.
- Statement-level detail: until the next `BEGIN` heals the pool, other
  statements can still run inside the phantom transaction, and discarding the
  connection rolls them back. That window is pre-existing and one claim tick
  long.

## Follow-ups (out of scope here, same latent bug)

- Remaining HTTP handlers (`internal/images`, `internal/videos`,
  `internal/settings`, `internal/jobs`) still call `db.BeginTx` directly, so a
  failed commit there can poison the pool too. Uploads now have
  [separate recovery coverage](recover-uploads-from-stuck-transactions.md).
- The root cause of the interrupted commit was not captured in the log: adding
  the SQLite error to the commit failure message would make a future instance
  diagnosable.

## Related Files

- `internal/db/tx.go`
- `internal/worker/queue.go`
- `internal/app/runtime.go`
