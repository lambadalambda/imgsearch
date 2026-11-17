# Protect sequential worker claims from expiry

## Priority

P2

## Summary

With worker-batch-size greater than one, transcription claims are leased together but processed sequentially. Only the active job renews its lease. A long first job lets waiting claims expire before they run, causing stale completion and extra attempts.

## Requirements

- Claim one job for sequential kinds, or explicitly protect all waiting claims.
- Preserve actual batch embedding and configured concurrent annotation behavior.

## Acceptance Criteria

- With batch size >1 and a first job longer than the lease, later jobs do not start with expired claims or waste attempts.
- Existing real-batch renewal tests continue to pass.

## Notes

`internal/worker/queue.go:318–337,433–448,568–571,1080–1097,1345–1352`; `runner.go:70–82`. A temporary overlay test reproduced stale completion with a 2-second lease and 3.2-second first job. Production lease is 30 seconds; default batch size is 1, so the default setting avoids this defect. No competing-worker scenario was tested.

Found in [the application quality audit](../../docs/reviews/2026-11-17-app-quality-audit.md).

## Resolution

Sequential processing now claims one job at a time. Lease regression and existing batch/concurrency tests pass, including race checks.
