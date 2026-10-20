# Offer Retry failed in the Upload modal

## Summary

After an upload run, failed rows are retryable only by re-selecting the same
files from disk. A transient failure (network blip, `503`, a batch that timed
out) should be retryable in place, and successful rows must be preserved.

## Requirements

- Add a "Retry failed" action to the upload modal footer once a run finishes
  with `failed > 0`.
- Retrying re-sends only the failed rows (through the same batch planner), keeps
  created/duplicate rows untouched, and updates the summary.
- Do not retry rows that failed with a permanent reason (unsupported media
  format); those should offer removal instead.

## Acceptance Criteria

- [ ] Failed rows can be retried without re-selecting files.
- [ ] Successful rows and their IDs/state survive a retry.
- [ ] Coverage in `frontend/src/lib/uploadQueue.test.ts` (which rows are
      eligible) plus a smoke assertion in `scripts/ui_smoke_test_atelier.mjs`.

## Notes

- Raised by the 2026-09-22 UI/UX audit (UX-09) under issue 063. Issue 063
  closed the client-side accept-filtering half; this is the remaining half.
- `Upload.svelte` keeps per-row state, so eligibility is a filter over
  `rows` by `state === "failed"` plus a per-row permanence flag.
- Re-selecting a failed file from disk already revives its row
  (`uploadQueue.candidateKey` match, "n ready to retry"), so this issue is only
  about the in-place action.

## Related Files

- `frontend/src/components/Upload.svelte`
- `frontend/src/lib/uploadQueue.ts`
- `scripts/ui_smoke_test_atelier.mjs`
