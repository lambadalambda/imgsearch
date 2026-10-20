# 063: Filter Upload Drop Files Client-Side

## Priority

P3

## Status

Completed.

## Summary

The Upload modal's file picker uses accepted MIME/extensions, but drag-and-drop files bypass that filter and unsupported files can enter the pending list.

## Context

- `frontend/src/lib/api.ts` defined `UPLOAD_ACCEPT`; the accept predicate and
  the accept string now live together in `frontend/src/lib/uploadQueue.ts`.
- `frontend/src/components/Upload.svelte` used to accept every file from
  `DragEvent.dataTransfer` and from folder walks.

## Risks

- Users can queue unsupported files and only learn after a failed upload round-trip.
- Pending rows can imply unsupported files are valid.
- Client/server validation behavior is inconsistent.

## Resolution

`isSupportedMediaFile` in `frontend/src/lib/uploadQueue.ts` is the single
accept predicate for the file picker, the folder picker and folder
drag-and-drop. `Upload.svelte` filters every incoming candidate through it,
counts what it skipped, and reports it in a `data-upload-notice` line above the
queue ("N unsupported files were skipped"). Hidden files and folders
(`.DS_Store`, `.git`, `._IMG.JPG`) are dropped during folder traversal. The
server still validates every file and remains authoritative.

## Acceptance Criteria

- [x] Add smoke or unit coverage for dropping an unsupported file. Covered by
      `frontend/src/lib/uploadQueue.test.ts` and by the folder case in
      `scripts/ui_smoke_test_atelier.mjs` (a `notes.txt` inside the dropped
      folder is skipped and reported).
- [x] Filter dropped and picked files through a shared accept predicate.
- [x] Show a clear rejected-file message without adding unsupported files to pending rows.
- [x] Keep server-side validation authoritative.

## Related Files

- `frontend/src/components/Upload.svelte`
- `frontend/src/lib/uploadQueue.ts`
- `frontend/src/lib/uploadQueue.test.ts`
- `scripts/ui_smoke_test_atelier.mjs`

## UI/UX audit 2026-09-22

Browser file-input automation supplied a .txt file alongside a valid WebM. Both entered the pending queue. The server then rejected the .txt and accepted the video, with clear per-file outcomes. This bypassed the native chooser's accept filter; it is not proof the normal chooser lists unsupported files.

Additional recommendation: Offer Retry failed for transient failures and a correction/remove action for unsupported formats; preserve successful rows. The retry half is tracked as [Offer Retry failed in the Upload modal](offer-upload-retry-failed.md); unsupported formats no longer enter the queue, so the correction half is moot.

See [HTML report, UX-09](../../docs/reviews/2026-09-22-atelier-ux-audit.html#UX-09).
