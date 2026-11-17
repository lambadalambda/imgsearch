# Isolate Upload folder reads by modal session

## Priority

P2

## Summary

Closing Upload clears rows but does not invalidate an asynchronous dropped-folder walk. The late result adds files to the closed modal or a newly opened session.

## Requirements

- Ignore folder-walk results from a previous modal session.
- Give feedback while a folder is being read; closing must remain safe.

## Acceptance Criteria

- A delayed folder read followed by close/reopen cannot restore old files or append them to a new selection.
- Normal folder drops and partial unreadable-entry handling still work.

## Notes

`frontend/src/components/Upload.svelte:52–62,184–200`; `lib/uploadQueue.ts:177–215`. Source-confirmed asynchronous race; a delayed-entry fixture is still needed. No files were imported to production.

Found in [the application quality audit](../../docs/reviews/2026-11-17-app-quality-audit.md).

## Resolution

Folder walks capture the modal generation; old results are ignored. Reading feedback blocks submission until the active walk completes. Delayed folder browser tests pass.
