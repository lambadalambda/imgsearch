# 062: Surface Rail Feed Empty and Unplayable States

## Priority

P2

## Status

Open.

## Summary

The Atelier Rail Feed button can silently do nothing when there are no videos, no browser-playable videos, or the random sampling attempts miss playable candidates.

## Context

- `frontend/src/components/Rail.svelte` samples `/api/videos` and tries up to six random offsets.
- If `total <= 0`, no record exists, or no sampled record passes `canPlayMime`, the function returns without user feedback.
- The button does expose a loading/busy state while selecting, but not an empty/error state.
- Decision: the Rail Feed launcher should stay globally random over `/api/videos`, independent of current search/similar context.

## Risks

- Users can click Feed and see no visible result or explanation.
- Libraries with many unplayable videos can make the feature feel broken.
- Support/debugging is harder because no state is surfaced.

## Acceptance Criteria

- [ ] Add smoke or component coverage for zero-video and no-playable-video responses.
- [ ] Surface a user-visible message when Feed cannot start.
- [ ] Consider disabling the Rail Feed button when stats report zero videos.
- [ ] Consider a broader or deterministic fallback scan after random attempts fail.

## UX sweep progress (2026-09-22)

- `6de4a1e` adds tested dismissible feedback for empty/failed Rail launches and explicit loading/unplayable feedback inside Feed. The current launcher no longer filters sampled records by `canPlayMime`; it opens the selected record and reports a media error in context.
- Keep this issue open for the broader launcher/fallback and real-device playback questions, not as a claim that launches still fail silently. UX10's Chromium fixture and optional local MP4 checks do not certify physical-mobile playback.

## Related Files

- `frontend/src/components/Rail.svelte`
- `frontend/src/lib/utils.ts`
- `scripts/ui_smoke_test_atelier.mjs`

## Quality audit 2026-11-17

- Live desktop/mobile Feed observation: several selected videos stayed at readyState=0 with no media error and disabled transport. HEAD on one source returned 200, video/webm, Content-Length 2921915 and Accept-Ranges bytes; this does not prove the media GET delivered bytes. Root cause is unconfirmed.
- Source confirms a recovery gap: `play()` rejection is swallowed (`Feed.svelte:265–273`), and loading without metadata disables Play with no playback Retry (`:68,601–607,905–933`). Keep this as a playback-diagnostics/recovery follow-up, not a claimed codec or resource-loading root cause. Candidate-fetch Retry is a different action.

## Audit fix progress

Playback retry now reloads and calls play even before metadata arrives, and surfaces play failures with stale-session guards. Fixture tests pass. The live readyState=0 root cause and real-device playback remain unverified.
