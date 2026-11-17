# Application quality audit — 2026-11-17

Reviewed revision: `a08e69850a4f0c53673aebba94949566664a13fd`.

16 findings: 3 P1, 12 P2, 1 P3. Ten new follow-up work packages are in `meta/issues.md`; existing Feed and Settings issues contain the related findings. The audit is complete, not the fixes.

P1 means a risk of deleting the wrong content or losing stored data. P2 means incorrect results, broken recovery or verification. P3 means misleading feedback. Conditions and verification limits matter: not every finding occurs with default settings.

## Coverage and checks

- Five read-only reviews covered frontend state/navigation, components, HTTP/storage, jobs/models/live state, and build/release tooling. A further verification pass tested the worker/live findings.
- Live read-only checks covered Library, coffee text search and Videos only, Collections browsing, Settings, Statistics, Duplicates, Upload opening/cancellation, Lightbox and Feed entry. Desktop: 1440×1000; mobile: 390×844. The delete-confirmation reproduction used a 1280×577 viewport after a browser-tool restart.
- No live delete, collection-membership change, import, settings save, retry or reannotation was submitted. A Delete confirmation was opened and cancelled. Production media was not copied into this report.
- Go suite, 94 frontend tests, Svelte check and script tests passed. The broad browser suite passed Settings checks, then failed at the mixed-library assertion; see finding 14. Later broad-suite checks did not run.
- Temporary probes confirmed empty annotation acceptance, unstable mixed-list prefixes, both live-cache defects, waiting transcription lease expiry and nonportable checksums. Live `GET /api/videos/0` returned HTTP 200 with a real video response.
- Private screenshots are local under `/tmp/imgsearch-audit/screenshots/`. They contain production media/configuration and are not committed. They show desktop/mobile Library, Lightbox, Feed, Collections, Settings, Upload, Duplicates and Statistics. Delete target comparison: `delete-before-arrow.png` and `delete-after-arrow.png`.
- Browser recording and image-file selection hit a CDP tool failure. No working repro video was captured. Image-search Back and folder-drop races were reviewed in source, not fully reproduced live. This was not a formal accessibility or load test.

## First fixes

Fix deletion targeting and annotation validation first. Address the delete/import storage race before concurrent cleanup and imports. Repair the smoke fixture so later browser checks run. Then fix ordering/invalidation, live-state delivery and Feed terminal playback. These can be small independent changes; a general rewrite is not needed.

## P1 findings

### 1. Delete confirmation follows the current item instead of owning its target

**Confirmed live without deleting.** Open item A, More → Delete, then press ArrowRight. The underlying Lightbox changes to B and the confirmation's filename changes too. Pressing ArrowLeft changes it back. The delete callback reads the current pin.

This can delete an item other than the one for which the user opened confirmation. Capture the target when opening the dialog and block underlying navigation while it is open. Cancel/close must clear that target. Stopping only Escape propagation is insufficient.

Source: `frontend/src/components/Lightbox.svelte:137–162,430–435`; `frontend/src/components/ConfirmDialog.svelte:17–22`.

Work: [Media deletion safety](../../meta/issues/make-media-deletion-safe-across-ui-and-storage.md).

### 2. Valid JSON can be an empty annotation that erases existing metadata

**Parser acceptance reproduced by a temporary Go overlay test; replacement path verified in source.** `Parse` accepts `{}`, `null`, and `{"error":"model unavailable"}` with no error and no annotation text. The worker stores those empty fields and marks the requested replacement complete. A syntactically valid provider failure can therefore replace useful descriptions/tags.

Reject responses without usable normalized annotation content. Keep the legacy `description` fallback. Verify that image/video replacement failures preserve old metadata and reach normal retry handling.

Source: `internal/annotation/parse.go:27–48`; `internal/worker/queue.go:1108–1124,1157–1173`.

Work: [Annotation validation](../../meta/issues/reject-empty-model-annotations.md).

### 3. Delete can unlink the file of a successful concurrent re-upload

**Source-confirmed race; not tested against live storage.** Delete commits removal of a row, then unlinks its digest-based file. An upload of the same bytes can insert a new row and move its file to the same path in that interval. The original delete can then remove the new upload's file. The database connection is released before unlinking, so a single-connection pool does not prevent this.

Protect file lifecycle operations against same-content imports, or retain files until safe cleanup. A reference check followed by an unprotected remove has the same race. File retention has a storage-cost trade-off; it is a safety option, not a complete cleanup design.

Source: `internal/images/http.go:518–528`; `internal/videos/http.go:613–624`; `internal/upload/service.go:397–406,531–540`.

Work: [Media deletion safety](../../meta/issues/make-media-deletion-safe-across-ui-and-storage.md).

## P2 findings

### 4. Deleting a displayed result leaves its pagination offset stale

**Source-confirmed.** In Images only / Recently added, load 48 items and delete one. Local pins shrink, but the next request still starts at offset 48. The server rows have shifted, so an item is skipped. The displayed total also stays stale. Tag/text scopes have the same invalidation gap.

Use one active-result invalidation path after a successful deletion. Reset/refetch offsets and totals while retaining collection invalidation.

Source: `frontend/src/lib/mediaActions.ts:91–99`; `frontend/src/App.svelte:92–105,224–320`.

Work: [Result consistency](../../meta/issues/keep-result-pagination-and-history-consistent.md).

### 5. Mixed Date taken pages can skip items with equal timestamps

**Reproduced using the current merge helper.** The backend breaks equal capture-time ties by numeric ID; the frontend compares string keys. Thus `image:99` sorts before `image:100`. Larger fetched prefixes are sorted again, so their old page boundaries are not stable.

A probe with IDs 100 down to 1 and one capture timestamp loaded two 48-item pages. The second page repeated IDs 55, 54, 53 and 100; IDs 9, 8, 7 and 6 were absent from the first 96. Append deduplication hides repeats but cannot recover missing items. This probe used image prefixes in the mixed-list merge path.

Align API and frontend ordering, including numeric ties and timestamp fallbacks. Add prefix-stability tests; do not patch this with more deduplication.

Source: `frontend/src/lib/library.ts:23–32`; `frontend/src/App.svelte:290–306`; `internal/images/http.go:81–84`; `internal/videos/http.go:120`.

Work: [Result consistency](../../meta/issues/keep-result-pagination-and-history-consistent.md).

### 6. Media/tag filters can hide valid text-search matches outside the candidate window

**Source-confirmed limitation.** Search fetches at most 200 nearest frame/image vectors before media and tag filtering. More than 200 closer video-frame hits can leave Images only empty even when an indexed standalone image matches. A selective tag can have the same effect.

Filter during candidate retrieval where possible, or widen the window when post-filter results are short. If work remains capped, distinguish that limit from proof of no eligible matches. The visible "Top results returned (not exhaustive)" note does not recover omitted matches.

Source: `internal/search/http.go:152–195`.

Work: [Filtered search recall](../../meta/issues/preserve-filtered-text-search-recall.md).

### 7. Feed's end overlay covers the last video before it finishes

**Source-confirmed.** An empty lookahead sets `exhausted`; reaching the last queued item then shows the full-screen end overlay and hides playback controls. It does not wait for that video's `ended` event. With no candidates, this can cover the seed video.

Separate candidate exhaustion from playback completion. Keep playback and Previous available until natural end or an explicit Next beyond the final item.

Source: `frontend/src/components/Feed.svelte:470–473,867,1019–1040`.

Work: added to [existing Feed work](../../meta/issues/add-mobile-adaptive-similar-video-feed-mode.md).

### 8. Waiting sequential transcription claims can expire before execution

**Reproduced with a shortened lease.** Batch claims receive their leases together, but sequential processing renews only the current job. With batch size above one, an earlier long transcription can consume a waiting job's lease. Its eventual completion is rejected as stale, wasting work and attempts.

The verification used a 2-second lease and a 3.2-second first job. Production uses a 30-second lease; the default batch size is 1 and avoids this defect. No competing-worker case was tested.

Claim one job for sequential kinds, or protect all waiting claims. Preserve true embedding batching and concurrent annotations.

Source: `internal/worker/queue.go:318–337,433–448,568–571,1080–1097,1345–1352`; `internal/worker/runner.go:70–82`.

Work: [Sequential claim safety](../../meta/issues/protect-sequential-worker-claims-from-expiry.md).

### 9. A new WebSocket client can suppress delivery to existing clients

**Reproduced by an overlay test with same-visibility clients.** After a database write, client B's initial snapshot rebuilds the shared cache before the broadcast tick. The broadcast loop sees a cache hit rather than a fresh rebuild and sends nothing to client A. Without another change, A can remain stale.

Track last-broadcast generation separately from cache freshness. A snapshot served to one client must not count as delivery to all subscribers.

Source: `internal/live/http.go:150–155,259–264,291–310`.

Work: [Live snapshot correctness](../../meta/issues/keep-live-snapshot-delivery-and-time-fresh.md).

### 10. Live queue statistics freeze across time-only state changes

**Reproduced by a separate overlay test.** Cache invalidation uses database writes and capability changes. Retry readiness, expired-lease processing and runnable age also depend on time. With no worker/write, direct stats can advance while WebSocket stats retain old values.

Refresh the time-dependent statistics at a bounded interval or the next deadline. Do not rebuild media lists only to update elapsed-time fields. Raw leased-row count is not itself time-dependent.

Source: `internal/live/http.go:296–318`; `internal/stats/http.go:236–263`.

Work: [Live snapshot correctness](../../meta/issues/keep-live-snapshot-delivery-and-time-fresh.md).

### 11. `/api/videos/0` returns a real video

**Confirmed live by a read-only request.** The common parser accepts zero. Single-video lookup passes zero to a query in which it means "no ID restriction", returning a real item instead of rejecting the ID or reporting not found. Negative IDs are also accepted by the parser, but do not produce that unrestricted-query behavior.

Require positive IDs in the shared item/action parser and independently guard the exported single-item lookup.

Source: `internal/httputil/path.go:12–17`; `internal/videos/http.go:78–85,223,302–309`.

Work: [Positive ID validation](../../meta/issues/reject-nonpositive-media-item-ids.md).

### 12. Browser Back loses an in-session image search

**Source-confirmed; live file-picker verification was blocked by the browser tool.** Image search → tag → Back uses the initial-load URL parser, which deliberately drops `byimage`. The query file can still be in memory, yet the UI returns to Library while the URL remains `?view=byimage`.

Restore the image-search mode on in-session history navigation if its query file exists. Keep the safe Library fallback after a full reload.

Source: `frontend/src/lib/stores.ts:43–47,96–110`; `frontend/src/lib/urlState.ts:24–25`.

Work: [Result consistency](../../meta/issues/keep-result-pagination-and-history-consistent.md).

### 13. Closing Upload does not cancel a pending dropped-folder read

**Source-confirmed asynchronous race.** A folder walk can finish after Upload clears/closes, then add its files into the closed or newly opened modal session. Closing appears to cancel the selection, but old files can return.

Capture a modal-session generation before the walk and reject old results. Show a folder-reading state. Verify with a deliberately delayed folder-entry fixture; do not depend on a large real directory to trigger timing.

Source: `frontend/src/components/Upload.svelte:52–62,184–200`; `frontend/src/lib/uploadQueue.ts:177–215`.

Work: [Upload session isolation](../../meta/issues/isolate-upload-folder-walks-by-modal-session.md).

### 14. The broad smoke fixture no longer follows the random-order contract

**Reproduced suite failure, with a confirmed fixture cause.** The stub returns 144 images and 6 videos without random ranks. All ranks become zero; images sort before videos. The first merged page therefore contains 48 images. The assertion waits for a video that this fixture cannot put on that page.

Give stub APIs backend-style ranks/order and a mixed first-page dataset. Do not force alternation in the app or increase the timeout. This failure is distinct from the already tracked visual-search/masonry rank assertion.

Source: `scripts/ui_smoke_test_atelier.mjs:63–108,484–510,1143–1151`; `frontend/src/lib/library.ts:42–46`; `frontend/src/App.svelte:290–306`.

Work: [Browser fixture repair](../../meta/issues/align-browser-smoke-fixtures-with-random-library-order.md).

### 15. Release checksums refer to the build runner's absolute path

**Reproduced with a relocated sample artifact using the script's checksum command.** The `.sha256` line names the archive under the build directory. Verification from a normal download directory fails when that original path is unavailable.

Generate checksums from the output directory with only the archive basename. Test verification after moving the archive and checksum elsewhere.

Source: `scripts/package_release.sh:354–357`.

Work: [Portable release checksums](../../meta/issues/make-release-checksums-portable.md).

## P3 finding

### 16. Settings keeps model suggestions from the previous server

**Source-confirmed.** Fetch models from server A, then edit Base URL to B. The datalist, model count and model-list error still describe A. `onEdit` clears connection/save feedback but not that list.

Key suggestions and errors by URL/key identity and ignore stale responses. Do not clear suggestions simply because the selected model changes. This extends the existing stale remote-probe work rather than creating a duplicate issue.

Source: `frontend/src/components/SettingsPane.svelte:47–59,88–103,250–313`.

Work: added to [existing probe validation/feedback issue](../../meta/issues/clarify-token-draft-validation-for-probes.md).

## UI/UX observations and useful refactoring

These are recommendations, not additional confirmed bugs:

- **Keep the current visual direction.** Settings, Statistics and Duplicates had no measured horizontal overflow. Navigation labels, explicit match-score wording and separate media/frame health counts are useful; no full visual redesign is needed.
- **Make the 75-model selector easier to scan.** Group by family and show language support for the selected model. Keep all models available; do not reintroduce an arbitrary shortlist. Input-length/source-language limits should be visible near the selection, not only in a repository path in help text.
- **Reduce health-page repetition.** Each processing card repeats the same completion explanation. Keep one shared explanation and retain card-specific counts, configuration and recovery actions. This is a compact copy/component improvement, not a new health framework.
- **Share result invalidation, not every API call.** Delete, collection mutation and live refresh should use a clear result-scope invalidation helper. This directly addresses finding 4 and is more useful than cosmetic wrapper removal.
- **Use an explicit ordering contract.** Numeric ID ties and timestamp fallback rules should agree across API prefixes and frontend merges. Test the contract on each side; do not add a cross-language generation system just for comparison functions.
- **Separate snapshot caching from subscriber delivery.** A cache-rebuilt boolean currently has two meanings. Generation/delivery state and a small time-aware stats refresh address the two live defects without a server rewrite.
- **Existing DRY work remains useful:** [extract repeated native task commands](../../meta/issues/049-extract-native-task-command-scripts.md). Repeated long `mise.toml` command strings are a better cleanup target than splitting small catalog adapters or parsers into more layers.

## Observations that need more evidence

- **Feed playback recovery:** Several live Feed items stayed at readyState 0 with no media error and disabled Play. HEAD succeeded for one source, but that does not establish whether the media GET delivered bytes. No codec/loading root cause is claimed. Source shows swallowed `play()` failures and no playback Retry while metadata is absent. Diagnostics/recovery notes were added to [existing Feed playback work](../../meta/issues/062-surface-rail-feed-empty-unplayable-states.md).
- **Collection checkbox interaction:** Cancelling native click activation while membership updates asynchronously is worth a delayed-response browser regression. No live membership was changed, so this is not counted as a confirmed defect.
- **macOS packaging signatures:** Source review raised missing re-signing after Mach-O path edits. A local arm64 executable remained valid under `codesign --verify --strict` after the same type of `install_name_tool` edit. This was not confirmed and is not a P1 finding. An extracted-release startup/signature check is a test improvement to consider, not an assigned fix or a confirmed packaging defect.

## Verification artifacts

Temporary, local-only files:

- Empty-annotation red test and output: `/tmp/imgsearch-audit/probes/parse_test.go`, `overlay.json`, `parse-result.txt`.
- Live/worker overlay reproductions: `/tmp/live-worker-audit/overlay.json`, `live_test.go`, `worker_test.go`. Run `go test -overlay /tmp/live-worker-audit/overlay.json ./internal/live ./internal/worker -run '^TestAudit' -count=1 -v`.
- Relocated checksum failure: `/tmp/imgsearch-audit/probes/checksum-result.txt`.
- Browser captures: `/tmp/imgsearch-audit/screenshots/`. No usable recording was produced.

No application behavior was changed or deployed as part of this audit. Follow-up issues remain open.

## Implementation follow-up

The fixes cover all 16 findings. Deletion retains files rather than attempting unsafe reclamation; the confirmation explains this cost. Result invalidation, ordering, subscriber delivery and native task commands use shared paths rather than a general rewrite. The transcription selector keeps every pinned model and adds family, language and length guidance. Health shows the common completion explanation once.

The delayed CollectionPicker checks did not reproduce the suspected checkbox defect, so its behavior is unchanged. Feed has explicit playback retry and error feedback, but the live readyState=0 root cause is still unknown. No macOS signing change was made: the audit did not confirm a defect. No production deployment or live-data mutation was part of this implementation.

The linked issue resolutions name the regression coverage. Broader Feed adaptation, physical-device playback and token-budget probe semantics remain in their existing open issues.

Final verification: `mise run test:full` passed (Go, 97 frontend unit tests, script tests, built-asset validation and the complete browser suite, including 10 Feed recovery checks). `mise run check:frontend` reported no errors or warnings. Race tests passed for annotation, IDs, images, videos, search, live, stats and worker packages. Independent source reviews covered the backend, frontend, final Feed session guards and native command extraction. Real-device playback and model-backed startup/benchmarks were not run.
