- [ ] [Add mobile adaptive similar-video feed mode](issues/add-mobile-adaptive-similar-video-feed-mode.md)
- [ ] [Add session-local vector feedback to Feed recommendations](issues/add-session-local-vector-feedback-to-feed-recommendations.md)
- [ ] [Add real ingestion benchmark harness](issues/069-add-real-ingestion-benchmark-harness.md)
- [ ] [Benchmark and tune annotator image resolution](issues/070-benchmark-annotator-resolution.md)
- [ ] [Benchmark projector quantization for ingestion](issues/071-benchmark-projector-quantization.md)
- [ ] [Accelerate rich annotation decode without shrinking output](issues/072-accelerate-rich-annotation-decode.md)
- [ ] [Reduce video annotation work without losing useful summaries](issues/073-reduce-video-annotation-work.md)

## UI/UX review 2026-06-10

- [ ] [Normalize near-duplicate annotation tags](issues/092-normalize-near-duplicate-tags.md)

## Migrated from `docs/issues.md` (priority P0 to P3)

- [ ] [Batched embedding inference via multi-sequence llama.cpp](issues/014-batched-embedding-inference.md)
- [ ] [Narrow native runtime locks around preprocessing](issues/040-narrow-native-runtime-locks.md)
- [ ] [Harden sqlite-vector quantized search under mixed models](issues/050-sqlite-vector-quantized-mixed-models.md)
- [ ] [Surface Rail Feed empty and unplayable states](issues/062-surface-rail-feed-empty-unplayable-states.md)
- [ ] [Optimize tag cloud handling](issues/066-optimize-tag-cloud-handling.md)
- [ ] [Extract repeated native task commands from `mise.toml`](issues/049-extract-native-task-command-scripts.md)
- [ ] [Ignore Feed touch gestures from chrome controls](issues/064-ignore-feed-touch-gestures-from-chrome.md)

## Upload

- [ ] [Recover the video duplicate lookup before returning a result](issues/recover-video-duplicate-lookup.md)
- [ ] [Offer Retry failed in the Upload modal](issues/offer-upload-retry-failed.md)

## Review 2026-09-21

- [ ] [Gate rolling release publication on verification](issues/gate-rolling-release-publication-on-verification.md)
- [ ] [Investigate Atelier visual search-rank smoke failure](issues/investigate-atelier-visual-search-rank-smoke-failure.md)
- [ ] [Bound collection video hydration work](issues/bound-collection-video-hydration-work.md)
- [ ] [Avoid duplicate shared-frame annotation across video jobs](issues/avoid-duplicate-shared-frame-annotation.md)
- [ ] [Expand strict import deduplication integration coverage](issues/expand-strict-import-deduplication-integration-coverage.md)

## UI/UX audit 2026-09-22

## Annotation settings

- [ ] [Clarify token-draft validation for remote annotation probes](issues/clarify-token-draft-validation-for-probes.md)
- [ ] [Align native annotation output capacity with configurable token budgets](issues/align-native-annotation-output-capacity.md)
- [ ] [Decide explicit null semantics for annotation token settings](issues/define-null-annotation-budget-semantics.md)

- [ ] [Measure collection summary queries at representative scale](issues/measure-collection-summary-queries.md)

- [ ] [Keep NSFW-hidden views current during concurrent metadata updates](issues/keep-nsfw-hidden-during-live-updates.md)
- [ ] [Announce confirmation consequences when dialogs open](issues/announce-confirmation-consequences.md)

- [ ] [Scope Lightbox action feedback to the current item](issues/scope-lightbox-feedback-to-current-item.md)

## Embedding model evaluation

- [ ] [Watch Ovis-Embedding-Omni-3B for audio embeddings](issues/watch-ovis-omni-audio-embeddings.md)
- [ ] [Investigate mtmd vision embedding gap against transformers](issues/investigate-mtmd-vision-reference-gap.md)

## Application quality audit 2026-11-17

- [ ] [Make media deletion safe across UI and storage](issues/make-media-deletion-safe-across-ui-and-storage.md)
- [ ] [Reject empty model annotations before replacing metadata](issues/reject-empty-model-annotations.md)
- [ ] [Keep result pagination and history consistent](issues/keep-result-pagination-and-history-consistent.md)
- [ ] [Preserve text-search recall under media and tag filters](issues/preserve-filtered-text-search-recall.md)
- [ ] [Protect sequential worker claims from expiry](issues/protect-sequential-worker-claims-from-expiry.md)
- [ ] [Keep live snapshot delivery and time-based statistics current](issues/keep-live-snapshot-delivery-and-time-fresh.md)
- [ ] [Reject non-positive media item IDs](issues/reject-nonpositive-media-item-ids.md)
- [ ] [Isolate Upload folder reads by modal session](issues/isolate-upload-folder-walks-by-modal-session.md)
- [ ] [Align browser smoke fixtures with random-library ordering](issues/align-browser-smoke-fixtures-with-random-library-order.md)
- [ ] [Make release checksum files portable](issues/make-release-checksums-portable.md)
