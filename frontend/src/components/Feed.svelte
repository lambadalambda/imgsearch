<script lang="ts">
  import { fallbackURL, tryMP4 } from "../lib/playback";
  import { untrack } from "svelte";
  import { closeFeed, feedSeed, includeNSFW, collectionPickerTarget, openCollectionPicker } from "../lib/stores";
  import {
    ApiError,
    searchSimilarVideos,
    type SimilarVideoOptions,
  } from "../lib/api";
  import { pinFromSearchResult } from "../lib/utils";
  import type { Pin } from "../lib/types";
  import {
    FEED_BATCH_SIZE,
    FEED_FETCH_AHEAD_THRESHOLD,
    FEED_INITIAL_LIMIT,
    FEED_VECTOR_FEEDBACK_MAX_IDS,
    applyFeedFeedback,
    classifyFeedFeedback,
    decayFeedTagScores,
    feedPreferenceTags,
    type FeedClass,
    type FeedMetrics,
  } from "../lib/feed";
  import { focusTrap } from "../lib/focus";
  import Icon from "./Icon.svelte";

  /**
   * Similar-video Feed overlay.
   *
   * Behaviour follows the original Feed design (see meta/issues/add-mobile-adaptive-
   * similar-video-feed-mode.md and meta/issues/add-dynamic-adaptive-
   * batching-to-similar-video-feed.md):
   *
   *   - Three persistent <video> elements; CSS slot positions (-100%, 0,
   *     +100% translateY) place them as prev / current / next. We never
   *     re-parent DOM nodes — instead we rotate which queue index is
   *     "assigned" to each element, which preserves the playing buffer
   *     for whichever element is becoming the new current.
   *   - Initial fetch: seed + FEED_INITIAL_LIMIT candidates.
   *   - Refill: when fewer than FEED_FETCH_AHEAD_THRESHOLD items remain
   *     ahead of current, kick a single in-flight lookahead of
   *     FEED_BATCH_SIZE items, seeded off queue[0] (not current — the
   *     legacy uses the original seed so the session has a stable centre).
   *   - Per-tag preference scores decay 0.9 each fetch and clamp to the
   *     legacy bounds; prefer/avoid CSV is sent on every batch.
   *   - Vector feedback keeps only recent frame IDs in memory and sends them
   *     with later batch requests; all local feedback state is wiped on close.
   */

  // Tunables ----------------------------------------------------------------
  const SWIPE_DISTANCE_THRESHOLD_PX = 72;
  const SWIPE_DISTANCE_THRESHOLD_VH = 0.16;
  const SWIPE_VELOCITY_THRESHOLD = 0.65; // px/ms
  const TAP_DEAD_ZONE_PX = 8;

  // Reactive state ----------------------------------------------------------
  let queue = $state<Pin[]>([]);
  let currentIndex = $state(0);
  let muted = $state(true);
  let exhausted = $state(false); // no more candidates, not playback completion
  let feedComplete = $state(false);
  let fetchError = $state<string | null>(null);
  let loading = $state(false); // initial open
  let loadingMore = $state(false);
  let progress = $state(0); // 0..1 for the active video
  let playing = $state(false); // whether the active video is playing
  let currentTimeS = $state(0); // elapsed seconds of the active video
  let playbackError = $state(false);
  let playFailed = $state(false);
  let playAttempt = 0;
  let durationS = $state(0); // duration seconds of the active video (0 = unknown)
  const transportReady = $derived(durationS > 0 && !playbackError && !playFailed);
  let dragOffsetPx = $state(0); // mid-drag visual offset on track

  // The three persistent video element refs.
  const videoEls: Array<HTMLVideoElement | undefined> = [
    undefined,
    undefined,
    undefined,
  ];
  /** assigned[slotIdx] = queueIndex shown by videoEls[slotIdx]. -1 = unused. */
  let assigned = $state<[number, number, number]>([0, 1, -1]);

  // Per-session bookkeeping -------------------------------------------------
  const seenVideoIDs = new Set<number>();
  const rejectedVideoIDs = new Set<number>(); // unplayable / failed candidates
  const tagScores = new Map<string, number>();
  let positiveFeedbackImageIDs: number[] = [];
  let softNegativeFeedbackImageIDs: number[] = [];

  let candidateRequestToken = 0;
  let lookaheadPromise: Promise<void> | null = null;

  // Per-item playback metrics, recorded once per advance.
  let feedbackRecordedIndex = -1;
  let itemStartedAt = 0;
  let watchStartedAt = 0;
  let accumulatedWatchMs = 0;
  let playbackStarted = false;

  // Touch tracking ----------------------------------------------------------
  let trackEl: HTMLDivElement | undefined = $state();
  let touchActive = false;
  let touchStartY = 0;
  let touchStartX = 0;
  let touchStartTime = 0;
  let dragging = $state(false);
  let suppressClickUntil = 0;

  // Derivations -------------------------------------------------------------
  const currentItem = $derived(queue[currentIndex]);
  const remainingAhead = $derived(queue.length - currentIndex - 1);
  const seedItem = $derived(queue[0]);
  const isOpen = $derived($feedSeed !== null);
  // A nested picker pauses playback without changing the Feed position. Only
  // resume the same item if it was actually playing when the picker opened.
  let resumeAfterPicker: Pin | null = null;
  let session = 0;
  $effect(() => {
    const picker = $collectionPickerTarget;
    untrack(() => {
      if (picker) {
        resumeAfterPicker = isOpen && activeVideo() && !activeVideo()!.paused ? currentItem : null;
        if (isOpen) pauseAll();
      } else {
        const resume = resumeAfterPicker;
        resumeAfterPicker = null;
        if (resume && isOpen && currentItem === resume) void playCurrent();
      }
    });
  });

  // ------------------------------------------------------------------------
  // Open / close lifecycle.
  // ------------------------------------------------------------------------

  $effect(() => {
    const seed = $feedSeed;
    if (!seed) return;
    if (queue.length === 0) {
      void start(seed);
    }
  });

  $effect(() => {
    if (isOpen) {
      document.body.classList.add("modal-open");
    } else {
      document.body.classList.remove("modal-open");
    }
    return () => document.body.classList.remove("modal-open");
  });

  async function start(seed: Pin): Promise<void> {
    const requestedSession = ++session;
    candidateRequestToken += 1;
    queue = [seed];
    currentIndex = 0;
    assigned = [0, -1, -1];
    seenVideoIDs.clear();
    rejectedVideoIDs.clear();
    tagScores.clear();
    positiveFeedbackImageIDs = [];
    softNegativeFeedbackImageIDs = [];
    if (seed.videoId) seenVideoIDs.add(seed.videoId);
    feedbackRecordedIndex = -1;
    progress = 0;
    exhausted = false;
    feedComplete = false;
    fetchError = null;
    loading = true;
    startItemTimers(0);
    try {
      await fetchNextBatch(FEED_INITIAL_LIMIT);
    } finally {
      if (session === requestedSession) loading = false;
    }
    if (session !== requestedSession) return;
    syncAssignments();
    void playCurrent();
  }

  function close(): void {
    session += 1;
    candidateRequestToken += 1;
    lookaheadPromise = null;
    closeFeed();
    // Wipe local state so reopen starts fresh.
    queue = [];
    currentIndex = 0;
    assigned = [0, -1, -1];
    seenVideoIDs.clear();
    rejectedVideoIDs.clear();
    tagScores.clear();
    positiveFeedbackImageIDs = [];
    softNegativeFeedbackImageIDs = [];
    feedbackRecordedIndex = -1;
    accumulatedWatchMs = 0;
    progress = 0;
    exhausted = false;
    feedComplete = false;
    fetchError = null;
    loading = false;
    loadingMore = false;
    dragOffsetPx = 0;
    playing = false;
    pauseAll();
  }

  // ------------------------------------------------------------------------
  // Slot assignment. We map queue[currentIndex-1 / currentIndex / +1] onto
  // the three video element slots. Whichever element was at "next" before
  // an advance keeps its src and continues playing as it rotates into the
  // "current" CSS slot — that's the preservation-of-playback trick.
  // ------------------------------------------------------------------------

  function syncAssignments(): void {
    const want: number[] = [];
    if (currentIndex - 1 >= 0) want.push(currentIndex - 1);
    want.push(currentIndex);
    if (currentIndex + 1 < queue.length) want.push(currentIndex + 1);
    const next: [number, number, number] = [...assigned];
    // Slots already showing a wanted index keep it.
    const usedSlots = new Set<number>();
    const satisfied = new Set<number>();
    for (let s = 0; s < 3; s += 1) {
      if (want.includes(next[s]) && !satisfied.has(next[s])) {
        usedSlots.add(s);
        satisfied.add(next[s]);
      } else {
        next[s] = -1;
      }
    }
    // Any wanted index that isn't satisfied gets the first free slot.
    for (const idx of want) {
      if (satisfied.has(idx)) continue;
      for (let s = 0; s < 3; s += 1) {
        if (!usedSlots.has(s)) {
          next[s] = idx;
          usedSlots.add(s);
          satisfied.add(idx);
          break;
        }
      }
    }
    assigned = next;
  }

  function slotKindOf(slotIdx: 0 | 1 | 2): "prev" | "current" | "next" | "off" {
    const idx = assigned[slotIdx];
    if (idx === -1) return "off";
    if (idx === currentIndex) return "current";
    if (idx === currentIndex - 1) return "prev";
    if (idx === currentIndex + 1) return "next";
    return "off";
  }

  function slotTransform(slotIdx: 0 | 1 | 2): string {
    const kind = slotKindOf(slotIdx);
    if (kind === "prev") return "translateY(-100%)";
    if (kind === "current") return "translateY(0)";
    if (kind === "next") return "translateY(100%)";
    return "translateY(300%)"; // park off-screen
  }

  function activeVideo(): HTMLVideoElement | undefined {
    for (let s = 0; s < 3; s += 1) {
      if (assigned[s] === currentIndex) return videoEls[s];
    }
    return undefined;
  }

  async function playCurrent(): Promise<void> {
    const el = activeVideo();
    if (!el || $collectionPickerTarget) return;
    const attempt = ++playAttempt;
    const requestedSession = session;
    const requestedItem = currentItem;
    const isCurrent = () => attempt === playAttempt
      && session === requestedSession
      && currentItem === requestedItem
      && activeVideo() === el;
    el.muted = muted;
    try {
      await el.play();
      if (isCurrent()) playFailed = false;
    } catch {
      // A rejection does not identify a codec or network failure.
      if (isCurrent()) playFailed = true;
    }
  }

  function retryPlayback(): void {
    const el = activeVideo();
    if (!el || $collectionPickerTarget || feedComplete) return;
    if (currentItem?.videoId) rejectedVideoIDs.delete(currentItem.videoId);
    playbackError = false;
    playFailed = false;
    durationS = 0;
    currentTimeS = 0;
    progress = 0;
    el.load();
    void playCurrent();
  }

  function pauseAll(): void {
    for (const el of videoEls) {
      try {
        el?.pause();
      } catch {
        /* ignore */
      }
    }
  }

  // ------------------------------------------------------------------------
  // Navigation: next / prev.
  // ------------------------------------------------------------------------

  async function advance(action: "next" | "ended"): Promise<void> {
    if (loading || feedComplete || $collectionPickerTarget) return;
    if (currentIndex >= queue.length - 1) {
      const requestedSession = session;
      const requestedItem = currentItem;
      const requestedIndex = currentIndex;
      recordFeedbackForCurrent(action);
      // We're at the tail — try to refill before bailing so a single tap
      // on the Next button feels responsive even when the lookahead has
      // not started yet. Feedback is recorded first so the refill can use
      // the item the user just watched or skipped.
      await ensureLookahead();
      // A picker, retreat, or close/reopen may have happened during the fetch.
      // Never apply this old Next intent to another target or beneath a picker.
      if ($collectionPickerTarget || !isOpen || session !== requestedSession || currentItem !== requestedItem || currentIndex !== requestedIndex) return;
      if (currentIndex >= queue.length - 1) {
        if (exhausted) {
          feedComplete = true;
          pauseAll();
        }
        return;
      }
    } else {
      recordFeedbackForCurrent(action);
    }
    currentIndex += 1;
    syncAssignments();
    progress = 0;
    startItemTimers(currentIndex);
    void playCurrent();
    void ensureLookahead();
  }

  function retreat(): void {
    if (loading || currentIndex <= 0) return;
    recordFeedbackForCurrent("prev");
    currentIndex -= 1;
    syncAssignments();
    progress = 0;
    startItemTimers(currentIndex);
    void playCurrent();
  }

  function startItemTimers(idx: number): void {
    feedComplete = false;
    playFailed = false;
    playAttempt += 1;
    itemStartedAt = performance.now();
    watchStartedAt = 0;
    accumulatedWatchMs = 0;
    playbackStarted = false;
    playing = false;
    currentTimeS = 0;
    durationS = 0;
    playbackError = false;
    if (idx > feedbackRecordedIndex) feedbackRecordedIndex = idx - 1;
  }

  function recordFeedbackForCurrent(action: FeedMetrics["action"]): void {
    if (feedbackRecordedIndex >= currentIndex) return;
    const item = queue[currentIndex];
    if (!item) return;
    const el = activeVideo();
    let completionRatio = 0;
    if (el && el.duration > 0) {
      completionRatio = Math.min(1, Math.max(0, el.currentTime / el.duration));
    }
    const watchMs = accumulatedWatchMs + accumulateSinceWatch();
    const dwellMs = performance.now() - itemStartedAt;
    const metrics: FeedMetrics = {
      playbackStarted,
      action,
      watchMs,
      dwellMs,
      completionRatio,
    };
    const { klass } = classifyFeedFeedback(metrics);
    applyFeedFeedback(tagScores, item.tags ?? [], klass);
    recordVectorFeedback(item, klass);
    if (klass !== "neutral") rerankFutureItems(currentIndex);
    feedbackRecordedIndex = currentIndex;
  }

  function rerankFutureItems(sourceIndex: number): void {
    if (tagScores.size === 0) return;
    const start = sourceIndex + 2;
    if (start >= queue.length) return;
    const ranked = queue.slice(start)
      .map((item, order) => ({ item, order, score: feedItemPreferenceRankScore(item, order) }))
      .sort((left, right) => (right.score - left.score) || (left.order - right.order));
    queue = [...queue.slice(0, start), ...ranked.map((entry) => entry.item)];
  }

  function feedItemPreferenceRankScore(item: Pin, order: number): number {
    const visualScore = Number.isFinite(item.distance) ? -item.distance! : -order;
    const affinityNudge = Math.max(-0.08, Math.min(0.08, feedItemAffinity(item) * 0.02));
    return visualScore + affinityNudge;
  }

  function feedItemAffinity(item: Pin): number {
    return (item.tags ?? []).reduce((score, tag) => {
      return score + (tagScores.get(tag.toLowerCase()) ?? 0);
    }, 0);
  }

  function recordVectorFeedback(item: Pin, klass: FeedClass): void {
    const imageID = item.imageId;
    if (!imageID || imageID <= 0) return;
    if (klass === "positive") {
      positiveFeedbackImageIDs = appendRecentFeedbackID(positiveFeedbackImageIDs, imageID);
      softNegativeFeedbackImageIDs = softNegativeFeedbackImageIDs.filter((id) => id !== imageID);
      return;
    }
    if (klass === "soft-negative") {
      softNegativeFeedbackImageIDs = appendRecentFeedbackID(softNegativeFeedbackImageIDs, imageID);
      positiveFeedbackImageIDs = positiveFeedbackImageIDs.filter((id) => id !== imageID);
    }
  }

  function appendRecentFeedbackID(ids: number[], imageID: number): number[] {
    const next = ids.filter((id) => id !== imageID);
    next.push(imageID);
    return next.slice(-FEED_VECTOR_FEEDBACK_MAX_IDS);
  }

  function accumulateSinceWatch(): number {
    if (watchStartedAt === 0) return 0;
    const slice = performance.now() - watchStartedAt;
    watchStartedAt = performance.now();
    return slice;
  }

  // ------------------------------------------------------------------------
  // Lookahead loop.
  // ------------------------------------------------------------------------

  async function ensureLookahead(): Promise<void> {
    if (exhausted) return;
    // Join an in-flight fetch so a tail "Next" waits for it and advances.
    if (lookaheadPromise) return lookaheadPromise;
    if (remainingAhead > FEED_FETCH_AHEAD_THRESHOLD) return;
    const requestedSession = session;
    loadingMore = true;
    const request = fetchNextBatch(FEED_BATCH_SIZE);
    lookaheadPromise = request;
    try {
      await request;
    } finally {
      if (session === requestedSession && lookaheadPromise === request) {
        loadingMore = false;
        lookaheadPromise = null;
        syncAssignments();
      }
    }
  }

  async function fetchNextBatch(limit: number): Promise<void> {
    const seed = queue[0];
    if (!seed?.videoId) return;
    decayFeedTagScores(tagScores);
    const { prefer, avoid } = feedPreferenceTags(tagScores);
    const seenIds = collectSeenIds();
    const opts: SimilarVideoOptions = {
      videoId: seed.videoId,
      seedImageId: seed.imageId,
      limit,
      seenIds,
      preferTags: prefer,
      avoidTags: avoid,
      positiveImageIds: positiveFeedbackImageIDs,
      softNegativeImageIds: softNegativeFeedbackImageIDs,
      includeNSFW: $includeNSFW,
    };
    const token = ++candidateRequestToken;
    fetchError = null;
    let response;
    try {
      response = await searchSimilarVideos(opts);
    } catch (err) {
      if (token !== candidateRequestToken) return;
      fetchError = err instanceof ApiError && err.message
        ? err.message
        : "Could not load more videos.";
      return;
    }
    if (token !== candidateRequestToken) return;
    const incoming = (response.results ?? [])
      .map(pinFromSearchResult)
      .filter((p) => p.mediaType === "video" && p.videoId !== undefined);
    if (incoming.length === 0) {
      // No more candidates. The current video can still play to its end.
      exhausted = true;
      return;
    }
    let appended = 0;
    for (const candidate of incoming) {
      const vid = candidate.videoId!;
      if (seenVideoIDs.has(vid) || rejectedVideoIDs.has(vid)) continue;
      seenVideoIDs.add(vid);
      queue = [...queue, candidate];
      appended += 1;
    }
    if (appended === 0) {
      // Whole batch was filtered (already seen). Don't end the session — the
      // next fetch with the updated `seen` list will pull fresh candidates.
      return;
    }
  }

  async function retryFetchError(): Promise<void> {
    if (loading || loadingMore) return;
    await ensureLookahead();
  }

  function collectSeenIds(): number[] {
    const ids: number[] = [];
    for (const item of queue) {
      if (item.videoId !== undefined) ids.push(item.videoId);
    }
    for (const id of seenVideoIDs) ids.push(id);
    for (const id of rejectedVideoIDs) ids.push(id);
    // Dedupe — server caps at 1000 anyway.
    return Array.from(new Set(ids));
  }

  // ------------------------------------------------------------------------
  // Per-element event handlers — only the active <video> drives progress.
  // ------------------------------------------------------------------------

  // Metadata, not an optimistic play event, makes transport controls usable.
  // Read again when a buffered slot becomes current (its metadata event may
  // have fired while it was still the next/previous slot).
  function refreshPlaybackState(): void {
    const el = activeVideo();
    const src = el?.getAttribute("src");
    const matches = currentItem && (src === currentItem.mediaUrl || src === fallbackURL(currentItem.mediaUrl, 4));
    playbackError = !!currentItem?.videoId && rejectedVideoIDs.has(currentItem.videoId);
    if (matches && el?.error) playbackError = true;
    durationS = matches && el && Number.isFinite(el.duration) && el.duration > 0 ? el.duration : 0;
    currentTimeS = matches && el ? el.currentTime : 0;
    progress = durationS > 0 ? Math.min(1, Math.max(0, currentTimeS / durationS)) : 0;
  }

  function onMetadata(slotIdx: 0 | 1 | 2): void {
    if (slotKindOf(slotIdx) === "current") refreshPlaybackState();
  }

  function onTimeUpdate(slotIdx: 0 | 1 | 2): void {
    if (slotKindOf(slotIdx) !== "current") return;
    const el = videoEls[slotIdx];
    if (!el || !transportReady) return;
    progress = Math.min(1, Math.max(0, el.currentTime / el.duration));
    currentTimeS = el.currentTime;
    durationS = Number.isFinite(el.duration) ? el.duration : 0;
  }

  function onPlay(slotIdx: 0 | 1 | 2): void {
    if (slotKindOf(slotIdx) !== "current") return;
    if ($collectionPickerTarget) { videoEls[slotIdx]?.pause(); return; }
    playbackStarted = true;
    playing = true;
    if (watchStartedAt === 0) watchStartedAt = performance.now();
  }

  function onPause(slotIdx: 0 | 1 | 2): void {
    if (slotKindOf(slotIdx) !== "current") return;
    playing = false;
    if (watchStartedAt > 0) {
      accumulatedWatchMs += performance.now() - watchStartedAt;
      watchStartedAt = 0;
    }
  }

  function onEnded(slotIdx: 0 | 1 | 2): void {
    if (slotKindOf(slotIdx) !== "current") return;
    void advance("ended");
  }

  function onError(slotIdx: 0 | 1 | 2): void {
    const idx = assigned[slotIdx];
    const item = queue[idx];
    const el = videoEls[slotIdx];
    if (el && tryMP4(el)) {
      if (slotKindOf(slotIdx) === "current") {
        playFailed = false;
        playbackError = false;
        void playCurrent();
      }
      return;
    }
    if (item?.videoId !== undefined) rejectedVideoIDs.add(item.videoId);
    if (slotKindOf(slotIdx) === "current") playbackError = true;
    // Don't auto-advance — let the user decide. Future batches exclude this
    // video via collectSeenIds, and the next-button stays available.
  }

  // ------------------------------------------------------------------------
  // Touch / keyboard / button input.
  // ------------------------------------------------------------------------

  function onKey(event: KeyboardEvent): void {
    if (!isOpen || $collectionPickerTarget) return;
    if (event.key === "Escape") {
      event.preventDefault();
      close();
      return;
    }
    if (event.key === "ArrowDown" || event.key === "PageDown") {
      event.preventDefault();
      void advance("next");
      return;
    }
    if (event.key === "ArrowUp" || event.key === "PageUp") {
      event.preventDefault();
      retreat();
      return;
    }
    if (event.key === "ArrowLeft" || event.key === "ArrowRight") {
      event.preventDefault();
      seekBySeconds(event.key === "ArrowLeft" ? -5 : 5);
      return;
    }
    if (event.key === " " || event.key === "k") {
      const target = event.target as HTMLElement | null;
      if (target && (target.tagName === "BUTTON" || target.tagName === "INPUT")) return;
      event.preventDefault();
      togglePlay();
    }
  }

  function togglePlay(): void {
    if (!transportReady || feedComplete) return;
    const el = activeVideo();
    if (!el) return;
    if (el.paused) void playCurrent();
    else el.pause();
  }

  // ------------------------------------------------------------------------
  // Seeking.
  // ------------------------------------------------------------------------

  let scrubberEl: HTMLDivElement | undefined = $state();
  let scrubbing = false;

  function fmtTime(seconds: number): string {
    const t = Math.max(0, Math.floor(seconds));
    return `${Math.floor(t / 60)}:${String(t % 60).padStart(2, "0")}`;
  }

  function seekToRatio(ratio: number): void {
    if (!transportReady) return;
    const el = activeVideo();
    if (!el) return;
    const duration = el.duration;
    if (!Number.isFinite(duration) || duration <= 0) return;
    const clamped = Math.min(1, Math.max(0, ratio));
    el.currentTime = clamped * duration;
    progress = clamped;
    currentTimeS = el.currentTime;
    durationS = duration;
  }

  function seekToClientX(clientX: number): void {
    if (!scrubberEl) return;
    const rect = scrubberEl.getBoundingClientRect();
    if (rect.width <= 0) return;
    seekToRatio((clientX - rect.left) / rect.width);
  }

  function seekBySeconds(delta: number): void {
    const el = activeVideo();
    if (!el || !Number.isFinite(el.duration) || el.duration <= 0) return;
    seekToRatio((el.currentTime + delta) / el.duration);
  }

  function onScrubPointerDown(event: PointerEvent): void {
    event.stopPropagation();
    scrubbing = true;
    scrubberEl?.setPointerCapture(event.pointerId);
    seekToClientX(event.clientX);
  }

  function onScrubPointerMove(event: PointerEvent): void {
    if (!scrubbing) return;
    event.stopPropagation();
    seekToClientX(event.clientX);
  }

  function onScrubPointerUp(event: PointerEvent): void {
    if (!scrubbing) return;
    event.stopPropagation();
    scrubbing = false;
    scrubberEl?.releasePointerCapture(event.pointerId);
  }

  function toggleMute(): void {
    muted = !muted;
    for (const el of videoEls) {
      if (el) el.muted = muted;
    }
  }

  function onTouchStart(event: TouchEvent): void {
    touchActive = false;
    dragging = false;
    dragOffsetPx = 0;
    const target = event.target as Element | null;
    if (event.touches.length !== 1 || target?.closest("[data-feed-chrome], button, input, [role='slider']")) return;
    touchActive = true;
    const t = event.touches[0];
    touchStartY = t.clientY;
    touchStartX = t.clientX;
    touchStartTime = performance.now();
    dragging = false;
  }

  function onTouchMove(event: TouchEvent): void {
    if (!touchActive || event.touches.length !== 1) return;
    const t = event.touches[0];
    const dy = t.clientY - touchStartY;
    const dx = t.clientX - touchStartX;
    if (!dragging) {
      if (Math.abs(dy) < TAP_DEAD_ZONE_PX || Math.abs(dy) < Math.abs(dx) * 1.15) {
        return;
      }
      dragging = true;
    }
    event.preventDefault();
    const vh = window.innerHeight || 1;
    let clamped = Math.max(-vh, Math.min(vh, dy));
    // Rubber-band when no neighbour exists.
    const slotKindForDir = dy < 0 ? "next" : "prev";
    const hasNeighbour = anySlotIs(slotKindForDir);
    if (!hasNeighbour) clamped = clamped * 0.28;
    dragOffsetPx = clamped;
  }

  function anySlotIs(kind: "prev" | "next"): boolean {
    for (let s = 0; s < 3; s += 1) {
      if (slotKindOf(s as 0 | 1 | 2) === kind) return true;
    }
    return false;
  }

  function cancelTouch(): void {
    touchActive = false;
    dragging = false;
    dragOffsetPx = 0;
  }

  function onTouchEnd(event: TouchEvent): void {
    const wasActive = touchActive;
    touchActive = false;
    if (!wasActive || !dragging) {
      dragOffsetPx = 0;
      return;
    }
    const dy = (event.changedTouches[0]?.clientY ?? touchStartY) - touchStartY;
    const elapsed = Math.max(1, performance.now() - touchStartTime);
    const velocity = dy / elapsed; // px/ms
    const vh = window.innerHeight || 1;
    const distanceThreshold = Math.max(
      SWIPE_DISTANCE_THRESHOLD_PX,
      vh * SWIPE_DISTANCE_THRESHOLD_VH,
    );
    const goNext =
      dy < -distanceThreshold || velocity < -SWIPE_VELOCITY_THRESHOLD;
    const goPrev =
      dy > distanceThreshold || velocity > SWIPE_VELOCITY_THRESHOLD;
    dragging = false;
    dragOffsetPx = 0;
    suppressClickUntil = performance.now() + 350;
    if (goNext) void advance("next");
    else if (goPrev) retreat();
    event.preventDefault();
  }

  function onCanvasClick(event: MouseEvent): void {
    if (performance.now() < suppressClickUntil) return;
    // Tap toggles play/pause when the click landed on the video canvas
    // (not on overlay chrome).
    const target = event.target as HTMLElement | null;
    if (target && target.closest("[data-feed-chrome], button, input, [role='slider']")) return;
    togglePlay();
  }

  // Reactive: keep all slot videos' muted state in sync.
  $effect(() => {
    for (const el of videoEls) {
      if (el) el.muted = muted;
    }
  });

  // Reactive: when assignments change, ensure non-current videos are paused
  // (mobile autoplay rules let them keep buffering paused).
  $effect(() => {
    void assigned;
    void currentItem;
    untrack(refreshPlaybackState);
    for (let s = 0; s < 3; s += 1) {
      const el = videoEls[s];
      if (!el) continue;
      const kind = slotKindOf(s as 0 | 1 | 2);
      if (kind !== "current") {
        try {
          el.pause();
        } catch {
          /* ignore */
        }
      }
    }
  });
</script>

<svelte:window onkeydown={onKey} />

{#if isOpen}
  <!-- svelte-ignore a11y_click_events_have_key_events -->
  <!-- svelte-ignore a11y_no_static_element_interactions -->
  <div
    inert={$collectionPickerTarget !== null}
    data-feed-overlay
    role="dialog"
    aria-modal="true"
    aria-label="Similar videos"
    tabindex="-1"
    data-feed-current-index={currentIndex}
    data-feed-queue-size={queue.length}
    data-feed-exhausted={exhausted ? "true" : undefined}
    use:focusTrap={{ initial: "[data-feed-title]" }}
    class="fixed inset-0 z-[1400] bg-black text-[#fffdf9] [touch-action:none] [overscroll-behavior:contain] flex flex-col"
    ontouchstart={onTouchStart}
    ontouchmove={onTouchMove}
    ontouchend={onTouchEnd}
    ontouchcancel={cancelTouch}
    onclick={onCanvasClick}
  >
    <div
      class="relative flex-1 overflow-hidden"
      bind:this={trackEl}
    >
      {#each [0, 1, 2] as slotIdx (slotIdx)}
        {@const idx = assigned[slotIdx]}
        {@const item = queue[idx]}
        {@const kind = slotKindOf(slotIdx as 0 | 1 | 2)}
        <div
          class="absolute inset-0 grid place-items-center bg-black transition-transform duration-300 ease-soft will-change-transform"
          style:transform={`${slotTransform(slotIdx as 0 | 1 | 2)} translateY(${dragOffsetPx}px)`}
          style:transition={dragging ? "none" : undefined}
          data-feed-slot={kind}
        >
          {#if item}
            <!-- User-uploaded media has no captions track; suppress nag -->
            <!-- svelte-ignore a11y_media_has_caption -->
            <video
              bind:this={videoEls[slotIdx]}
              data-feed-video={kind}
              data-feed-current={kind === "current" ? "true" : undefined}
              src={item.mediaUrl}
              poster={item.thumbUrl}
              muted={muted}
              playsinline
              preload={kind === "current" ? "auto" : "metadata"}
              autoplay={kind === "current"}
              class="block max-w-full max-h-full w-auto h-auto object-contain"
              onloadedmetadata={() => onMetadata(slotIdx as 0 | 1 | 2)}
              ondurationchange={() => onMetadata(slotIdx as 0 | 1 | 2)}
              ontimeupdate={() => onTimeUpdate(slotIdx as 0 | 1 | 2)}
              onplaying={() => onPlay(slotIdx as 0 | 1 | 2)}
              onpause={() => onPause(slotIdx as 0 | 1 | 2)}
              onwaiting={() => onPause(slotIdx as 0 | 1 | 2)}
              onended={() => onEnded(slotIdx as 0 | 1 | 2)}
              onerror={() => onError(slotIdx as 0 | 1 | 2)}
            ></video>
          {/if}
        </div>
      {/each}

      <!-- Top bar: title + close. -->
      <div
        data-feed-chrome
        class="absolute top-0 inset-x-0 px-4 pt-[max(12px,env(safe-area-inset-top))] pb-3 flex items-start gap-3 bg-gradient-to-b from-black/60 to-transparent pointer-events-none"
      >
        <div class="flex-1 min-w-0 pointer-events-auto">
          <p class="m-0 text-[12px] uppercase tracking-[0.08em] text-white/60">
            Similar videos
          </p>
          <h2 data-feed-title tabindex="-1" class="m-0 mt-0.5 text-[15px] font-semibold leading-snug break-words outline-none">
            {currentItem?.title ?? seedItem?.title ?? ""}
          </h2>
        </div>
        <!-- Keep Save above the terminal/error overlay without changing the other Feed controls. -->
        <button type="button" data-feed-save aria-label="Save to collection" class="relative z-10 shrink-0 pointer-events-auto px-3 min-h-11 bg-white/15 rounded-full text-[13px] font-medium cursor-pointer" onclick={(event) => { event.stopPropagation(); if (currentItem) openCollectionPicker(currentItem); }}>Save</button>
        <button
          type="button"
          data-feed-close
          aria-label="Close feed"
          onclick={(e) => {
            e.stopPropagation();
            close();
          }}
          class="relative z-10 shrink-0 pointer-events-auto grid place-items-center w-11 h-11 rounded-full bg-black/55 hover:bg-black/75 border-0 cursor-pointer text-[#fffdf9]"
        >
          <Icon name="close" class="w-4 h-4" />
        </button>
      </div>

      <!-- Bottom bar: progress + controls -->
      <div
        data-feed-chrome
        style:display={(fetchError !== null && currentIndex >= queue.length - 1) || feedComplete ? "none" : undefined}
        class="absolute bottom-0 inset-x-0 px-4 pt-3 pb-[max(16px,env(safe-area-inset-bottom))] flex flex-col gap-3 bg-gradient-to-t from-black/70 to-transparent pointer-events-none"
      >
        {#if transportReady}
        <div class="flex items-center gap-3 pointer-events-auto">
          <!-- svelte-ignore a11y_no_static_element_interactions -->
          <div
            bind:this={scrubberEl}
            data-feed-scrubber
            role="slider"
            aria-label="Seek"
            aria-valuemin="0"
            aria-valuemax="100"
            aria-valuenow={Math.round(progress * 100)}
            tabindex="-1"
            class="relative flex-1 h-[18px] flex items-center cursor-pointer touch-none"
            onpointerdown={onScrubPointerDown}
            onpointermove={onScrubPointerMove}
            onpointerup={onScrubPointerUp}
            onpointercancel={onScrubPointerUp}
            ontouchstart={(e) => e.stopPropagation()}
            ontouchmove={(e) => e.stopPropagation()}
            ontouchend={(e) => e.stopPropagation()}
            onclick={(e) => e.stopPropagation()}
          >
            <div class="w-full h-[3px] rounded-full overflow-hidden bg-white/25">
              <span
                data-feed-progress
                class="block h-full bg-white/95 transition-[width] duration-100 ease-linear"
                style:width={`${Math.round(progress * 100)}%`}
              ></span>
            </div>
          </div>
          <span data-feed-time class="text-[11.5px] text-white/70 tabular-nums whitespace-nowrap">
            {fmtTime(currentTimeS)} / {fmtTime(durationS)}
          </span>
        </div>
        {:else}
          <p data-feed-playback-status role="status" class="m-0 text-sm text-white/90">
            <span>{playFailed ? "Could not start playback." : playbackError ? "Cannot play this video." : "Loading video…"}</span>
            <span class="block text-xs text-white/70 mt-1">Retry playback, try the next video, or close feed.</span>
          </p>
        {/if}
        <div class="flex items-center gap-2 pointer-events-auto">
          {#if !transportReady}
            <button type="button" data-feed-playback-retry aria-label="Retry playback" class="px-3 min-h-11 rounded-full bg-white/15 text-[13px] cursor-pointer" onclick={(event) => { event.stopPropagation(); retryPlayback(); }}>Retry</button>
          {/if}
          <button
            type="button"
            data-feed-prev
            disabled={currentIndex <= 0 || loading}
            onclick={(e) => {
              e.stopPropagation();
              retreat();
            }}
            aria-label="Previous video"
            class="grid place-items-center w-11 h-11 rounded-full bg-black/55 hover:bg-black/75 disabled:opacity-40 disabled:cursor-not-allowed border-0 cursor-pointer text-[#fffdf9]"
          >
            <Icon name="chevron-up" class="w-4 h-4" />
          </button>
          <button
            type="button"
            data-feed-playpause
            disabled={!transportReady}
            onclick={(e) => {
              e.stopPropagation();
              togglePlay();
            }}
            aria-label={transportReady ? (playing ? "Pause" : "Play") : (playbackError ? "Cannot play video" : "Video loading")}
            class="grid place-items-center w-11 h-11 rounded-full bg-black/55 hover:bg-black/75 disabled:opacity-40 disabled:cursor-not-allowed border-0 cursor-pointer text-[#fffdf9]"
          >
            <Icon name={transportReady && playing ? "pause" : "play"} class="w-4 h-4" />
          </button>
          <button
            type="button"
            data-feed-mute
            onclick={(e) => {
              e.stopPropagation();
              toggleMute();
            }}
            aria-label={muted ? "Unmute" : "Mute"}
            class="px-3 h-11 rounded-full bg-black/55 hover:bg-black/75 border-0 cursor-pointer text-[#fffdf9] text-[13px] font-medium"
          >
            {muted ? "Muted" : "Sound"}
          </button>
          <span class="flex-1 text-right text-[12px] text-white/70 tabular-nums">
            {currentIndex + 1} / {queue.length}{loadingMore ? " · …" : ""}
          </span>
          <button
            type="button"
            data-feed-next
            disabled={loading}
            onclick={(e) => {
              e.stopPropagation();
              void advance("next");
            }}
            aria-label="Next video"
            class="grid place-items-center w-11 h-11 rounded-full bg-black/55 hover:bg-black/75 disabled:opacity-40 disabled:cursor-not-allowed border-0 cursor-pointer text-[#fffdf9]"
          >
            <Icon name="chevron-down" class="w-4 h-4" />
          </button>
        </div>
      </div>

      {#if loading && queue.length <= 1}
        <div
          class="absolute inset-0 grid place-items-center bg-black/80 text-white/80 text-sm pointer-events-none"
        >
          Loading similar videos…
        </div>
      {/if}

      {#if fetchError && currentIndex >= queue.length - 1}
        <div
          data-feed-error
          class="absolute inset-0 grid place-items-center bg-black/85 px-6"
        >
          <div class="max-w-sm text-center flex flex-col items-center gap-3">
            <div class="flex flex-col items-center gap-1">
              <p class="m-0 text-white/90 text-[15px] font-semibold">
                Couldn't load more videos.
              </p>
              <p class="m-0 text-white/65 text-[13px] leading-relaxed">
                {fetchError}
              </p>
            </div>
            <div class="flex items-center justify-center gap-2">
              <button
                type="button"
                data-feed-error-retry
                disabled={loadingMore}
                onclick={(e) => {
                  e.stopPropagation();
                  void retryFetchError();
                }}
                class="px-5 py-2 bg-[#fffdf9] text-ink rounded-full text-[13.5px] font-semibold border-0 cursor-pointer disabled:opacity-60 disabled:cursor-wait"
              >
                {loadingMore ? "Retrying..." : "Retry"}
              </button>
              <button
                type="button"
                data-feed-error-back
                onclick={(e) => {
                  e.stopPropagation();
                  close();
                }}
                class="px-5 py-2 bg-white/12 text-[#fffdf9] rounded-full text-[13.5px] font-semibold border border-white/20 cursor-pointer"
              >
                Close feed
              </button>
            </div>
          </div>
        </div>
      {/if}

      {#if feedComplete}
        <div
          data-feed-end
          class="absolute inset-0 grid place-items-center bg-black/85 px-6"
        >
          <div class="max-w-sm text-center flex flex-col items-center gap-3">
            <p class="text-white/80 text-[14px]">
              That's the end of this feed.
            </p>
            <button
              type="button"
              data-feed-end-back
              onclick={(e) => {
                e.stopPropagation();
                close();
              }}
              class="px-5 py-2 bg-[#fffdf9] text-ink rounded-full text-[13.5px] font-semibold border-0 cursor-pointer"
            >
              Close feed
            </button>
          </div>
        </div>
      {/if}
    </div>
  </div>
{/if}
