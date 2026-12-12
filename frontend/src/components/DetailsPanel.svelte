<script lang="ts">
  import { tryMP4 } from "../lib/playback";
  import { tick, untrack } from "svelte";
  import type { Pin } from "../lib/types";
  import {
    addLibraryReference,
    blendDraft,
    blendRoles,
    descriptionOpen,
    includeNSFW,
    lightboxPin,
    pins,
    collectionPickerTarget,
    openCollectionPicker,
    openFeed,
    feedSeed,
    uploadOpen,
    setSimilar,
    setTagSearch,
  } from "../lib/stores";
  import { searchSimilar } from "../lib/api";
  import { justifyRows } from "../lib/justify";
  import { formatDuration, pinFromSearchResult } from "../lib/utils";
  import { relativeMatchLabel } from "../lib/searchPresentation";
  import { focusTrap } from "../lib/focus";
  import { createMediaActions } from "../lib/mediaActions";
  import ConfirmDialog from "./ConfirmDialog.svelte";
  import Icon from "./Icon.svelte";

  // Wide screens: the panel docks beside the results, which stay usable.
  // Narrow screens: it covers the screen and behaves as a modal dialog.
  // Keep in sync with the .details-open rule in app.css.
  const DOCKED_QUERY = "(min-width: 900px)";
  let docked = $state(typeof window !== "undefined" && window.matchMedia(DOCKED_QUERY).matches);
  $effect(() => {
    const query = window.matchMedia(DOCKED_QUERY);
    const update = () => (docked = query.matches);
    query.addEventListener("change", update);
    return () => query.removeEventListener("change", update);
  });

  function close() {
    lightboxPin.set(null);
  }

  // Media actions shared with the tile menu (meta/issues/084, 096).
  const actions = createMediaActions();
  const actionPending = actions.pending;
  const actionError = actions.error;
  let deleteTarget = $state.raw<Pin | null>(null);

  function nsfwAction() {
    if ($lightboxPin) void actions.flagNSFW($lightboxPin);
  }

  function reannotateAction() {
    if ($lightboxPin) void actions.reannotate($lightboxPin);
  }

  async function confirmDelete() {
    const target = deleteTarget;
    deleteTarget = null;
    if (target) await actions.remove(target);
  }

  // Manual title and tag editing (meta/issues/110).
  let editing = $state(false);
  let moreOpen = $state(false);
  let expanded = $state(false);
  let titleInputEl: HTMLInputElement | undefined = $state();
  let editButtonEl: HTMLButtonElement | undefined = $state();
  let moreButtonEl: HTMLButtonElement | undefined = $state();
  let contentEl: HTMLElement | undefined = $state();
  let draftTitle = $state("");
  let draftTags = $state<string[]>([]);
  let newTag = $state("");
  let tagInputEl: HTMLInputElement | undefined = $state();

  async function startEdit() {
    const pin = $lightboxPin;
    if (!pin) return;
    draftTitle = pin.title;
    draftTags = [...pin.tags];
    newTag = "";
    moreOpen = false;
    editing = true;
    await tick();
    titleInputEl?.focus();
  }

  async function cancelEdit() {
    editing = false;
    await tick();
    editButtonEl?.focus();
  }

  function addDraftTag() {
    const value = newTag.trim();
    newTag = "";
    if (!value) return;
    if (draftTags.some((t) => t.toLowerCase() === value.toLowerCase())) return;
    draftTags = [...draftTags, value];
    tagInputEl?.focus();
  }

  function removeDraftTag(tag: string) {
    draftTags = draftTags.filter((t) => t !== tag);
  }

  function onTagInputKey(event: KeyboardEvent) {
    if (event.key === "Enter" || event.key === ",") {
      event.preventDefault();
      addDraftTag();
    }
  }

  async function saveEdit() {
    const pin = $lightboxPin;
    if (!pin) return;
    addDraftTag();
    const ok = await actions.edit(pin, { title: draftTitle.trim(), tags: draftTags });
    if (ok && $lightboxPin?.key === pin.key) await cancelEdit();
  }

  // Path of items opened from "Similar items". Opening a similar item stays in
  // the panel and does not change the results; opening a result starts a new path.
  let path = $state.raw<Pin[]>([]);
  let pathIndex = $state(0);
  const pinKey = $derived($lightboxPin?.key);
  // Runs when the open item changes identity, not when its data updates
  // (an NSFW toggle or an edit must not close the More menu or reset scroll).
  $effect(() => {
    void pinKey;
    untrack(() => {
      const pin = $lightboxPin;
      // Leaving the item (prev/next/close) drops an unsaved draft.
      editing = false;
      moreOpen = false;
      if (contentEl) contentEl.scrollTop = 0;
      if (!pin) {
        // Closed: the next item starts a new path. Full screen stays on while stepping.
        path = [];
        pathIndex = 0;
        expanded = false;
      } else if (path[pathIndex]?.key !== pin.key) {
        path = [pin];
        pathIndex = 0;
      }
    });
  });
  // Keep the path entry current after an edit, so stepping back shows the new data.
  $effect(() => {
    const pin = $lightboxPin;
    untrack(() => {
      if (pin && path[pathIndex]?.key === pin.key && path[pathIndex] !== pin) {
        path = path.map((step, index) => (index === pathIndex ? pin : step));
      }
    });
  });

  function openSimilar(pin: Pin) {
    // Similarity is symmetric, so an item's similar list often has an earlier
    // path item. Go back to it; the path never holds an item twice.
    const seen = path.findIndex((step) => step.key === pin.key);
    if (seen >= 0) return openPathItem(seen);
    path = [...path.slice(0, pathIndex + 1), pin];
    pathIndex = path.length - 1;
    lightboxPin.set(pin);
  }

  function openPathItem(index: number) {
    pathIndex = index;
    lightboxPin.set(path[index]);
  }

  // Position within the current results, for prev/next. A similar item that is
  // not a result continues from the result the path started at.
  const pinIndex = $derived($lightboxPin ? $pins.findIndex((p) => p.key === $lightboxPin.key) : -1);
  const stepIndex = $derived(pinIndex >= 0 || !path[0] ? pinIndex : $pins.findIndex((p) => p.key === path[0].key));
  const canPrev = $derived(stepIndex > 0);
  const canNext = $derived(stepIndex >= 0 && stepIndex < $pins.length - 1);

  function showPrev() {
    if (!deleteTarget && canPrev) lightboxPin.set($pins[stepIndex - 1]);
  }

  function showNext() {
    if (!deleteTarget && canNext) lightboxPin.set($pins[stepIndex + 1]);
  }

  // Keep the open result visible in the grid while stepping through it.
  // Opening the panel re-flows the grid, so wait for the new layout.
  $effect(() => {
    const key = pinKey;
    if (!key || !docked) return;
    let frame = requestAnimationFrame(() => {
      frame = requestAnimationFrame(() => {
        document.querySelector(`[data-pin-key="${CSS.escape(key)}"]`)?.scrollIntoView({ block: "nearest" });
      });
    });
    return () => cancelAnimationFrame(frame);
  });

  // Similar items for the open item. Stepping quickly with the arrow keys
  // must not start one search per item.
  const SIMILAR_COUNT = 12;
  const SIMILAR_DELAY_MS = 250;
  let similar = $state.raw<Pin[]>([]);
  let similarState = $state<"loading" | "ready" | "error">("loading");
  let similarWidth = $state(0);
  const imageId = $derived($lightboxPin?.imageId);
  $effect(() => {
    const id = imageId;
    const key = pinKey;
    const includeNsfw = $includeNSFW;
    similar = [];
    similarState = "loading";
    if (!key || id === undefined || !Number.isSafeInteger(id) || id <= 0) {
      similarState = "ready";
      return;
    }
    const ac = new AbortController();
    const timer = setTimeout(async () => {
      try {
        const response = await searchSimilar({ imageId: id, limit: SIMILAR_COUNT + 1, includeNSFW: includeNsfw, signal: ac.signal });
        if (ac.signal.aborted) return;
        const seen = new Set([key]);
        similar = response.results
          .map(pinFromSearchResult)
          .filter((pin) => !pin.isAnchor && !seen.has(pin.key) && seen.add(pin.key))
          .slice(0, SIMILAR_COUNT);
        similarState = "ready";
      } catch (err) {
        if ((err as { name?: string }).name === "AbortError") return;
        similarState = "error";
      }
    }, SIMILAR_DELAY_MS);
    return () => {
      clearTimeout(timer);
      ac.abort();
    };
  });
  const similarSizes = $derived(
    justifyRows(similar.map((pin) => (pin.width && pin.height ? pin.width / pin.height : 4 / 3)), similarWidth, 84, 3),
  );

  function searchTag(tag: string) {
    setTagSearch([tag]);
    close();
  }

  // Only the full-screen sheet locks page scrolling. It has its own class, so
  // it cannot clear the lock of the Upload or Feed overlay.
  const sheetOpen = $derived(!!pinKey && !docked);
  $effect(() => {
    document.body.classList.toggle("details-sheet-open", sheetOpen);
    return () => document.body.classList.remove("details-sheet-open");
  });

  // The Feed is full-screen and plays video: close the panel under it.
  $effect(() => {
    if ($feedSeed) close();
  });

  // The sheet is modal: when a docked panel becomes a sheet (resize, rotation),
  // bring focus into it so Tab cannot reach the page behind.
  let panelEl: HTMLElement | undefined = $state();
  $effect(() => {
    if (docked || !panelEl || panelEl.contains(document.activeElement)) return;
    panelEl.querySelector<HTMLElement>("button:not([disabled])")?.focus();
  });

  let exitFullScreenEl: HTMLButtonElement | undefined = $state();
  $effect(() => {
    if (expanded) exitFullScreenEl?.focus();
  });

  // Read before the store clears: the action's destroy runs after it.
  let lastReturnTarget: () => HTMLElement | null = () => null;
  $effect(() => {
    const key = pinKey ?? "";
    const first = path[0]?.key ?? "";
    const index = stepIndex;
    // The open item's tile, the tile the path started at, or (after a delete)
    // the tile now at the same position.
    lastReturnTarget = () =>
      document.querySelector<HTMLElement>(`[data-pin-key="${CSS.escape(key)}"] [data-pin-media]`) ??
      document.querySelector<HTMLElement>(`[data-pin-key="${CSS.escape(first)}"] [data-pin-media]`) ??
      document.querySelectorAll<HTMLElement>("[data-pin-media]")[Math.max(0, index)] ??
      null;
  });

  function onKey(event: KeyboardEvent) {
    if (!$lightboxPin || $collectionPickerTarget || deleteTarget) return;
    const target = event.target instanceof HTMLElement ? event.target : null;
    // Keys pressed in a modal above the panel (Upload, Feed) belong to that modal.
    // Its own handler may already have closed it, so test where the key was pressed.
    const modal = target?.closest('[aria-modal="true"]');
    if (modal && modal !== panelEl) return;
    // A focused <video controls> owns the arrow keys for seeking.
    const onVideo = target?.tagName === "VIDEO";
    const typing = target?.tagName === "INPUT" || target?.tagName === "TEXTAREA" || target?.tagName === "SELECT";
    if (event.key === "Escape") {
      if (expanded) {
        expanded = false;
        return;
      }
      if (moreOpen) {
        moreOpen = false;
        moreButtonEl?.focus();
        return;
      }
      if (editing) {
        cancelEdit();
        return;
      }
      // Escape in the search field or an open tile menu belongs to that control.
      if (docked && target && !target.closest("[data-lightbox]") && (typing || target.closest("details[open]"))) return;
      close();
    } else if (onVideo || typing || event.altKey || event.ctrlKey || event.metaKey || event.shiftKey) {
      // Alt+Left and similar are browser shortcuts.
      return;
    } else if (event.key === "ArrowLeft") {
      event.preventDefault();
      showPrev();
    } else if (event.key === "ArrowRight") {
      event.preventDefault();
      showNext();
    }
  }

  const footerBtn = "min-h-11 px-3 border border-line-2 rounded-full cursor-pointer hover:border-ink";
  const menuBtn =
    "min-h-11 px-3 bg-surface text-ink-2 border border-line-2 rounded-full text-[13.5px] font-medium leading-none cursor-pointer hover:bg-surface-2 disabled:opacity-50 disabled:cursor-default";
  const iconBtn =
    "grid place-items-center w-9 h-9 rounded-lg text-muted cursor-pointer hover:bg-bg-2 hover:text-ink disabled:opacity-35 disabled:cursor-default";
</script>

<svelte:window on:keydown={onKey} />

{#if $lightboxPin}
  {@const pin = $lightboxPin}
  <!-- Docked: a landmark beside the results. Sheet: a modal dialog. -->
  <!-- svelte-ignore a11y_no_noninteractive_element_to_interactive_role -->
  <aside
    data-lightbox
    data-lightbox-key={pin.key}
    data-lightbox-index={pinIndex}
    data-lightbox-docked={docked ? "true" : undefined}
    class="fixed inset-0 z-[1200] bg-surface min-[900px]:left-auto min-[900px]:w-[420px] min-[900px]:border-l min-[900px]:border-line"
    bind:this={panelEl}
    role={docked ? "complementary" : "dialog"}
    aria-modal={docked ? undefined : "true"}
    aria-label={docked ? "Item details" : pin.title}
    tabindex="-1"
    inert={$collectionPickerTarget !== null || $uploadOpen}
  >
    <div use:focusTrap={{ trap: !docked, returnTo: () => lastReturnTarget() }} class="flex flex-col h-full min-h-0">
      <div class="flex items-center gap-0.5 px-2 py-1.5 border-b border-line text-[12px] text-muted shrink-0">
        <button type="button" data-lightbox-prev disabled={!canPrev} aria-label="Previous result" onclick={showPrev} class={iconBtn}>
          <Icon name="chevron-left" class="w-4 h-4" />
        </button>
        <button type="button" data-lightbox-next disabled={!canNext} aria-label="Next result" onclick={showNext} class={iconBtn}>
          <Icon name="chevron-right" class="w-4 h-4" />
        </button>
        <!-- Announces the new item when the user steps from the grid. -->
        <span role="status" class="flex-1 min-w-0 px-1.5 truncate tabular-nums">
          <span class="sr-only">{pin.title},</span>
          {#if pinIndex >= 0}
            {pinIndex + 1} of {$pins.length}
          {:else}
            Not in the current results
          {/if}
          {#if pin.matchScore !== undefined}
            <span title="Relative similarity, not a confidence percentage">
              · {relativeMatchLabel(pin.matchScore)}{pin.matchTimestampMs ? ` at ${formatDuration(pin.matchTimestampMs)}` : ""}
            </span>
          {/if}
        </span>
        <button type="button" aria-label="Full screen" title="Full screen" aria-pressed={expanded} onclick={() => (expanded = !expanded)} class={iconBtn}>
          <Icon name="expand" class="w-4 h-4" />
        </button>
        <button type="button" aria-label="Close" onclick={close} class={iconBtn}>
          <Icon name="close" class="w-4 h-4" />
        </button>
      </div>

      {#if path.length > 1}
        <nav data-lightbox-path aria-label="Path" class="flex items-center gap-1.5 px-3 py-2 border-b border-line overflow-x-auto shrink-0 text-muted-2">
          {#each path as step, index (step.key)}
            {#if index > 0}<Icon name="chevron-right" class="w-3 h-3 shrink-0" />{/if}
            <button
              type="button"
              aria-label={step.title}
              aria-current={index === pathIndex ? "step" : undefined}
              title={step.title}
              onclick={() => openPathItem(index)}
              class="w-9 h-9 shrink-0 rounded-[7px] overflow-hidden cursor-pointer {index === pathIndex ? 'outline outline-2 outline-ink outline-offset-1' : 'opacity-60 hover:opacity-100'}"
            >
              <img src={step.thumbUrl} alt="" class="w-full h-full object-cover" />
            </button>
          {/each}
        </nav>
      {/if}

      <div data-lightbox-content bind:this={contentEl} class="overflow-auto overscroll-contain min-h-0 flex-1">
        <!-- A definite height lets the media, including video controls, shrink to fit. -->
        <div class="{expanded ? 'fixed inset-0 z-[1300]' : 'relative h-[42dvh] min-h-[180px]'} bg-[#181613] grid grid-rows-[minmax(0,1fr)] place-items-center min-w-0 overflow-hidden">
          {#if pin.mediaType === "video"}
            <!-- User-uploaded media has no captions track; suppress the a11y nag -->
            <!-- svelte-ignore a11y_media_has_caption -->
            <video src={pin.mediaUrl} onerror={(event) => tryMP4(event.currentTarget as HTMLVideoElement)} controls autoplay playsinline preload="auto" poster={pin.thumbUrl} class="block min-w-0 min-h-0 w-full h-full object-contain"></video>
          {:else}
            <img src={pin.mediaUrl} alt={pin.title} class="block min-w-0 min-h-0 w-full h-full object-contain" />
          {/if}
          {#if expanded}
            <button type="button" bind:this={exitFullScreenEl} aria-label="Exit full screen" onclick={() => (expanded = false)} class="absolute top-3 right-3 grid place-items-center w-10 h-10 rounded-full bg-black/60 text-white cursor-pointer hover:bg-black/85">
              <Icon name="close" class="w-4 h-4" />
            </button>
          {/if}
        </div>

        <div class="px-4 pt-3.5 pb-5">
          <!-- Derived titles can be a full sentence; clamp so a long one cannot
               balloon into a screen-high headline (the description has the full text). -->
          {#if editing}
            <label class="block">
              <span class="sr-only">Title</span>
              <input
                bind:this={titleInputEl}
                data-lightbox-title-input
                type="text"
                bind:value={draftTitle}
                maxlength="300"
                placeholder="Title"
                class="w-full box-border text-[17px] font-semibold text-ink leading-tight bg-surface border border-line-2 rounded-[10px] px-3 py-2 outline-none focus:border-accent/60"
              />
            </label>
          {:else}
            <h2 class="text-[17px] font-semibold text-ink leading-tight m-0 line-clamp-3 [-webkit-box-orient:vertical] overflow-hidden" title={pin.title}>
              {pin.title}
            </h2>
          {/if}

          {#if pin.summary && pin.summary !== pin.title && pin.summary !== pin.fullDescription}
            <p class="mt-2 mb-0 text-[14px] leading-relaxed text-ink-2 font-medium">{pin.summary}</p>
          {/if}

          {#if pin.fullDescription}
            <section class="mt-3.5">
              <h3 class="m-0 text-[11px] uppercase tracking-[0.06em] text-muted-2 font-semibold">Description</h3>
              <!-- Descriptions are long: four lines by default, and the choice is remembered. -->
              <p
                id="lightbox-description"
                data-lightbox-description
                class="mt-1 mb-0 text-[13.5px] leading-relaxed text-ink-2 whitespace-pre-wrap {$descriptionOpen ? '' : 'line-clamp-4 [-webkit-box-orient:vertical] overflow-hidden'}"
              >
                {pin.fullDescription}
              </p>
              <button
                type="button"
                data-lightbox-description-toggle
                aria-expanded={$descriptionOpen}
                aria-controls="lightbox-description"
                onclick={() => descriptionOpen.update((open) => !open)}
                class="min-h-9 text-[12px] text-muted underline underline-offset-2 cursor-pointer hover:text-ink"
              >
                {$descriptionOpen ? "Show less" : "Show all"}
              </button>
            </section>
          {/if}

          <div class="flex flex-wrap items-center gap-[5px] mt-2.5">
            {#if pin.mediaType === "video" && pin.durationMs}
              <span class="text-[12px] font-medium leading-none bg-bg-2 text-ink px-[9px] py-[5px] rounded-full tabular-nums">▶ {formatDuration(pin.durationMs)}</span>
            {/if}
            {#if editing}
              <div data-lightbox-tag-editor class="flex flex-wrap items-center gap-[5px]">
                {#each draftTags as tag (tag)}
                  <span data-lightbox-draft-tag={tag} class="inline-flex items-center gap-1 text-[12px] font-medium leading-none bg-surface-2 text-ink-2 pl-[9px] pr-1 py-[3px] rounded-full">
                    {tag}
                    <button
                      type="button"
                      data-lightbox-tag-remove={tag}
                      aria-label={`Remove tag ${tag}`}
                      onclick={() => removeDraftTag(tag)}
                      class="grid place-items-center w-4 h-4 rounded-full border-0 bg-transparent text-muted-2 cursor-pointer hover:bg-bad/15 hover:text-bad"
                    >
                      ×
                    </button>
                  </span>
                {/each}
                <input
                  data-lightbox-tag-input
                  bind:this={tagInputEl}
                  bind:value={newTag}
                  type="text"
                  maxlength="64"
                  placeholder="Add tag"
                  aria-label="Add tag"
                  onkeydown={onTagInputKey}
                  onblur={addDraftTag}
                  class="text-[12px] leading-none bg-surface border border-line-2 rounded-full px-[9px] py-[5px] outline-none min-w-[96px] focus:border-accent/60"
                />
              </div>
            {:else}
              {#each pin.tags ?? [] as tag (tag)}
                <button
                  type="button"
                  data-lightbox-tag
                  class="text-[12px] font-medium leading-none bg-surface-2 text-ink-2 px-[9px] py-1.5 rounded-full cursor-pointer hover:bg-accent-soft hover:text-accent"
                  onclick={() => searchTag(tag)}
                  title={`Search "${tag}"`}
                >
                  {tag}
                </button>
              {/each}
            {/if}
          </div>

          {#if !editing}
            <section data-lightbox-similar class="mt-4" aria-label="Similar items">
              <div class="flex items-baseline justify-between gap-2 mb-1.5">
                <h3 class="m-0 text-[13px] font-semibold text-ink">Similar items</h3>
                {#if similar.length}
                  <button type="button" class="min-h-9 text-[12px] text-muted underline underline-offset-2 cursor-pointer hover:text-ink" onclick={() => { setSimilar(pin.imageId); close(); }}>
                    Show all in grid
                  </button>
                {/if}
              </div>
              <div bind:clientWidth={similarWidth} class="flex flex-wrap gap-[3px]">
                {#each similar as item, index (item.key)}
                  {#if similarSizes[index]}
                    <button
                      type="button"
                      data-lightbox-similar-item={item.key}
                      aria-label={`Open ${item.title}`}
                      title={item.title}
                      onclick={() => openSimilar(item)}
                      class="rounded overflow-hidden bg-bg-2 cursor-pointer hover:outline hover:outline-2 hover:-outline-offset-2 hover:outline-ink focus-visible:outline-2 focus-visible:outline-ink"
                      style:width={`${similarSizes[index].width}px`}
                      style:height={`${similarSizes[index].height}px`}
                    >
                      <img src={item.thumbUrl} alt="" loading="lazy" class="w-full h-full object-cover" />
                    </button>
                  {/if}
                {/each}
              </div>
              <p role="status" class="m-0 text-[12.5px] text-muted">
                {#if similarState === "loading"}
                  Loading…
                {:else if similarState === "error"}
                  Similar items could not be loaded.
                {:else if !similar.length}
                  No similar items found.
                {/if}
              </p>
            </section>
          {/if}

          {#if pin.mediaType === "video" && pin.transcriptText?.trim()}
            {#key pin.key}
              <details data-lightbox-transcript class="mt-3 text-ink-2">
                <summary tabindex="0" class="min-h-11 py-3 text-sm font-semibold cursor-pointer">Transcript</summary>
                <p class="mt-1 mb-0 text-[13.5px] leading-relaxed whitespace-pre-wrap [overflow-wrap:anywhere]">{pin.transcriptText}</p>
              </details>
            {/key}
          {/if}

          <details class="mt-3 text-[12px] text-muted">
            <summary tabindex="0" class="cursor-pointer py-2">File details</summary>
            <p class="break-all m-0 py-2">{pin.filename}</p>
          </details>
        </div>
      </div>

      <!-- Outside the scrolling content: actions stay reachable below a long description. -->
      <div data-lightbox-actions class="relative shrink-0 border-t border-line bg-surface p-2.5">
        {#if !editing}
          <!-- Adds the item to the search field as a reference. The results change on Update results. -->
          {@const role = $blendRoles.get(pin.imageId)}
          <div class="grid grid-cols-2 gap-1.5 mb-1.5 text-[12.5px]">
            <button type="button" data-lightbox-action="blend" aria-pressed={role === "use"} onclick={() => addLibraryReference(pin)}
              class="inline-flex items-center justify-center gap-1.5 min-h-11 rounded-full border cursor-pointer {role === 'use' ? 'bg-moss border-moss text-white' : 'border-line-2 hover:border-moss hover:text-moss'}">
              <Icon name="plus" class="w-4 h-4" />More like this
            </button>
            <button type="button" data-lightbox-action="avoid-blend" aria-pressed={role === "avoid"} onclick={() => addLibraryReference(pin, "avoid")}
              class="inline-flex items-center justify-center gap-1.5 min-h-11 rounded-full border cursor-pointer {role === 'avoid' ? 'bg-bad border-bad text-white' : 'border-line-2 hover:border-bad hover:text-bad'}">
              <Icon name="minus" class="w-4 h-4" />Less like this
            </button>
          </div>
        {/if}
        <div class="flex flex-wrap items-center gap-1.5 text-[12.5px]">
          {#if editing}
            <button type="button" data-lightbox-edit-save disabled={$actionPending} onclick={saveEdit} class="min-h-11 px-4 bg-ink text-[#fffdf8] rounded-full font-semibold cursor-pointer disabled:opacity-50">
              {$actionPending ? "Saving…" : "Save changes"}
            </button>
            <button type="button" data-lightbox-edit-cancel onclick={cancelEdit} class="min-h-11 px-4 border border-line-2 rounded-full cursor-pointer">Cancel</button>
          {:else}
            <button type="button" data-lightbox-action="save" onclick={() => openCollectionPicker(pin)} class="min-h-11 px-3 bg-ink text-[#fffdf8] rounded-full font-medium cursor-pointer">Save to collection</button>
            <button type="button" onclick={() => { setSimilar(pin.imageId); close(); }} class={footerBtn} title="Show similar items in the grid">Similar</button>
            {#if pin.mediaType === "video" && pin.videoId !== undefined}
              <button type="button" data-lightbox-action="feed" onclick={() => openFeed(pin)} class={footerBtn} title="Start a feed of similar videos">Feed</button>
            {/if}
            <button type="button" bind:this={moreButtonEl} data-lightbox-more aria-expanded={moreOpen} aria-controls="lightbox-more" onclick={() => (moreOpen = !moreOpen)} class={footerBtn}>More</button>
            <button type="button" bind:this={editButtonEl} data-lightbox-action="edit" onclick={startEdit} class={footerBtn}>Edit</button>
          {/if}
        </div>
        {#if moreOpen && !editing}
          <div id="lightbox-more" class="absolute bottom-full inset-x-0 grid grid-cols-2 gap-2 p-3 bg-surface border-t border-line shadow-lg max-h-[40vh] overflow-auto">
            <a href={pin.mediaUrl} target="_blank" rel="noreferrer noopener" class="{menuBtn} inline-flex items-center justify-center no-underline">Open original</a>
            <button type="button" data-lightbox-action="nsfw" disabled={$actionPending} onclick={nsfwAction} class={menuBtn}>
              {pin.isNSFW ? "Unflag NSFW" : "Flag NSFW"}
            </button>
            <button type="button" data-lightbox-action="reannotate" disabled={$actionPending} onclick={reannotateAction} class={menuBtn}>Re-annotate</button>
            <button type="button" data-lightbox-action="delete" disabled={$actionPending} onclick={() => (deleteTarget = pin)} class="{menuBtn} !text-bad !border-bad/40">Delete…</button>
          </div>
        {/if}
        {#if $blendDraft.error}
          <p role="status" class="m-0 mt-2 text-sm text-bad">{$blendDraft.error}</p>
        {/if}
        {#if $actionError}
          <p role="alert" class="mt-2 mb-0 px-3 py-2 rounded-[10px] bg-bad/10 text-bad text-[13px]">{$actionError}</p>
        {/if}
      </div>
    </div>
  </aside>

  {#if deleteTarget}
    <ConfirmDialog
      title={`Delete this ${deleteTarget.mediaType === "video" ? "video" : "image"}?`}
      detail={deleteTarget.filename}
      note="This removes the item from the library. Stored files remain on disk. The library removal cannot be undone."
      onconfirm={confirmDelete}
      oncancel={() => (deleteTarget = null)}
    />
  {/if}
{/if}
