<script lang="ts">
  import type { Pin } from "../lib/types";
  import { relativeMatchLabel } from "../lib/searchPresentation";
  import { fallbackToOriginal, formatDuration } from "../lib/utils";
  import Icon from "./Icon.svelte";
  import { addLibraryReference, blendRoles, setSimilar, lightboxPin, openFeed, openCollectionPicker } from "../lib/stores";
  import { createMediaActions } from "../lib/mediaActions";
  import ConfirmDialog from "./ConfirmDialog.svelte";

  interface Props {
    pin: Pin;
    /** Tile size in pixels, set by the justified grid. */
    width: number;
    height: number;
  }

  let { pin, width, height }: Props = $props();

  // Local state for the overflow menu + per-action feedback. Actions write
  // optimistic state to the shared stores, so the lightbox agrees with the
  // card; the pending/error feedback stays per card.
  let menuOpen = $state(false);
  let menuEl: HTMLDetailsElement | undefined = $state();
  let confirmingDelete = $state(false);
  const actions = createMediaActions();
  const actionPending = actions.pending;
  const actionError = actions.error;

  function open() {
    lightboxPin.set(pin);
  }

  function findSimilar() {
    setSimilar(pin.imageId);
  }

  function closeMenu() {
    menuOpen = false;
  }

  // The menu opens up and to the left unless that would leave the viewport
  // (first row, left edge of a row).
  const MENU_WIDTH_PX = 190;
  const MENU_HEIGHT_PX = 300;
  let menuBelow = $state(false);
  let menuFromLeft = $state(false);
  $effect(() => {
    if (!menuOpen || !menuEl) return;
    const rect = menuEl.getBoundingClientRect();
    menuBelow = rect.top < MENU_HEIGHT_PX;
    menuFromLeft = rect.right < MENU_WIDTH_PX;
  });

  // Close the overflow menu when the user clicks anywhere outside it. The
  // capture-phase listener also covers another pin's menu opening, since that
  // pointerdown lands outside this menu.
  $effect(() => {
    if (!menuOpen) return;
    const onPointerDown = (event: PointerEvent) => {
      if (event.target instanceof Node && menuEl?.contains(event.target)) return;
      closeMenu();
    };
    document.addEventListener("pointerdown", onPointerDown, true);
    return () => document.removeEventListener("pointerdown", onPointerDown, true);
  });

  function flagNSFW() {
    closeMenu();
    void actions.flagNSFW(pin);
  }

  function reannotateAction() {
    closeMenu();
    void actions.reannotate(pin);
  }

  function deleteAction() {
    closeMenu();
    confirmingDelete = true;
  }

  function confirmDelete() {
    confirmingDelete = false;
    void actions.remove(pin);
  }

  function handleMenuKey(event: KeyboardEvent) {
    if (event.key === "Escape" && menuOpen) {
      event.stopPropagation();
      closeMenu();
    }
  }

  // Derived helpers
  const matchLabel = $derived(relativeMatchLabel(pin.matchScore));
  const durationLabel = $derived(formatDuration(pin.durationMs));
  const nsfwFlagged = $derived(pin.isNSFW ?? false);
  // Annotation progress badge (meta/issues/121); "done"/"none"/unknown show nothing.
  const annotationBadge = $derived.by(() => {
    switch (pin.annotationState) {
      case "queued":
        return { label: "Queued", tone: "text-muted" };
      case "annotating":
        return { label: "Annotating…", tone: "text-accent-strong" };
      case "failed":
        return { label: "Annotation failed", tone: "text-bad" };
      default:
        return null;
    }
  });
  // Feed only needs a video seed id. Do not gate it on canPlayType(): mobile
  // browsers can return false negatives for playable WebM/extensionless media.
  const canFeed = $derived(pin.mediaType === "video" && pin.videoId !== undefined);

  // The action bar must never wrap over the image. A narrow tile (a portrait
  // video, for example) shows fewer buttons; the others move into the More menu.
  // Marked when the item is a reference in the search field.
  const referenceRole = $derived($blendRoles.get(pin.imageId));

  interface TileAction {
    id: string;
    label: string;
    /** Toggle state, for the reference actions. */
    pressed?: boolean;
    icon: "plus" | "minus" | "similar" | "save" | "feed";
    tone?: string;
    run: () => void;
  }
  const BUTTON_PX = 32; // 28 px button + 4 px gap
  const BAR_PADDING_PX = 12;
  const tileActions = $derived<TileAction[]>([
    { id: "blend", label: "More like this", icon: "plus", pressed: referenceRole === "use", tone: referenceRole === "use" ? "!bg-moss !text-white" : "hover:!bg-moss hover:!text-white", run: () => addLibraryReference(pin) },
    { id: "avoid-blend", label: "Less like this", icon: "minus", pressed: referenceRole === "avoid", tone: referenceRole === "avoid" ? "!bg-bad !text-white" : "hover:!bg-bad hover:!text-white", run: () => addLibraryReference(pin, "avoid") },
    { id: "similar", label: "Find similar", icon: "similar", run: findSimilar },
    { id: "save", label: "Save to collection", icon: "save", run: () => openCollectionPicker(pin) },
    ...(canFeed ? [{ id: "feed", label: "Start similar-video feed", icon: "feed" as const, run: () => openFeed(pin) }] : []),
  ]);
  // One slot is for the More button. Show all actions, the first two, or none.
  const barCount = $derived.by(() => {
    const slots = Math.floor((width - BAR_PADDING_PX + 4) / BUTTON_PX) - 1;
    return slots >= tileActions.length ? tileActions.length : slots >= 2 ? 2 : 0;
  });
  const barActions = $derived(tileActions.slice(0, barCount));
  const menuActions = $derived(tileActions.slice(barCount));
  const badge = "text-[11px] font-semibold leading-none px-1.5 py-1 rounded-[5px] tabular-nums";
  const lightBadge = `${badge} bg-[rgba(255,253,249,0.94)] uppercase tracking-[0.04em] text-[10px]`;
  const action =
    "grid place-items-center w-7 h-7 rounded-[7px] bg-white/25 text-white backdrop-blur-sm cursor-pointer hover:bg-white hover:text-ink focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-white";
  const menuItem =
    "text-left bg-transparent border-0 text-ink-2 px-2.5 py-2 rounded-lg [font:500_13px/1.2_var(--font-sans)] cursor-pointer hover:not-disabled:bg-bg-2 hover:not-disabled:text-ink disabled:opacity-50 disabled:cursor-default";
</script>

<!-- The grid shows images only. Title, description and tags are in the details view. -->
<!-- svelte-ignore a11y_no_noninteractive_element_interactions -->
<article
  data-pin
  data-pin-key={pin.key}
  data-pin-media-type={pin.mediaType}
  data-pin-anchor={pin.isAnchor ? "true" : undefined}
  data-pin-nsfw={nsfwFlagged ? "true" : undefined}
  data-pin-reference={referenceRole}
  data-pin-open={$lightboxPin?.key === pin.key ? "true" : undefined}
  class="tile relative {menuOpen ? 'menu-open z-30' : ''}"
  style:width={`${width}px`}
  style:height={`${height}px`}
  onkeydown={handleMenuKey}
>
  <button
    type="button"
    data-pin-media
    class="block relative w-full h-full p-0 border-0 rounded overflow-hidden bg-bg-2 cursor-zoom-in focus-visible:outline-[3px] focus-visible:outline-offset-2 focus-visible:outline-ink"
    onclick={open}
    aria-label={`Open ${pin.filename}${nsfwFlagged ? ", flagged NSFW" : ""}`}
    aria-current={$lightboxPin?.key === pin.key ? "true" : undefined}
    title={pin.title}
  >
    <img
      src={pin.thumbUrl}
      onerror={pin.mediaType === "image" ? (event) => fallbackToOriginal(event.currentTarget, pin.mediaUrl) : undefined}
      alt={pin.title}
      loading="lazy"
      decoding="async"
      class="block w-full h-full object-cover {referenceRole === 'avoid' ? 'grayscale brightness-75' : ''}"
    />
    {#if referenceRole}
      <span class="absolute inset-0 rounded border-4 pointer-events-none {referenceRole === 'avoid' ? 'border-bad' : 'border-moss'}"></span>
    {/if}
    {#if $lightboxPin?.key === pin.key}
      <span class="absolute {referenceRole ? 'inset-1' : 'inset-0'} rounded border-[3px] border-ink pointer-events-none"></span>
    {:else if pin.isAnchor}
      <span class="absolute inset-0 rounded border-[3px] border-accent pointer-events-none"></span>
    {/if}
    <span class="absolute top-1.5 left-1.5 flex flex-col items-start gap-1">
      {#if referenceRole}
        <span class="{badge} text-white {referenceRole === 'avoid' ? 'bg-bad' : 'bg-moss'}">{referenceRole === "avoid" ? "− Less" : "+ More"}</span>
      {/if}
      {#if pin.isAnchor}
        <span data-pin-anchor-label class="{lightBadge} text-accent-strong">Search image</span>
      {/if}
      {#if nsfwFlagged}
        <span class="{lightBadge} text-bad">NSFW</span>
      {/if}
      {#if annotationBadge}
        <span data-pin-annotation={pin.annotationState} class="{lightBadge} inline-flex items-center gap-1 {annotationBadge.tone}" aria-label={annotationBadge.label}>
          {#if pin.annotationState === "annotating"}
            <span class="w-1.5 h-1.5 rounded-full bg-accent-strong animate-pulse" aria-hidden="true"></span>
          {/if}
          {annotationBadge.label}
        </span>
      {/if}
    </span>
    {#if pin.mediaType === "video" && durationLabel}
      <span class="{badge} absolute top-1.5 right-1.5 text-white bg-black/65" aria-label={`Duration ${durationLabel}`}>▶ {durationLabel}</span>
    {/if}
    {#if matchLabel}
      <span
        data-pin-match
        class="match {badge} absolute bottom-1.5 left-1.5 text-white bg-black/65"
        title={`Relative match score, not a probability.${pin.matchTimestampMs ? ` Match at ${formatDuration(pin.matchTimestampMs)}.` : ""}`}
      >
        <!-- Small tiles show only the number; the full label stays in the text and tooltip. -->
        <span class={width < 150 ? "text-[0px]" : ""}>Match</span>{" "}{matchLabel.replace(/^Match /, "")}
      </span>
    {/if}
  </button>

  <!-- Hover and keyboard-focus actions. Touch devices use the details view. -->
  <div class="actions absolute inset-x-0 bottom-0 flex items-end gap-1 p-1.5 pt-6 rounded-b">
    {#each barActions as item (item.id)}
      <button type="button" data-pin-action={item.id} class="{action} {item.tone ?? ''} {item.id === 'similar' ? 'ml-auto' : ''}" onclick={item.run} aria-label={item.label} aria-pressed={item.pressed} title={item.label}>
        <Icon name={item.icon} class="w-4 h-4" />
      </button>
    {/each}
    <details class="relative {barActions.length > 2 ? '' : 'ml-auto'}" bind:this={menuEl} bind:open={menuOpen}>
      <summary data-pin-action="more" class="{action} no-marker select-none {menuOpen ? '!bg-white !text-ink' : ''}" aria-label="More actions" title="More actions">
        <Icon name="more" class="w-4 h-4" />
      </summary>
      <div class="absolute {menuFromLeft ? 'left-0' : 'right-0'} {menuBelow ? 'top-[calc(100%+6px)]' : 'bottom-[calc(100%+6px)]'} min-w-[168px] bg-surface border border-line-2 rounded-[12px] p-1.5 grid gap-px shadow-elev" role="menu">
        {#each menuActions as item (item.id)}
          <button
            type="button"
            role={item.pressed === undefined ? "menuitem" : "menuitemcheckbox"}
            aria-checked={item.pressed}
            data-pin-action={item.id}
            class={menuItem}
            onclick={() => { closeMenu(); item.run(); }}
          >{item.pressed ? "✓ " : ""}{item.label}</button>
        {/each}
        <button type="button" role="menuitem" data-pin-menu="nsfw" class={menuItem} onclick={flagNSFW} disabled={$actionPending}>
          {nsfwFlagged ? "Unflag NSFW" : "Flag NSFW"}
        </button>
        <button type="button" role="menuitem" data-pin-menu="reannotate" class={menuItem} onclick={reannotateAction} disabled={$actionPending}>
          Re-annotate
        </button>
        <button type="button" role="menuitem" data-pin-menu="delete" class="{menuItem} !text-bad" onclick={deleteAction} disabled={$actionPending}>
          Delete…
        </button>
      </div>
    </details>
  </div>

  {#if $actionError}
    <p class="absolute inset-x-1.5 top-1.5 m-0 px-2 py-1.5 bg-bad/90 text-[#fffdf8] rounded-lg text-[12px] font-medium leading-snug text-center z-[4]" role="alert">
      {$actionError}
    </p>
  {/if}
</article>

{#if confirmingDelete}
    <ConfirmDialog
      title={`Delete this ${pin.mediaType === "video" ? "video" : "image"}?`}
      detail={pin.filename}
      onconfirm={confirmDelete}
      oncancel={() => (confirmingDelete = false)}
    />
{/if}

<style>
  /* The action bar shows on hover, on keyboard focus and while the menu is open.
     It replaces the match badge while it shows. */
  .actions {
    background: linear-gradient(transparent, rgb(0 0 0 / 0.75));
    opacity: 0;
    pointer-events: none;
  }
  .actions :global(button),
  .actions :global(summary) {
    pointer-events: auto;
  }
  .tile:has(:focus-visible) .actions,
  .tile.menu-open .actions {
    opacity: 1;
  }
  .tile:has(:focus-visible) .match,
  .tile.menu-open .match {
    opacity: 0;
  }
  @media (hover: hover) {
    .tile:hover .actions {
      opacity: 1;
    }
    .tile:hover .match {
      opacity: 0;
    }
  }
  /* Touch screens use the details view, so hidden buttons must not take taps.
     A keyboard on such a device still reaches them through focus. */
  @media (hover: none) {
    .tile:not(:has(:focus-visible)):not(.menu-open) .actions :global(button),
    .tile:not(:has(:focus-visible)):not(.menu-open) .actions :global(summary) {
      pointer-events: none;
    }
  }
</style>
