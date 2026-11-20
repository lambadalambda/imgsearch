<script lang="ts">
  import { tick } from "svelte";
  import {
    mode,
    headline,
    includeNSFW,
    libraryMedia,
    librarySort,
    openUpload,
    setCollections,
    setLibrary,
    blendDraft,
  } from "../lib/stores";
  import { filterSummary, hasSearchChrome } from "../lib/searchPresentation";
  import Icon from "./Icon.svelte";
  import SearchBar from "./SearchBar.svelte";

  let filtersOpen = $state(false);
  const searchable = $derived(hasSearchChrome($mode.mode));
  const showFilters = $derived($mode.mode !== "settings" && $mode.mode !== "stats");
  const ranked = $derived(["search", "tag", "similar", "byimage"].includes($mode.mode));
  // "/" focuses search from any view; the desktop rail has no Search item.
  async function focusSearch(event: KeyboardEvent) {
    if (event.key !== "/" || event.ctrlKey || event.metaKey || event.altKey) return;
    const target = event.target instanceof HTMLElement ? event.target : null;
    if (target?.closest("input, textarea, select, [contenteditable], [aria-modal=true]")) return;
    event.preventDefault();
    if (!searchable) setLibrary();
    await tick();
    document.querySelector<HTMLInputElement>("#atelier-search")?.focus();
  }

  const control =
    "inline-flex h-11 sm:h-9 items-center gap-1.5 px-2.5 border border-line rounded-[9px] bg-surface text-ink-2 text-[13px]";
</script>

<svelte:window onkeydown={focusSearch} />

<!-- One bar for search, filters and Upload. Views without search show their title here.
     The bar scrolls away while the Blend panel or the phone filter panel is open. -->
<header class="top-bar {($blendDraft.open && searchable) || filtersOpen ? '' : 'sticky top-0'} z-20 flex flex-wrap items-center gap-2 px-2 sm:px-4 py-2 bg-bg/90 backdrop-blur">
  {#if searchable}
    <SearchBar />
  {:else}
    <div class="flex-1 min-w-0 flex items-center gap-3 min-h-11 px-2">
      {#if $mode.mode === "collection"}
        <button class="text-sm text-accent min-h-11 cursor-pointer shrink-0" onclick={setCollections}>← Collections</button>
      {/if}
      <h1 class="font-display m-0 text-[20px] font-semibold leading-tight truncate">{$headline}</h1>
    </div>
  {/if}

  {#if showFilters}
    <button
      type="button"
      class="{control} sm:hidden cursor-pointer"
      aria-label="Filters"
      aria-expanded={filtersOpen}
      aria-controls="filter-options"
      onclick={() => (filtersOpen = !filtersOpen)}
    >
      <Icon name="sort" class="w-[18px] h-[18px]" />
    </button>
    <div id="filter-options" data-filter-options class="filter-options items-center gap-2" class:expanded={filtersOpen}>
      {#if $mode.mode === "library" || $mode.mode === "search"}
        <select
          data-library-media
          bind:value={$libraryMedia}
          aria-label={$mode.mode === "search" ? "Filter search media" : "Filter library media"}
          class="{control} font-medium cursor-pointer"
        >
          <option value="all">Images + videos</option>
          <option value="images">Images only</option>
          <option value="videos">Videos only</option>
        </select>
      {/if}
      {#if $mode.mode === "library"}
        <select data-library-sort bind:value={$librarySort} aria-label="Sort library" class="{control} font-medium cursor-pointer">
          <option value="random">Random</option>
          <option value="newest">Recently added</option>
          <option value="captured">Date taken</option>
        </select>
      {/if}
      <label class="{control} cursor-pointer" title={$includeNSFW ? "NSFW items are shown" : "NSFW items are hidden"}>
        <input type="checkbox" data-nsfw-toggle bind:checked={$includeNSFW} class="w-4 h-4 accent-accent" />
        <span>{$includeNSFW ? "NSFW: Shown" : "NSFW: Hidden"}</span>
      </label>
      {#if ranked}
        <p class="sr-only">{$mode.mode === "search" ? "Sort is" : "Type and sort are"} available in Library only.</p>
      {/if}
    </div>
  {/if}

  <button
    type="button"
    data-upload-trigger
    onclick={openUpload}
    aria-label="Upload"
    class="ml-auto inline-flex items-center gap-1.5 h-11 sm:h-9 px-3 bg-ink text-white rounded-[9px] text-sm font-semibold cursor-pointer"
  >
    <Icon name="upload" class="w-4 h-4" />
    <span class="hidden md:inline">Upload</span>
  </button>

  {#if showFilters}
    <p data-filter-summary class="basis-full m-0 px-2 text-[12px] text-muted sm:sr-only">
      {filterSummary($mode.mode, $libraryMedia, $librarySort, $includeNSFW)}
    </p>
  {/if}
</header>

<style>
  .filter-options {
    display: none;
    order: 10;
    flex-basis: 100%;
    flex-wrap: wrap;
  }
  .filter-options.expanded {
    display: flex;
  }
  @media (min-width: 640px) {
    .filter-options {
      display: flex;
      order: 0;
      flex-basis: auto;
      flex-wrap: nowrap;
    }
  }
</style>
