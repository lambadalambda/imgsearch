<script lang="ts">
  import { untrack } from "svelte";
  import { mode, setLibrary, setQuery, setBlend, queryImage } from "../lib/stores";
  import Icon from "./Icon.svelte";

  let value = $state($mode.mode === "search" ? ($mode.query ?? "") : "");
  let pickerEl: HTMLInputElement;

  let inputEl: HTMLInputElement | undefined = $state();

  // Keep the input mirrored to URL-driven mode changes (back/forward) without
  // creating a cycle: depend on $mode here, but read/write `value` inside
  // untrack so the effect only re-runs when mode changes.
  $effect(() => {
    const current = $mode;
    untrack(() => {
      if (
        current.mode === "search" &&
        current.query !== undefined &&
        current.query !== value
      ) {
        value = current.query;
      } else if (current.mode !== "search" && value !== "") {
        value = "";
      }
    });
  });

  function submit(event: SubmitEvent) {
    event.preventDefault();
    const next = value.trim();
    if (next) {
      setQuery(next);
    } else {
      setLibrary();
    }
    inputEl?.blur();
  }

  function clear() {
    value = "";
    setLibrary();
    inputEl?.focus();
  }

  let dragOver = $state(false);
  let references = $state<(File | Blob)[]>([]);
  let steering = $state("");
  let textWeight = $state(0.5);
  let blendOpen = $state(false);
  let error = $state("");
  let previews = $state<string[]>([]);

  $effect(() => {
    const current = $mode;
    const submitted = $queryImage;
    untrack(() => {
      references = current.mode === "byimage" && submitted ? [...submitted.files] : [];
      steering = current.mode === "byimage" && submitted ? submitted.text : "";
      textWeight = current.mode === "byimage" && submitted ? submitted.textWeight : 0.5;
      blendOpen = current.mode === "byimage";
      error = "";
    });
  });

  $effect(() => {
    const urls = references.map(file => URL.createObjectURL(file));
    previews = urls;
    return () => urls.forEach(url => URL.revokeObjectURL(url));
  });

  function applyBlend(event?: SubmitEvent) {
    event?.preventDefault();
    try {
      setBlend(references, steering, textWeight);
      error = "";
    } catch (cause) {
      error = cause instanceof Error ? cause.message : String(cause);
    }
  }

  function addReferences(files: (File | Blob)[]) {
    if (!files.length) return;
    const next = [...references, ...files];
    if (next.length > 8) { error = "Choose up to 8 reference images."; return; }
    if (next.reduce((sum, file) => sum + file.size, 0) > 64 * 1024 * 1024) {
      error = "Reference images must total 64 MiB or less."; return;
    }
    const initialSingle = !blendOpen && next.length === 1;
    references = next;
    blendOpen = true;
    error = "";
    if (initialSingle) applyBlend();
  }

  function imageFilesFrom(transfer: DataTransfer | null): File[] {
    if (!transfer) return [];
    const files = Array.from(transfer.files ?? []).filter(file => file.type.startsWith("image/"));
    if (files.length) return files;
    return Array.from(transfer.items ?? [])
      .filter(item => item.kind === "file" && item.type.startsWith("image/"))
      .map(item => item.getAsFile()).filter((file): file is File => !!file);
  }

  function handlePaste(event: ClipboardEvent) {
    const files = imageFilesFrom(event.clipboardData);
    if (!files.length) return;
    event.preventDefault();
    addReferences(files);
  }

  function handleDragOver(event: DragEvent) {
    if (!event.dataTransfer?.types?.includes("Files")) return;
    event.preventDefault();
    dragOver = true;
  }

  function handleDrop(event: DragEvent) {
    dragOver = false;
    const files = imageFilesFrom(event.dataTransfer);
    if (!files.length) return;
    event.preventDefault();
    addReferences(files);
  }

  function handleKeydown(event: KeyboardEvent) {
    if (event.key !== "Escape" || event.isComposing || !value) return;
    event.preventDefault();
    event.stopPropagation();
    clear();
  }
</script>

<div
  class="px-5 sm:px-9 pt-1 sm:pt-4 pb-1 sticky top-0 z-20 bg-bg/85 backdrop-blur supports-[backdrop-filter]:bg-bg/75"
>
  <form
    onpaste={handlePaste}
    data-search-form
    class="relative mx-auto max-w-[920px] flex items-center gap-1 pl-10 pr-1 py-0.5 bg-surface border rounded-full shadow-card transition-[border-color,box-shadow] duration-150 ease-soft focus-within:border-accent/40 focus-within:[box-shadow:0_1px_2px_rgba(40,30,18,0.05),0_0_0_3px_color-mix(in_oklab,var(--color-accent)_16%,transparent_84%)] {dragOver
      ? 'border-accent border-dashed'
      : 'border-line-2'}"
    onsubmit={submit}
    ondragover={handleDragOver}
    ondragleave={() => (dragOver = false)}
    ondrop={handleDrop}
  >
    <span
      class="absolute left-[18px] top-1/2 -translate-y-1/2 text-muted-2 pointer-events-none"
      aria-hidden="true"
    >
      <Icon name="search" class="w-[18px] h-[18px]" />
    </span>
    <input
      id="atelier-search"
      bind:this={inputEl}
      type="text"
      enterkeyhint="search"
      role="searchbox"
      aria-label="Search library"
      autocomplete="off"
      placeholder="Search descriptions…"
      bind:value
      onkeydown={handleKeydown}
      class="flex-1 min-w-0 bg-transparent border-0 outline-none text-ink text-base leading-[1.4] py-1 placeholder:text-muted-2"
    />
    {#if value}
      <button
        type="button"
        class="inline-grid place-items-center w-11 h-11 bg-transparent border-0 text-muted rounded-full cursor-pointer transition-colors duration-100 ease-soft hover:bg-bg-2 hover:text-ink"
        aria-label="Clear search"
        onclick={clear}
      >
        <Icon name="close" class="w-[14px] h-[14px]" />
      </button>
    {/if}
    <input
      bind:this={pickerEl}
      type="file"
      accept="image/*"
      multiple
      aria-label="Choose image to search"
      class="hidden"
      onchange={() => {
        addReferences(Array.from(pickerEl.files ?? []).filter(file => file.type.startsWith("image/")));
        pickerEl.value = "";
      }}
    />
    <button
      type="button"
      class="shrink-0 min-h-11 px-3 rounded-full text-xs sm:text-sm text-accent font-semibold bg-accent-soft cursor-pointer"
      onclick={() => pickerEl.click()}>{blendOpen ? "Add images" : "Search by image"}</button
    >
  </form>
  {#if error && !blendOpen}
    <p role="status" class="mx-auto max-w-[920px] mt-2 text-sm text-bad">{error}</p>
  {/if}
  {#if blendOpen}
    <form onsubmit={applyBlend} onpaste={handlePaste} ondragover={handleDragOver} ondrop={handleDrop}
      class="mx-auto max-w-[920px] max-h-[60dvh] overflow-y-auto mt-2 p-3 bg-surface border border-line rounded-2xl shadow-card" aria-label="Blend search">
      <div class="flex items-center justify-between gap-2">
        <h2 class="text-sm font-semibold">Blend</h2>
        <button type="button" class="min-h-11 px-3 text-sm text-muted cursor-pointer" onclick={() => { blendOpen = false; references = []; setLibrary(); }}>Cancel Blend</button>
      </div>
      <p class="text-xs text-muted">1–8 images, up to 64 MiB total. Images share equal weight. Not added to your library.</p>
      <div class="flex flex-wrap gap-2 my-2">
        {#each references as reference, i}
          <div class="relative">
            <img data-blend-preview src={previews[i]} alt={reference instanceof File ? reference.name : `Reference ${i + 1}`} class="w-20 h-20 object-cover rounded-lg border border-line" />
            <button type="button" aria-label={`Remove reference ${i + 1}`} class="absolute right-0 top-0 w-11 h-11 rounded-lg bg-surface/90 text-ink cursor-pointer" onclick={() => { references = references.filter((_, index) => index !== i); error = ""; }}>×</button>
          </div>
        {/each}
      </div>
      <label for="blend-text" class="block text-sm">Steering text <span class="text-muted">(optional)</span></label>
      <input id="blend-text" type="text" bind:value={steering} placeholder="For example, warm evening light" class="w-full min-h-11 px-3 mt-1 border border-line rounded-lg bg-bg text-ink" />
      <label for="blend-balance" class="block mt-3 text-sm">Images / Text balance</label>
      <div class="flex justify-between text-xs text-muted"><span>Images</span><span>Text {Math.round(textWeight * 100)}%</span></div>
      <input id="blend-balance" type="range" min="0" max="1" step="0.05" bind:value={textWeight} disabled={!steering.trim()} aria-valuetext={`${Math.round((1 - textWeight) * 100)}% images, ${Math.round(textWeight * 100)}% text`} class="w-full min-h-11 accent-accent" />
      <p class="text-xs text-muted">{steering.trim() ? "Balance applies to the image group and text." : "Add text to enable the balance control. Only images are used now."}</p>
      <p role="status" class="text-sm text-bad">{error}</p>
      <button type="submit" disabled={!references.length} class="min-h-11 px-4 mt-2 rounded-full bg-accent-soft text-accent font-semibold cursor-pointer disabled:opacity-50">{$mode.mode === "byimage" ? "Apply Blend" : "Search Blend"}</button>
    </form>
  {/if}
</div>
