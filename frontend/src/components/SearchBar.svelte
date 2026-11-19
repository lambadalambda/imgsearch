<script lang="ts">
  import { untrack } from "svelte";
  import { mode, setLibrary, setQuery, submitBlend, blendDraft, resetBlendDraft } from "../lib/stores";
  import Icon from "./Icon.svelte";

  let pickerEl: HTMLInputElement;

  let inputEl: HTMLInputElement | undefined = $state();

  // Mirror URL-driven text searches, but retain unsent input in an open Blend.
  // Only mode changes should run this effect.
  $effect(() => {
    const current = $mode;
    untrack(() => {
      if ($blendDraft.open) return;
      if (
        current.mode === "search" &&
        current.query !== undefined &&
        current.query !== $blendDraft.searchValue
      ) {
        $blendDraft.searchValue = current.query;
      } else if (current.mode !== "search" && $blendDraft.searchValue !== "") {
        $blendDraft.searchValue = "";
      }
    });
  });

  function submit(event: SubmitEvent) {
    event.preventDefault();
    const next = $blendDraft.searchValue.trim();
    if (next) {
      setQuery(next);
    } else {
      setLibrary();
    }
    inputEl?.blur();
  }

  function clear() {
    $blendDraft.searchValue = "";
    setLibrary();
    inputEl?.focus();
  }

  let dragOver = $state(false);
  $effect(() => {
    const urls = $blendDraft.references.map(ref => ref.file ? URL.createObjectURL(ref.file) : ref.previewUrl ?? "");
    previews = urls;
    return () => urls.forEach((url) => { if (url.startsWith("blob:")) URL.revokeObjectURL(url); });
  });
  let previews = $state<string[]>([]);

  function applyBlend(event?: SubmitEvent) {
    event?.preventDefault();
    try {
      submitBlend($blendDraft.references, $blendDraft.steering, $blendDraft.textWeight);
      $blendDraft.error = "";
    } catch (cause) {
      $blendDraft.error = cause instanceof Error ? cause.message : String(cause);
    }
  }

  function addReferences(files: (File | Blob)[]) {
    if (!files.length) return;
    const next = [...$blendDraft.references, ...files.map(file => ({ file, name: file instanceof File ? file.name : "pasted image" }))];
    if (next.length > 8) { $blendDraft.error = "Choose up to 8 reference images."; return; }
    if (next.reduce((sum, ref) => sum + (ref.file?.size ?? 0), 0) > 64 * 1024 * 1024) {
      $blendDraft.error = "Reference images must total 64 MiB or less."; return;
    }
    const initialSingle = !$blendDraft.open && next.length === 1;
    $blendDraft.references = next;
    $blendDraft.open = true;
    $blendDraft.error = "";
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
    if (event.key !== "Escape" || event.isComposing || !$blendDraft.searchValue) return;
    event.preventDefault();
    event.stopPropagation();
    clear();
  }
</script>

<div
  class="px-5 sm:px-9 pt-1 sm:pt-4 pb-1 {$blendDraft.open ? "" : "sticky top-0"} z-20 bg-bg/85 backdrop-blur supports-[backdrop-filter]:bg-bg/75"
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
      bind:value={$blendDraft.searchValue}
      onkeydown={handleKeydown}
      class="flex-1 min-w-0 bg-transparent border-0 outline-none text-ink text-base leading-[1.4] py-1 placeholder:text-muted-2"
    />
    {#if $blendDraft.searchValue}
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
      onclick={() => pickerEl.click()}>{$blendDraft.open ? "Add images" : "Search by image"}</button
    >
  </form>
  {#if $blendDraft.error && !$blendDraft.open}
    <p role="status" class="mx-auto max-w-[920px] mt-2 text-sm text-bad">{$blendDraft.error}</p>
  {/if}
  {#if $blendDraft.open}
    <form onsubmit={applyBlend} onpaste={handlePaste} ondragover={handleDragOver} ondrop={handleDrop}
      class="mx-auto max-w-[920px] max-h-[60dvh] overflow-y-auto mt-2 p-3 bg-surface border border-line rounded-2xl shadow-card" aria-label="Blend search">
      <div class="flex items-center justify-between gap-2">
        <h2 class="text-sm font-semibold">Blend</h2>
        <button type="button" class="min-h-11 px-3 text-sm text-muted cursor-pointer" onclick={() => { resetBlendDraft(); setLibrary(); }}>Cancel Blend</button>
      </div>
      <p class="text-xs text-muted">1–8 references, up to 64 MiB total. Use steers toward a reference. Avoid steers away. Uploaded references are not added to your library.</p>
      <button type="button" class="min-h-11 text-sm text-accent cursor-pointer" onclick={setLibrary}>Browse Library to add more</button>
      <div class="flex flex-wrap gap-2 my-2">
        {#each $blendDraft.references as reference, i}
          <div class="relative">
            <img data-blend-preview src={previews[i]} alt={reference.name} class="w-20 h-20 object-cover rounded-lg border border-line" />
            {#if reference.mediaType === "video"}<p class="text-xs text-muted">Uses this video frame</p>{/if}
            <select aria-label={`Reference ${i + 1} role`} value={reference.role ?? "use"}
              class="w-full min-h-11 mt-1 rounded-lg border border-line bg-bg text-ink"
              onchange={(event) => { $blendDraft.references = $blendDraft.references.map((ref, index) => index === i ? { ...ref, role: event.currentTarget.value as "use" | "avoid" } : ref); $blendDraft.error = ""; }}>
              <option value="use">Use</option><option value="avoid">Avoid</option>
            </select>
            <button type="button" aria-label={`Remove reference ${i + 1}`} class="absolute right-0 top-0 w-11 h-11 rounded-lg bg-surface/90 text-ink cursor-pointer" onclick={() => { $blendDraft.references = $blendDraft.references.filter((_, index) => index !== i); $blendDraft.error = ""; }}>×</button>
          </div>
        {/each}
      </div>
      <label for="blend-text" class="block text-sm">Steering text <span class="text-muted">(optional)</span></label>
      <input id="blend-text" type="text" bind:value={$blendDraft.steering} placeholder="For example, warm evening light" class="w-full min-h-11 px-3 mt-1 border border-line rounded-lg bg-bg text-ink" />
      <label for="blend-balance" class="block mt-3 text-sm">Images / Text balance</label>
      <div class="flex justify-between text-xs text-muted"><span>Images</span><span>Text {Math.round($blendDraft.textWeight * 100)}%</span></div>
      <input id="blend-balance" type="range" min="0" max="1" step="0.05" bind:value={$blendDraft.textWeight} disabled={!$blendDraft.steering.trim()} aria-valuetext={`${Math.round((1 - $blendDraft.textWeight) * 100)}% images, ${Math.round($blendDraft.textWeight * 100)}% text`} class="w-full min-h-11 accent-accent" />
      <p class="text-xs text-muted">{$blendDraft.steering.trim() ? "Balance applies to the image group and text." : "Add text to enable the balance control. Only images are used now."}</p>
      {#if $blendDraft.references.length && !$blendDraft.references.some(ref => ref.role !== "avoid") && !$blendDraft.steering.trim()}<p class="text-sm text-muted">Add a Use reference or text before applying Blend.</p>{/if}
      <p role="status" class="text-sm text-bad">{$blendDraft.error}</p>
      <button type="submit" disabled={!$blendDraft.references.length || (!$blendDraft.references.some(ref => ref.role !== "avoid") && !$blendDraft.steering.trim())} class="min-h-11 px-4 mt-2 rounded-full bg-accent-soft text-accent font-semibold cursor-pointer disabled:opacity-50">{$mode.mode === "byimage" ? "Apply Blend" : "Search Blend"}</button>
    </form>
  {/if}
</div>
