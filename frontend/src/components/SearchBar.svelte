<script lang="ts">
  import { tick } from "svelte";
  import { mode, queryImage, setLibrary, setQuery, submitBlend, blendDraft, blendChanges, type BlendRole } from "../lib/stores";
  import Icon from "./Icon.svelte";

  const MAX_REFERENCES = 8;
  const MAX_UPLOAD_BYTES = 64 * 1024 * 1024;
  const POPOVER_WIDTH_PX = 256;

  let pickerEl: HTMLInputElement;
  let formEl: HTMLFormElement | undefined = $state();
  let inputEl: HTMLInputElement | undefined = $state();

  // References sit in the search field as thumbnails. With references, the
  // text steers the Blend; without them it is a plain text search.
  const hasReferences = $derived($blendDraft.references.length > 0);
  const applied = $derived($mode.mode === "byimage" && $queryImage !== null);
  // "Update results" shows when submitting would change what the results show.
  const needsUpdate = $derived(hasReferences && (!applied || $blendChanges.count > 0));

  // Follows the reference list only, so typing does not recreate file previews.
  const references = $derived($blendDraft.references);
  let previews = $state<string[]>([]);
  $effect(() => {
    const urls = references.map((ref) => (ref.file ? URL.createObjectURL(ref.file) : ref.previewUrl ?? ""));
    previews = urls;
    return () => urls.forEach((url) => { if (url.startsWith("blob:")) URL.revokeObjectURL(url); });
  });

  function applyBlend(): boolean {
    try {
      submitBlend($blendDraft.references, $blendDraft.text, $blendDraft.textWeight);
      return true;
    } catch (cause) {
      $blendDraft.error = cause instanceof Error ? cause.message : String(cause);
      return false;
    }
  }

  function submit(event: SubmitEvent) {
    event.preventDefault();
    openKey = undefined;
    if (hasReferences) {
      // Keep the keyboard open when the user must add text or a reference.
      if (!applyBlend()) return;
    } else {
      const next = $blendDraft.text.trim();
      $blendDraft.error = "";
      if (next) setQuery(next);
      else setLibrary();
    }
    inputEl?.blur();
  }

  function clear() {
    $blendDraft.text = "";
    // With references the cleared text is one more unsent edit.
    if (!hasReferences) setLibrary();
    inputEl?.focus();
  }

  function addReferences(files: (File | Blob)[]) {
    if (!files.length) return;
    const next = [...$blendDraft.references, ...files.map((file) => ({ file, name: file instanceof File ? file.name : "pasted image" }))];
    if (next.length > MAX_REFERENCES) { $blendDraft.error = "Choose up to 8 reference images."; return; }
    if (next.reduce((sum, ref) => sum + (ref.file?.size ?? 0), 0) > MAX_UPLOAD_BYTES) {
      $blendDraft.error = "Reference images must total 64 MiB or less."; return;
    }
    // One image into a field with no references is "search by this image": it
    // replaces the text query and runs at once. While a Blend is applied, a new
    // image is a draft edit like any other.
    const searchNow = !hasReferences && !applied && next.length === 1;
    $blendDraft.references = next;
    $blendDraft.error = "";
    if (searchNow) {
      $blendDraft.text = "";
      applyBlend();
    }
  }

  function imageFilesFrom(transfer: DataTransfer | null): File[] {
    if (!transfer) return [];
    const files = Array.from(transfer.files ?? []).filter((file) => file.type.startsWith("image/"));
    if (files.length) return files;
    return Array.from(transfer.items ?? [])
      .filter((item) => item.kind === "file" && item.type.startsWith("image/"))
      .map((item) => item.getAsFile()).filter((file): file is File => !!file);
  }

  function handlePaste(event: ClipboardEvent) {
    const files = imageFilesFrom(event.clipboardData);
    if (!files.length) return;
    event.preventDefault();
    addReferences(files);
  }

  let dragOver = $state(false);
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
    if (event.key !== "Escape" || event.isComposing || !$blendDraft.text) return;
    event.preventDefault();
    event.stopPropagation();
    clear();
  }

  // One reference's details: a larger preview, its role and Remove. The open
  // reference is tracked by identity, so it stays correct when others change.
  const keyOf = (ref: { imageId?: number; file?: File | Blob }) => ref.imageId ?? ref.file;
  let openKey = $state.raw<number | File | Blob | undefined>(undefined);
  let popoverLeft = $state(0);
  let popoverEl: HTMLElement | undefined = $state();
  const openIndex = $derived(openKey === undefined ? -1 : references.findIndex((ref) => keyOf(ref) === openKey));
  const openReference = $derived(openIndex < 0 ? undefined : references[openIndex]);
  const chipAt = (index: number) => formEl?.querySelectorAll<HTMLElement>("[data-blend-chip]")[index];

  async function toggleReference(index: number, chip: HTMLElement) {
    if (openIndex === index) { openKey = undefined; return; }
    const form = formEl?.getBoundingClientRect();
    const left = chip.getBoundingClientRect().left - (form?.left ?? 0);
    // Keep the popover inside the viewport on phones.
    popoverLeft = Math.max(0, Math.min(left, window.innerWidth - POPOVER_WIDTH_PX - 8 - (form?.left ?? 0)));
    openKey = keyOf(references[index]);
    await tick();
    // The popover is at the end of the form: bring keyboard focus to it.
    popoverEl?.querySelector<HTMLElement>('[aria-pressed="true"]')?.focus();
  }

  function setRole(index: number, role: BlendRole) {
    $blendDraft.references = references.map((ref, i) => (i === index ? { ...ref, role } : ref));
    $blendDraft.error = "";
  }

  function remove(index: number) {
    $blendDraft.references = references.filter((_, i) => i !== index);
    $blendDraft.error = "";
    openKey = undefined;
    inputEl?.focus();
  }

  function closeWhenFocusLeaves(event: FocusEvent) {
    const next = event.relatedTarget instanceof Element ? event.relatedTarget : null;
    if (next && !next.closest("[data-blend-popover], [data-blend-chip]")) openKey = undefined;
  }

  $effect(() => {
    if (openKey === undefined) return;
    if (!openReference) { openKey = undefined; return; }
    const index = openIndex;
    const onPointerDown = (event: PointerEvent) => {
      if (event.target instanceof Element && event.target.closest("[data-blend-popover], [data-blend-chip]")) return;
      openKey = undefined;
    };
    const onKey = (event: KeyboardEvent) => {
      if (event.key !== "Escape") return;
      event.stopPropagation();
      openKey = undefined;
      chipAt(index)?.focus();
    };
    document.addEventListener("pointerdown", onPointerDown, true);
    window.addEventListener("keydown", onKey, true);
    return () => {
      document.removeEventListener("pointerdown", onPointerDown, true);
      window.removeEventListener("keydown", onKey, true);
    };
  });

  const roleLabel = (role: BlendRole | undefined) => (role === "avoid" ? "Less like this" : "More like this");
  const roleBtn = "min-h-9 px-2 rounded-lg border text-[12.5px] font-medium cursor-pointer";
</script>

<!-- Rendered inside the top bar. Images can be chosen, pasted or dropped.
     A phone has no room for references beside the text, so they and the
     submit button take a second row there while references exist. -->
<form
  bind:this={formEl}
  onpaste={handlePaste}
  data-search-form
  class="relative flex-1 min-w-0 sm:min-w-[260px] max-w-[820px] min-h-11 sm:min-h-0 sm:h-10 flex flex-wrap sm:flex-nowrap items-center gap-x-1 pl-2.5 pr-1 bg-surface border rounded-[10px] focus-within:border-ink {dragOver
    ? 'border-accent border-dashed'
    : 'border-line'}"
  onsubmit={submit}
  ondragover={handleDragOver}
  ondragleave={() => (dragOver = false)}
  ondrop={handleDrop}
>
  <Icon name="search" class="w-[18px] h-[18px] shrink-0 text-muted-2" />
  {#if hasReferences}
    <div data-blend-references role="group" aria-label="Reference images" class="scroll-x-soft flex items-center gap-1 overflow-x-auto py-1 order-last flex-1 min-w-0 sm:order-none sm:flex-none sm:shrink-0 sm:max-w-[55%]">
      {#each $blendDraft.references as reference, i (i)}
        {@const avoid = reference.role === "avoid"}
        {@const pending = $blendChanges.pending[i]}
        <button
          type="button"
          data-blend-chip
          data-blend-role={avoid ? "avoid" : "use"}
          data-blend-pending={pending ? "true" : undefined}
          aria-label={`Reference ${i + 1}: ${roleLabel(reference.role)}, ${reference.name}${pending ? ", not applied yet" : ""}`}
          aria-haspopup="dialog"
          aria-expanded={openIndex === i}
          title={`${roleLabel(reference.role)}: ${reference.name}${pending ? " (not applied yet)" : ""}`}
          onclick={(event) => toggleReference(i, event.currentTarget)}
          class="relative shrink-0 w-8 h-8 rounded-[7px] overflow-hidden border-2 cursor-pointer {avoid ? 'border-bad' : 'border-moss'} {pending ? 'border-dashed' : ''}"
        >
          <img data-blend-preview src={previews[i]} alt="" class="w-full h-full object-cover {avoid ? 'grayscale' : ''}" />
          <span aria-hidden="true" class="absolute right-0 bottom-0 grid place-items-center w-3 h-3 rounded-tl text-[10px] leading-none font-bold text-white {avoid ? 'bg-bad' : 'bg-moss'}">{avoid ? "−" : "+"}</span>
        </button>
      {/each}
    </div>
  {/if}
  <input
    id="atelier-search"
    bind:this={inputEl}
    type="text"
    enterkeyhint="search"
    role="searchbox"
    aria-label={hasReferences ? "Search text to steer the reference images" : "Search library"}
    autocomplete="off"
    placeholder={hasReferences ? "Add words to steer…" : "Search descriptions…"}
    bind:value={$blendDraft.text}
    oninput={() => { if ($blendDraft.error) $blendDraft.error = ""; }}
    onkeydown={handleKeydown}
    class="flex-1 min-w-0 h-11 sm:h-full bg-transparent border-0 outline-none text-ink text-base sm:text-sm placeholder:text-muted-2"
  />
  {#if $blendDraft.text}
    <button type="button" class="inline-grid place-items-center shrink-0 w-11 h-11 sm:w-9 sm:h-9 text-muted rounded-lg cursor-pointer hover:bg-bg-2 hover:text-ink" aria-label="Clear search" onclick={clear}>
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
      addReferences(Array.from(pickerEl.files ?? []).filter((file) => file.type.startsWith("image/")));
      pickerEl.value = "";
    }}
  />
  <button
    type="button"
    class="shrink-0 inline-flex items-center justify-center gap-1.5 h-11 min-w-11 sm:h-8 sm:min-w-0 px-2.5 rounded-lg text-[13px] text-muted cursor-pointer hover:bg-bg-2 hover:text-ink"
    aria-label={hasReferences ? "Add images" : "Search by image"}
    title="Search by image: choose, paste or drop"
    onclick={() => pickerEl.click()}
  >
    <Icon name="image" class="w-[17px] h-[17px]" />
    <span class="hidden lg:inline {hasReferences ? 'lg:hidden' : ''}">Image</span>
  </button>
  {#if hasReferences}
    <!-- Phones: references and the submit button go to a second row. -->
    <span class="order-[9998] basis-full h-0 sm:hidden"></span>
    <button
      type="submit"
      data-blend-submit
      class="order-last sm:order-none shrink-0 h-9 sm:h-8 px-3 mb-1 sm:mb-0 rounded-lg text-[13px] font-semibold whitespace-nowrap cursor-pointer {needsUpdate ? 'bg-accent text-white' : 'bg-bg-2 text-ink'}"
    >
      {#if needsUpdate}
        Update<span class="hidden sm:inline">&nbsp;results</span>{$blendChanges.count ? ` (${$blendChanges.count})` : ""}
      {:else}
        Search
      {/if}
    </button>
  {/if}

  {#if openReference}
    {@const index = openIndex}
    <div
      bind:this={popoverEl}
      onfocusout={closeWhenFocusLeaves}
      data-blend-popover
      role="dialog"
      aria-label={`Reference ${index + 1}`}
      class="absolute top-[calc(100%+6px)] z-30 p-3 bg-surface border border-line-2 rounded-xl shadow-elev text-ink"
      style:left={`${popoverLeft}px`}
      style:width={`${POPOVER_WIDTH_PX}px`}
    >
      <div class="flex gap-3">
        <img src={previews[index]} alt="" class="w-[72px] h-[72px] shrink-0 rounded-lg object-cover bg-bg-2" />
        <div class="min-w-0 text-[12.5px]">
          <p class="m-0 font-medium line-clamp-2 [-webkit-box-orient:vertical] overflow-hidden [overflow-wrap:anywhere]">{openReference.name}</p>
          {#if openReference.mediaType === "video"}<p class="m-0 mt-1 text-muted">Uses this video frame</p>{/if}
          {#if $blendChanges.pending[index]}<p class="m-0 mt-1 text-accent">Not applied yet</p>{/if}
        </div>
      </div>
      <div role="group" aria-label={`Reference ${index + 1} role`} class="grid grid-cols-2 gap-1.5 mt-3">
        <button type="button" aria-pressed={openReference.role !== "avoid"} onclick={() => setRole(index, "use")}
          class="{roleBtn} {openReference.role !== 'avoid' ? 'bg-moss border-moss text-white' : 'border-line-2'}">More like this</button>
        <button type="button" aria-pressed={openReference.role === "avoid"} onclick={() => setRole(index, "avoid")}
          class="{roleBtn} {openReference.role === 'avoid' ? 'bg-bad border-bad text-white' : 'border-line-2'}">Less like this</button>
      </div>
      <button type="button" aria-label={`Remove reference ${index + 1}`} onclick={() => remove(index)}
        class="{roleBtn} w-full mt-1.5 border-line-2 hover:border-ink">Remove</button>
    </div>
  {/if}
</form>
