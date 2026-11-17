<script lang="ts">
  import {
    bumpDataEpoch,
    closeUpload,
    getMode,
    setLibrary,
    uploadOpen,
  } from "../lib/stores";
  import { ApiError, uploadFiles } from "../lib/api";
  import {
    UPLOAD_ACCEPT,
    candidateKey,
    collectDroppedCandidates,
    isHiddenPath,
    isSupportedMediaFile,
    outcomesForBatch,
    planUploadBatches,
    uploadLimitFor,
    type UploadCandidate,
  } from "../lib/uploadQueue";
  import { formatBytes } from "../lib/utils";
  import type { UploadEntry } from "../lib/types";
  import { focusTrap } from "../lib/focus";
  import Icon from "./Icon.svelte";

  type RowState = "pending" | "uploading" | "created" | "duplicate" | "failed";

  const NOTHING_SUPPORTED = "Nothing to upload: no supported images or videos were found.";

  interface Row extends UploadCandidate {
    /** Monotonic per-row id so keyed rendering survives removals. */
    id: number;
    state: RowState;
    message?: string;
    entry?: UploadEntry;
  }

  let rows = $state<Row[]>([]);
  let uploading = $state(false);
  let readingFolder = $state(false);
  let session = 0;
  let dragOver = $state(false);
  let error = $state<string | null>(null);
  let notice = $state<string | null>(null);
  let progress = $state<{ done: number; total: number } | null>(null);
  let summary = $state<{ created: number; duplicates: number; failed: number } | null>(
    null,
  );
  let inputEl: HTMLInputElement | undefined = $state();
  let folderInputEl: HTMLInputElement | undefined = $state();
  let nextRowId = 0;
  let controller: AbortController | null = null;

  function close(): void {
    // Closing mid-run cancels it: an unbounded import must not trap the user.
    session += 1;
    readingFolder = false;
    controller?.abort();
    closeUpload();
    rows = [];
    summary = null;
    error = null;
    notice = null;
    progress = null;
    dragOver = false;
  }

  $effect(() => {
    if ($uploadOpen) {
      document.body.classList.add("modal-open");
    } else {
      document.body.classList.remove("modal-open");
    }
    return () => document.body.classList.remove("modal-open");
  });

  function onKey(event: KeyboardEvent): void {
    // Escape only closes from the keyboard when nothing is running; during a run
    // the explicit Cancel buttons are the way out.
    if (event.key === "Escape" && $uploadOpen && !uploading) close();
  }

  function addCandidates(incoming: UploadCandidate[], emptyMessage?: string): void {
    if (uploading || readingFolder) return;
    notice = null;
    error = null;
    summary = null;
    // Unsupported and hidden files (".DS_Store", "._IMG.JPG") never enter the
    // queue; the server still validates everything it receives.
    const supported = incoming.filter(
      (candidate) => isSupportedMediaFile(candidate.file) && !isHiddenPath(candidate.path),
    );
    const rejected = incoming.length - supported.length;
    // Rows in flight are left alone; a re-selected failed file is queued again
    // instead of being counted as already present.
    const queued = new Map(
      rows.filter((row) => row.state !== "uploading").map((row) => [candidateKey(row), row]),
    );
    let skipped = 0;
    let revived = 0;
    const merged = rows.filter((row) => row.state !== "uploading");
    for (const candidate of supported) {
      const key = candidateKey(candidate);
      const existing = queued.get(key);
      if (existing?.state === "failed") {
        const revivedRow: Row = { ...existing, state: "pending", message: undefined };
        merged[merged.indexOf(existing)] = revivedRow;
        queued.set(key, revivedRow);
        revived += 1;
        continue;
      }
      if (existing) {
        skipped += 1;
        continue;
      }
      const row: Row = { ...candidate, id: nextRowId++, state: "pending" };
      queued.set(key, row);
      merged.push(row);
    }
    rows = merged;
    const notes: string[] = [];
    if (rejected > 0) {
      notes.push(`${rejected} unsupported ${rejected === 1 ? "file was" : "files were"} skipped`);
    }
    if (skipped > 0) notes.push(`${skipped} already queued`);
    if (revived > 0) notes.push(`${revived} ready to retry`);
    notice = notes.length > 0 ? notes.join(" · ") : null;
    if (supported.length === 0 && emptyMessage) error = emptyMessage;
  }

  function addFiles(files: FileList | File[]): void {
    addCandidates(Array.from(files).map((file) => ({ file, path: file.name })));
  }

  function removeRow(id: number): void {
    if (uploading || readingFolder) return;
    rows = rows.filter((row) => row.id !== id);
  }

  function pickClick(): void {
    inputEl?.click();
  }

  function pickFolderClick(): void {
    folderInputEl?.click();
  }

  function onPick(event: Event): void {
    const input = event.currentTarget as HTMLInputElement;
    if (input.files) addFiles(input.files);
    input.value = "";
  }

  function onPickFolder(event: Event): void {
    const input = event.currentTarget as HTMLInputElement;
    const files = Array.from(input.files ?? []);
    // webkitRelativePath is "trip/day2/img.jpg"; keep it for display.
    addCandidates(
      files.map((file) => ({ file, path: file.webkitRelativePath || file.name })),
      NOTHING_SUPPORTED,
    );
    input.value = "";
  }

  function hasFiles(event: DragEvent): boolean {
    return Boolean(event.dataTransfer?.types?.includes("Files"));
  }

  function onDragEnter(event: DragEvent): void {
    if (!hasFiles(event)) return;
    // Always keep the browser from opening the dropped file, even mid-run.
    event.preventDefault();
    if (uploading || readingFolder) return;
    dragOver = true;
  }

  function onDragOver(event: DragEvent): void {
    if (!hasFiles(event)) return;
    event.preventDefault();
    if (uploading || readingFolder) return;
    dragOver = true;
  }

  function onDragLeave(): void {
    dragOver = false;
  }

  async function onDrop(event: DragEvent): Promise<void> {
    if (!hasFiles(event)) return;
    event.preventDefault();
    dragOver = false;
    if (uploading || readingFolder) return;
    const transfer = event.dataTransfer;
    if (!transfer) return;
    // items (unlike files) expose folder entries, so a dropped folder is
    // walked instead of arriving as an unreadable 0-byte file. They are read
    // synchronously — the drop's data store dies as soon as we await.
    const items = Array.from(transfer.items ?? []).map((item) => ({
      webkitGetAsEntry: () => item.webkitGetAsEntry(),
      getAsFile: () => item.getAsFile(),
    }));
    if (items.length > 0) {
      const dropSession = session;
      readingFolder = true;
      try {
        const candidates = await collectDroppedCandidates(items);
        if (dropSession !== session || !$uploadOpen) return;
        readingFolder = false;
        addCandidates(candidates, NOTHING_SUPPORTED);
      } finally {
        if (dropSession === session) readingFolder = false;
      }
      return;
    }
    if (transfer.files) addFiles(transfer.files);
  }

  // A drop anywhere on the modal belongs to the upload, and must not let the
  // browser navigate to the file. The dropzone handles its own drops first, so
  // only handle the ones that bubble up unhandled.
  function onModalDragOver(event: DragEvent): void {
    if (!hasFiles(event)) return;
    event.preventDefault();
  }

  function onModalDrop(event: DragEvent): void {
    if (event.defaultPrevented) return;
    void onDrop(event);
  }

  async function submit(): Promise<void> {
    const pending = rows.filter((r) => r.state === "pending");
    if (pending.length === 0 || uploading || readingFolder) return;
    const oversized = pending.find((r) => r.file.size > uploadLimitFor(r.file).limitBytes);
    if (oversized) {
      const { mediaType, limitBytes } = uploadLimitFor(oversized.file);
      error = `${oversized.path} is ${formatBytes(oversized.file.size)}, over the ${(
        limitBytes /
        (1024 * 1024)
      ).toFixed(0)} MiB ${mediaType} limit. Remove it to continue.`;
      return;
    }

    uploading = true;
    error = null;
    notice = null;
    summary = null;
    const batches = planUploadBatches(pending);
    const run = new AbortController();
    controller = run;
    progress = { done: 0, total: pending.length };
    let created = 0;
    let duplicates = 0;
    let failed = 0;
    let finished = 0;

    try {
      // Sequential batches keep one request in flight (and one multipart temp
      // set on the server) while allowing selections of any size.
      for (const batch of batches) {
        if (run.signal.aborted) break;
        const start = finished + 1;
        const inBatch = new Set(batch.map((candidate) => candidate.file));
        rows = rows.map((row) =>
          inBatch.has(row.file) ? { ...row, state: "uploading" as const, message: undefined } : row,
        );
        try {
          const response = await uploadFiles(
            batch.map((candidate) => candidate.file),
            { signal: run.signal },
          );
          const outcomes = outcomesForBatch(response.uploads, batch.length);
          const byFile = new Map(batch.map((candidate, index) => [candidate.file, outcomes[index]]));
          rows = rows.map((row) => {
            const outcome = byFile.get(row.file);
            if (!outcome) return row;
            if (outcome.kind === "failed") {
              return { ...row, state: "failed", message: outcome.message, entry: outcome.entry };
            }
            return { ...row, state: outcome.kind, entry: outcome.entry };
          });
          created += response.created;
          duplicates += response.duplicates;
          failed += response.failed;
        } catch (err) {
          const message = run.signal.aborted
            ? "upload cancelled"
            : err instanceof ApiError
              ? err.message
              : err instanceof Error
                ? err.message
                : "upload failed";
          rows = rows.map((row) =>
            row.state === "uploading" && inBatch.has(row.file)
              ? { ...row, state: "failed", message }
              : row,
          );
          failed += batch.length;
          if (!run.signal.aborted) {
            error = batches.length > 1
              ? `Batch ${start}–${finished + batch.length} failed: ${message}`
              : message;
          }
          finished += batch.length;
          break;
        }
        finished += batch.length;
        progress = { done: finished, total: pending.length };
      }
    } finally {
      controller = null;
      uploading = false;
      if (run.signal.aborted) {
        // The modal was closed (or the run cancelled): drop the results so a
        // reopen starts clean, but keep whatever files already landed visible.
        progress = null;
        summary = null;
        error = null;
      } else {
        summary = { created, duplicates, failed };
        progress = { done: finished, total: pending.length };
      }
      if (created > 0) {
        if (getMode().mode !== "library") setLibrary();
        bumpDataEpoch();
      }
    }
  }

  let pendingCount = $derived(rows.filter((r) => r.state === "pending").length);
  let progressLabel = $derived(
    progress && progress.done < progress.total
      ? `${progress.done} of ${progress.total} processed`
      : null,
  );
</script>

<svelte:window onkeydown={onKey} />

{#if $uploadOpen}
  <!-- svelte-ignore a11y_click_events_have_key_events -->
  <!-- svelte-ignore a11y_no_static_element_interactions -->
  <div
    data-upload-modal
    role="dialog"
    aria-modal="true"
    aria-labelledby="upload-title"
    tabindex="-1"
    class="fixed inset-0 z-[1300] grid place-items-center bg-black/[0.65] p-4 sm:p-8 backdrop-blur-md"
    onclick={(event) => {
      if (uploading) return;
      if (event.target === event.currentTarget) close();
    }}
    ondragover={onModalDragOver}
    ondrop={onModalDrop}
  >
    <div
      use:focusTrap
      class="bg-surface rounded-[20px] shadow-[0_30px_80px_rgba(0,0,0,0.45)] w-[min(640px,calc(100vw-32px))] max-h-[calc(100vh-32px)] flex flex-col overflow-hidden"
    >
      <div class="flex items-start justify-between gap-4 px-6 pt-6 pb-3">
        <div>
          <p class="m-0 text-[12px] text-muted uppercase tracking-[0.08em]">Import</p>
          <h2
            id="upload-title"
            class="font-display m-0 mt-0.5 text-[24px] font-semibold text-ink leading-tight"
          >
            Add media
          </h2>
        </div>
        <button
          type="button"
          data-upload-close
          aria-label={uploading ? "Cancel upload and close" : "Close"}
          onclick={close}
          class="grid place-items-center w-9 h-9 bg-surface-2 text-ink-2 border-0 rounded-full cursor-pointer transition-colors duration-150 ease-soft hover:bg-bg-2"
        >
          <Icon name="close" class="w-4 h-4" />
        </button>
      </div>

      <div class="flex-1 overflow-auto px-6 pb-3 flex flex-col gap-4">
        <button
          type="button"
          data-upload-dropzone
          disabled={uploading || readingFolder}
          onclick={pickClick}
          ondragenter={onDragEnter}
          ondragover={onDragOver}
          ondragleave={onDragLeave}
          ondrop={onDrop}
          class="block w-full rounded-[14px] border-2 border-dashed px-5 py-8 text-left transition-colors duration-150 ease-soft cursor-pointer disabled:opacity-50 disabled:cursor-not-allowed {dragOver
            ? 'border-accent bg-accent-soft'
            : 'border-line-2 bg-bg-2 hover:bg-surface-2'}"
        >
          <p class="m-0 text-ink font-medium">Drop files or folders here, or click to choose</p>
          <p class="mt-1 text-[13px] text-muted">
            JPEG, PNG, WEBP, AVIF, MP4, MOV, WEBM, MKV — any number of files; images up to 64 MiB and videos up to 2 GiB each.
          </p>
        </button>
        <input
          bind:this={inputEl}
          data-upload-input
          type="file"
          multiple
          accept={UPLOAD_ACCEPT}
          class="hidden"
          onchange={onPick}
        />
        <input
          bind:this={folderInputEl}
          data-upload-folder-input
          type="file"
          multiple
          webkitdirectory
          class="hidden"
          onchange={onPickFolder}
        />

        {#if !uploading && !summary}
          <button
            type="button"
            data-upload-folder-trigger
            disabled={readingFolder}
            onclick={pickFolderClick}
            class="self-start inline-flex items-center gap-1.5 px-3 py-1.5 bg-surface text-ink-2 border border-line-2 rounded-full text-[13px] font-medium leading-none cursor-pointer transition-colors duration-150 ease-soft hover:bg-surface-2"
          >
            <Icon name="collections" class="w-4 h-4" />
            Choose a folder
          </button>
        {/if}

        {#if error}
          <p
            data-upload-error
            class="m-0 px-3 py-2 rounded-[10px] bg-accent-soft text-accent-strong text-[13px]"
          >
            {error}
          </p>
        {/if}

        {#if notice}
          <p data-upload-notice class="m-0 text-[12.5px] text-muted-2">{notice}</p>
        {/if}

        {#if rows.length > 0}
          <ul class="m-0 p-0 list-none flex flex-col gap-1.5">
            {#each rows as row (row.id)}
              <li
                data-upload-row
                data-upload-state={row.state}
                class="flex items-center gap-3 px-3 py-2 rounded-[10px] bg-bg-2 border border-line text-[13px]"
              >
                <span
                  aria-hidden="true"
                  class="grid place-items-center w-7 h-7 rounded-full {row.state === 'created'
                    ? 'tone-moss'
                    : row.state === 'duplicate'
                      ? 'tone-gold'
                      : row.state === 'failed'
                        ? 'bg-accent-soft text-accent-strong'
                        : 'bg-surface-2 text-muted'}"
                >
                  {#if row.state === "created" || row.state === "duplicate"}
                    <Icon name="check" class="w-4 h-4" />
                  {:else if row.state === "failed"}
                    <Icon name="close" class="w-4 h-4" />
                  {:else if row.state === "uploading"}
                    <span class="w-2 h-2 rounded-full bg-current animate-pulse"></span>
                  {:else}
                    <span class="w-1.5 h-1.5 rounded-full bg-current"></span>
                  {/if}
                </span>
                <div class="flex-1 min-w-0">
                  <p class="m-0 truncate text-ink-2 font-medium" title={row.path}>{row.path}</p>
                  <p class="m-0 text-[12px] text-muted-2 truncate">
                    {formatBytes(row.file.size)}{#if row.state === "duplicate"} · already in library{:else if row.state === "created"} · queued for indexing{:else if row.state === "failed" && row.message} · {row.message}{:else if row.state === "uploading"} · uploading…{/if}
                  </p>
                </div>
                {#if row.state === "pending" || row.state === "failed"}
                  <button
                    type="button"
                    aria-label="Remove {row.path}"
                    onclick={() => removeRow(row.id)}
                    class="grid place-items-center w-7 h-7 rounded-full bg-surface text-muted-2 border-0 cursor-pointer transition-colors duration-150 ease-soft hover:bg-surface-2 hover:text-ink"
                  >
                    <Icon name="close" class="w-3.5 h-3.5" />
                  </button>
                {/if}
              </li>
            {/each}
          </ul>
        {/if}

        {#if summary}
          <p data-upload-summary class="m-0 text-[13px] text-muted-2">
            {summary.created} queued · {summary.duplicates} already existed · {summary.failed} failed
          </p>
        {/if}
      </div>

      <div
        class="flex items-center justify-between gap-2 px-6 py-4 border-t border-line bg-bg-2"
      >
        <p data-upload-progress class="m-0 text-[12.5px] text-muted-2">
          {#if readingFolder}Reading folder…{:else if progressLabel}{progressLabel}{:else if rows.length > 0}{rows.length} {rows.length === 1 ? "file" : "files"} selected{/if}
        </p>
        <div class="flex items-center gap-2">
          <button
            type="button"
            data-upload-cancel
            onclick={close}
            class="px-[14px] py-[9px] bg-surface text-ink-2 border border-line-2 rounded-full text-[13.5px] font-medium leading-none cursor-pointer transition-colors duration-150 ease-soft hover:bg-surface-2"
          >
            {uploading ? "Cancel upload" : summary ? "Done" : "Cancel"}
          </button>
          <button
            type="button"
            data-upload-submit
            onclick={submit}
            disabled={uploading || readingFolder || pendingCount === 0}
            class="px-[14px] py-[9px] bg-ink text-[#fffdf8] border border-ink rounded-full text-[13.5px] font-medium leading-none cursor-pointer transition-colors duration-150 ease-soft hover:bg-[#2d2924] disabled:opacity-50 disabled:cursor-not-allowed"
          >
            {uploading
              ? "Uploading…"
              : pendingCount > 0
                ? `Upload ${pendingCount}`
                : "Upload"}
          </button>
        </div>
      </div>
    </div>
  </div>
{/if}
