<script lang="ts">
  let dialog: HTMLDialogElement;
  function openModal(node: HTMLDialogElement) {
    dialog = node;
    node.showModal();
    return { destroy() { node.close(); } };
  }

  function finish(callback: () => void) {
    // Close while still connected so native focus return precedes removal.
    dialog.close();
    callback();
  }

  interface Props {
    title: string;
    /** Secondary line, e.g. the filename being deleted. */
    detail?: string;
    confirmLabel?: string;
    /** Footnote under the detail line; defaults to the irreversible warning. */
    note?: string;
    onconfirm: () => void;
    oncancel: () => void;
  }

  let { title, detail, confirmLabel = "Delete", note = "This cannot be undone.", onconfirm, oncancel }: Props = $props();

</script>

<!-- svelte-ignore a11y_click_events_have_key_events -->
<!-- svelte-ignore a11y_no_static_element_interactions -->
<dialog
  use:openModal
  data-confirm-dialog
  role="alertdialog"
  aria-label={title}
  class="fixed inset-0 m-0 h-full max-h-none w-full max-w-none border-0 text-inherit open:grid place-items-center bg-black/[0.55] p-6 backdrop-blur-sm"
  onclick={(event) => {
    event.stopPropagation();
    if (event.target === event.currentTarget) finish(oncancel);
  }}
  onkeydown={(event) => event.stopPropagation()}
  oncancel={(event) => { event.preventDefault(); finish(oncancel); }}
>
  <div
    class="w-[min(420px,calc(100vw-32px))] bg-surface rounded-[16px] shadow-elev p-5 flex flex-col gap-3"
  >
    <h2 class="m-0 font-display text-[19px] font-semibold text-ink leading-snug">{title}</h2>
    {#if detail}
      <p class="m-0 text-[13px] text-muted break-all">{detail}</p>
    {/if}
    {#if note}
      <p class="m-0 text-[13px] text-muted-2">{note}</p>
    {/if}
    <div class="flex justify-end gap-2 mt-1">
      <button
        type="button"
        data-confirm-cancel
        onclick={() => finish(oncancel)}
        class="px-[14px] py-[9px] bg-surface text-ink-2 border border-line-2 rounded-full text-[13.5px] font-medium leading-none cursor-pointer transition-colors duration-150 ease-soft hover:bg-surface-2"
      >
        Cancel
      </button>
      <button
        type="button"
        data-confirm-accept
        onclick={() => finish(onconfirm)}
        class="px-[14px] py-[9px] bg-bad text-[#fffdf8] border border-bad rounded-full text-[13.5px] font-medium leading-none cursor-pointer transition-colors duration-150 ease-soft hover:bg-[#8c2d2d]"
      >
        {confirmLabel}
      </button>
    </div>
  </div>
</dialog>

<style>
  dialog:modal { overscroll-behavior: contain; }
  dialog::backdrop { overflow: hidden; overscroll-behavior: contain; }
</style>
