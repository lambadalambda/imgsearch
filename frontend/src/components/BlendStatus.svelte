<script lang="ts">
  import { blendDraft, blendChanges, discardBlendDraft } from "../lib/stores";

  // Unsent edits to the search field's references, shown in the scope line so
  // they never move the results.
  const hasReferences = $derived($blendDraft.references.length > 0);
  // The balance has an effect only with both a "More like this" image and text.
  const balanceApplies = $derived(
    $blendDraft.text.trim() !== "" && $blendDraft.references.some((ref) => ref.role !== "avoid"),
  );
  const imageShare = $derived(Math.round((1 - $blendDraft.textWeight) * 100));
</script>

{#if $blendDraft.error}
  <span data-blend-error role="status" class="text-bad">{$blendDraft.error}</span>
{/if}
{#if hasReferences && $blendChanges.count > 0}
  <span data-blend-pending-note class="font-semibold text-accent">
    {$blendChanges.count} {$blendChanges.count === 1 ? "change" : "changes"} not applied
  </span>
  <button type="button" data-blend-discard class="min-h-9 sm:min-h-7 underline underline-offset-2 cursor-pointer hover:text-ink" onclick={discardBlendDraft}>
    Discard
  </button>
{/if}
{#if balanceApplies}
  <label class="flex items-center gap-2" title="How much the images count against the text">
    Images
    <input
      type="range"
      min="0"
      max="1"
      step="0.05"
      bind:value={$blendDraft.textWeight}
      aria-label="Images / Text balance"
      aria-valuetext={`${imageShare}% images, ${100 - imageShare}% text`}
      class="w-20 accent-accent"
    />
    Text
  </label>
{/if}
