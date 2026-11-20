<script lang="ts">
  import type { Pin as PinType } from "../lib/types";
  import { justifyRows } from "../lib/justify";
  import { thumbSize } from "../lib/stores";
  import Pin from "./Pin.svelte";

  interface Props {
    pins: PinType[];
    loading?: boolean;
    emptyMessage?: string;
    canLoadMore?: boolean;
    loadingMore?: boolean;
    onLoadMore?: () => void;
  }

  let {
    pins,
    loading = false,
    emptyMessage = "No matches yet.",
    canLoadMore = false,
    loadingMore = false,
    onLoadMore,
  }: Props = $props();

  const PHONE_WIDTH = 600;
  const PHONE_ROW_HEIGHT = 120;
  const SKELETON_ASPECTS = [1.5, 0.7, 1, 1.4, 0.75, 1.8, 1, 1.3, 0.7, 1.5, 1, 0.8, 1.6, 1.2, 0.7, 1.4, 1, 1.5];

  let width = $state(0);
  const phone = $derived(width > 0 && width < PHONE_WIDTH);
  const gap = $derived(phone ? 2 : 4);
  const rowHeight = $derived(phone ? PHONE_ROW_HEIGHT : $thumbSize);
  const aspect = (pin: PinType) => (pin.width && pin.height ? pin.width / pin.height : 4 / 3);
  const sizes = $derived(justifyRows(pins.map(aspect), width, rowHeight, gap));
  const skeletonSizes = $derived(justifyRows(SKELETON_ASPECTS, width, rowHeight, gap));
</script>

<section data-results class="px-0.5 sm:px-4 pb-16 pt-1" aria-label="Results">
  <div bind:clientWidth={width}>
    {#if loading && pins.length === 0}
      <div class="flex flex-wrap" style:gap={`${gap}px`}>
        {#each skeletonSizes as size, index (index)}
          <div class="skeleton rounded" style:width={`${size.width}px`} style:height={`${size.height}px`}></div>
        {/each}
      </div>
    {:else if pins.length === 0}
      <p data-results-empty class="my-6 px-4 sm:px-0 text-muted text-[14.5px]">{emptyMessage}</p>
    {:else}
      <div data-results-grid class="flex flex-wrap scroll-mt-24" style:gap={`${gap}px`}>
        {#each pins as pin, index (pin.key)}
          {#if sizes[index]}
            <Pin {pin} width={sizes[index].width} height={sizes[index].height} />
          {/if}
        {/each}
      </div>

      {#if canLoadMore || loadingMore}
        <div class="flex justify-center mt-4">
          <button
            type="button"
            data-load-more
            class="px-[22px] min-h-11 bg-surface border border-line-2 rounded-full text-ink-2 text-[13.5px] font-semibold leading-none cursor-pointer hover:not-disabled:border-ink disabled:opacity-60 disabled:cursor-default"
            disabled={loadingMore}
            onclick={() => onLoadMore?.()}
          >
            {loadingMore ? "Loading…" : "Load more"}
          </button>
        </div>
      {/if}
    {/if}
  </div>
</section>
