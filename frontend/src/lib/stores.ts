import { writable, derived, get } from "svelte/store";
import { hasSearchChrome } from "./searchPresentation";
import type { Pin, StatsResponse } from "./types";
import { parseSearch, searchFor, type AppMode } from "./urlState";

export type { AppMode, ViewMode } from "./urlState";
export type LibrarySort = "random" | "newest" | "captured";
export type LibraryMedia = "all" | "images" | "videos";

function readURL(hasQueryImage = false): AppMode {
  if (typeof window === "undefined") return { mode: "library" };
  return parseSearch(window.location.search, hasQueryImage);
}

function writeURL(state: AppMode, replace: boolean): void {
  if (typeof window === "undefined") return;
  const targetSearch = searchFor(state);
  // Each submission has its own identity. Only the latest query is retained;
  // unavailable history entries fall back to the library.
  const queryImageKey = state.mode === "byimage" ? get(queryImage)?.id : undefined;
  const historyState = queryImageKey ? { queryImageKey } : null;
  // Re-asserting the current view (e.g. re-submitting the same search) must
  // not pile up duplicate history entries.
  if (window.location.search === targetSearch
    && window.history.state?.queryImageKey === queryImageKey) return;
  const url = targetSearch || window.location.pathname;
  if (replace) {
    window.history.replaceState(historyState, "", url);
  } else {
    window.history.pushState(historyState, "", url);
  }
}

export const mode = writable<AppMode>(readURL());

// In-app navigation pushes history entries so the browser Back button walks
// previous views instead of leaving the site. The initial subscription run
// only normalizes the URL in place, and popstate-driven updates must not
// write again (the browser already moved the history pointer).
let restoringFromHistory = false;
let urlInitialized = false;

mode.subscribe((value) => {
  if (restoringFromHistory) return;
  writeURL(value, !urlInitialized);
  urlInitialized = true;
});

if (typeof window !== "undefined") {
  window.addEventListener("popstate", () => {
    restoringFromHistory = true;
    try {
      const image = get(queryImage);
      mode.set(readURL(!!image && image.id === window.history.state?.queryImageKey));
    } finally {
      restoringFromHistory = false;
    }
  });
}

export function setLibrary(): void {
  mode.set({ mode: "library" });
}

export function setQuery(query: string): void {
  const trimmed = query.trim();
  if (!trimmed) {
    setLibrary();
    return;
  }
  mode.set({ mode: "search", query: trimmed });
}

export function setSimilar(imageId: number): void {
  mode.set({ mode: "similar", similarTo: imageId });
}

export function setTagSearch(tags: string[], tagMode: "any" | "all" = "any"): void {
  const cleaned = tags.map((t) => t.trim()).filter(Boolean);
  if (cleaned.length === 0) {
    setLibrary();
    return;
  }
  mode.set({ mode: "tag", tags: cleaned, tagMode });
}

export function setStats(): void {
  mode.set({ mode: "stats" });
}

export function setDuplicates(): void {
  mode.set({ mode: "duplicates" });
}

/** Latest submitted image search, independent of unsent draft edits. */
export interface QueryImage {
  id: number;
  file?: File | Blob;
  name: string;
  previewUrl: string;
  files: readonly (File | Blob)[];
  imageIds: readonly number[];
  text: string;
  textWeight: number;
}

export const queryImage = writable<QueryImage | null>(null);
let queryImageSeq = Date.now();

export function setByImage(file: File | Blob, name = "pasted image"): void {
  setBlend([file], "", 0.5, name);
}

export interface BlendReference {
  file?: File | Blob;
  imageId?: number;
  name: string;
  previewUrl?: string;
}

const emptyBlendDraft = () => ({
  references: [] as BlendReference[], steering: "", textWeight: 0.5, open: false, error: "",
  searchValue: get(mode).mode === "search" ? get(mode).query ?? "" : "",
});
export const blendDraft = writable(emptyBlendDraft());
export function resetBlendDraft(): void { blendDraft.set(emptyBlendDraft()); }

/** Selection edits only the draft, never the submitted query or its identity. */
export function addLibraryReference(pin: Pin): boolean {
  if (pin.mediaType === "video") return false;
  const draft = get(blendDraft);
  const error = draft.references.some(ref => ref.imageId === pin.imageId)
    ? "This image is already in Blend."
    : draft.references.length >= 8 ? "Choose up to 8 reference images." : "";
  blendDraft.set({ ...draft, open: true, error, references: error ? draft.references : [...draft.references,
    { imageId: pin.imageId, name: pin.title || pin.filename, previewUrl: pin.thumbUrl }] });
  if (!hasSearchChrome(get(mode).mode)) setLibrary();
  return !error;
}

export function setBlend(files: readonly (File | Blob)[], text = "", textWeight = 0.5, name?: string,
  libraryReferences: readonly BlendReference[] = []): void {
  const imageIds = libraryReferences.map(ref => ref.imageId!);
  const count = files.length + imageIds.length;
  if (!count || count > 8) throw new Error("Choose 1 to 8 reference images.");
  if (new Set(imageIds).size !== imageIds.length) throw new Error("This image is already in Blend.");
  if (files.reduce((sum, file) => sum + file.size, 0) > 64 * 1024 * 1024) throw new Error("Reference images must total 64 MiB or less.");
  if (!Number.isFinite(textWeight) || textWeight < 0 || textWeight > 1) throw new Error("Text weight must be between 0 and 1.");
  const previous = get(queryImage);
  if (previous?.file) URL.revokeObjectURL(previous.previewUrl);
  const file = files[0];
  queryImageSeq += 1;
  queryImage.set({ id: queryImageSeq, file, files: [...files], imageIds, text: text.trim(), textWeight,
    name: name ?? (count === 1 ? (file instanceof File ? file.name : libraryReferences[0]?.name ?? "pasted image") : `${count} reference images`),
    previewUrl: file ? URL.createObjectURL(file) : libraryReferences[0].previewUrl ?? "" });
  blendDraft.set({ references: [...files.map(file => ({ file, name: file instanceof File ? file.name : "pasted image" })), ...libraryReferences],
    steering: text, textWeight, open: true, error: "", searchValue: get(blendDraft).searchValue });
  mode.set({ mode: "byimage" });
}

export function clearQueryImage(): void {
  const previous = get(queryImage);
  if (previous?.file) URL.revokeObjectURL(previous.previewUrl);
  queryImage.set(null);
  resetBlendDraft();
}

export function setSettings(): void {
  mode.set({ mode: "settings" });
}

/** Device-local view preference persisted in localStorage. Invalid or
 *  unreadable stored values (private mode, manual edits) fall back to the
 *  default. */
function persistedStore<T>(key: string, fallback: T, parse: (raw: string) => T | undefined) {
  const storageKey = `imgsearch.${key}`;
  let initial = fallback;
  if (typeof window !== "undefined") {
    try {
      const raw = window.localStorage.getItem(storageKey);
      if (raw !== null) {
        const parsed = parse(raw);
        if (parsed !== undefined) initial = parsed;
      }
    } catch {
      /* storage unavailable */
    }
  }
  const store = writable<T>(initial);
  store.subscribe((value) => {
    if (typeof window === "undefined") return;
    try {
      window.localStorage.setItem(storageKey, String(value));
    } catch {
      /* storage unavailable */
    }
  });
  return store;
}

export const includeNSFW = persistedStore<boolean>("includeNSFW", false, (raw) =>
  raw === "true" ? true : raw === "false" ? false : undefined,
);

export const librarySort = persistedStore<LibrarySort>("librarySort", "random", (raw) =>
  raw === "random" || raw === "newest" || raw === "captured" ? raw : undefined,
);

export const libraryMedia = persistedStore<LibraryMedia>("libraryMedia", "all", (raw) =>
  raw === "all" || raw === "images" || raw === "videos" ? raw : undefined,
);

export const lightboxPin = writable<Pin | null>(null);

export interface StatsSnapshot extends StatsResponse {
  images: number;
  videos: number;
}

export const stats = writable<StatsSnapshot | null>(null);

export const topTags = writable<Array<{ tag: string; count: number }>>([]);

/** Snapshot of the current pins shown in the masonry. */
export const pins = writable<Pin[]>([]);

export interface ResultsMeta {
  total: number;
  durationMs?: number;
  loading: boolean;
  error?: string;
}

export const resultsMeta = writable<ResultsMeta>({ total: 0, loading: false });

export const collectionName = writable("");
export const collectionPickerTarget = writable<Pin | null>(null);
export const collectionEpoch = writable(0);
export function refreshCollections(): void { collectionEpoch.update((n) => n + 1); }
export function setCollections(): void { mode.set({ mode: "collections" }); }
export function setCollection(collectionId: number): void { mode.set({ mode: "collection", collectionId }); }
// Capture before the underlying view becomes inert (which blurs its focus).
export let collectionPickerOpener: HTMLElement | null = null;
export function openCollectionPicker(pin: Pin): void {
  collectionPickerOpener = typeof document !== "undefined" && document.activeElement instanceof HTMLElement ? document.activeElement : null;
  collectionPickerTarget.set(pin);
}

export const headline = derived([mode, collectionName], ([$mode, $collectionName]) => {
  if ($mode.mode === "collections") return "Collections";
  if ($mode.mode === "collection") return $collectionName || "Collection";
  if ($mode.mode === "search" && $mode.query) {
    return $mode.query;
  }
  if ($mode.mode === "similar") {
    return "Similar in your library";
  }
  if ($mode.mode === "tag" && $mode.tags?.length) {
    const joiner = $mode.tagMode === "all" ? " + " : " · ";
    return $mode.tags.join(joiner);
  }
  if ($mode.mode === "stats") {
    return "Statistics";
  }
  if ($mode.mode === "settings") {
    return "Settings";
  }
  if ($mode.mode === "duplicates") {
    return "Duplicates";
  }
  if ($mode.mode === "byimage") {
    return "Similar to your image";
  }
  return "Library";
});

/** Drives "load more" pagination by re-running the data effect when bumped. */
export const pageBump = writable<number>(0);

export function bumpPage(): void {
  pageBump.update((n) => n + 1);
}

/** Drives a fresh (replacing) data fetch — bumped after successful uploads
 *  so newly indexed media surfaces in the library without a page reload. */
export const dataEpoch = writable<number>(0);

export function bumpDataEpoch(): void {
  dataEpoch.update((n) => n + 1);
}

/** Deletion shifts offsets and changes totals and collection membership.
 * A new data scope makes App replace results from offset zero, not append.
 */
export function invalidateResultsAfterDeletion(): void {
  refreshCollections();
  bumpDataEpoch();
}

/** Whether the in-app Upload modal is open. */
export const uploadOpen = writable<boolean>(false);

export function openUpload(): void {
  uploadOpen.set(true);
}

export function closeUpload(): void {
  uploadOpen.set(false);
}

/** Seed pin for the similar-video Feed overlay. null = closed. */
export const feedSeed = writable<Pin | null>(null);

export function openFeed(seed: Pin): void {
  if (seed.mediaType !== "video" || !seed.videoId) return;
  feedSeed.set(seed);
}

export function closeFeed(): void {
  feedSeed.set(null);
}

export function getMode(): AppMode {
  return get(mode);
}
