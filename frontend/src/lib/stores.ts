import { validateBlend } from "./blendValidation";
import { countChanges, pendingReferences } from "./blendDraft";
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
  /** The submitted references, to show what is applied and to discard draft edits. */
  references: readonly BlendReference[];
  file?: File | Blob;
  name: string;
  previewUrl: string;
  files: readonly (File | Blob)[];
  imageIds: readonly number[];
  negativeFiles: readonly (File | Blob)[];
  negativeImageIds: readonly number[];
  text: string;
  textWeight: number;
}

export const queryImage = writable<QueryImage | null>(null);
let queryImageSeq = Date.now();

export function setByImage(file: File | Blob, name = "pasted image"): void {
  setBlend([file], "", 0.5, name);
}

export type BlendRole = "use" | "avoid";
export interface BlendReference {
  role?: BlendRole;
  mediaType?: Pin["mediaType"];
  file?: File | Blob;
  imageId?: number;
  name: string;
  previewUrl?: string;
}

/** The search field and its references. Nothing here changes the results
 *  until it is submitted. `text` is the search text and, with references, the
 *  steering text of the Blend. */
const emptyBlendDraft = () => ({
  references: [] as BlendReference[], textWeight: 0.5, error: "",
  text: get(mode).mode === "search" ? get(mode).query ?? "" : "",
});
export const blendDraft = writable(emptyBlendDraft());
export function resetBlendDraft(): void { blendDraft.set(emptyBlendDraft()); }

const appliedDraft = (applied: QueryImage) => ({
  references: applied.references.map(ref => ({ ...ref })), text: applied.text, textWeight: applied.textWeight, error: "",
});

// The search field follows URL-driven navigation (Back, Forward, links): a
// text search shows its query, and a restored Blend shows its references.
// A draft with references keeps its unsent edits.
mode.subscribe((current) => {
  const draft = get(blendDraft);
  if (draft.references.length) return;
  if (current.mode === "byimage") {
    const applied = get(queryImage);
    if (applied) blendDraft.set(appliedDraft(applied));
    return;
  }
  const text = current.mode === "search" ? current.query ?? "" : "";
  if (text !== draft.text || draft.error) blendDraft.set({ ...draft, text, error: "" });
});

/** Drop unsent edits: back to the applied Blend, or to no references. */
export function discardBlendDraft(): void {
  const applied = get(mode).mode === "byimage" ? get(queryImage) : null;
  blendDraft.set(applied ? appliedDraft(applied) : emptyBlendDraft());
}

/** What "Update results" would change: per-reference pending flags and the number of edits. */
export const blendChanges = derived([blendDraft, mode, queryImage], ([$draft, $mode, $queryImage]) => {
  const applied = $mode.mode === "byimage" ? $queryImage : null;
  return { pending: pendingReferences($draft.references, applied), count: countChanges($draft, applied) };
});

/** Role of each library reference in the draft, by image ID. Tiles read this,
 *  so it changes only when the references change, not on every keystroke. */
export const blendRoles = writable(new Map<number, BlendRole>());
let lastRoleReferences: readonly BlendReference[] | null = null;
blendDraft.subscribe((draft) => {
  if (draft.references === lastRoleReferences) return;
  lastRoleReferences = draft.references;
  blendRoles.set(new Map(draft.references.flatMap((ref) => ref.imageId !== undefined ? [[ref.imageId, ref.role ?? "use"] as const] : [])));
});

function libraryReference(pin: Pin, role: BlendRole): BlendReference {
  return { imageId: pin.imageId, name: pin.title || pin.filename, previewUrl: pin.thumbUrl, mediaType: pin.mediaType, role };
}

/** Selection edits only the draft, never the submitted query or its identity.
 *  Selecting a reference's own role again removes it. */
export function addLibraryReference(pin: Pin, role: BlendRole = "use"): boolean {
  let draft = get(blendDraft);
  const current = get(mode);
  if (!Number.isSafeInteger(pin.imageId) || pin.imageId <= 0) {
    const error = pin.mediaType === "video"
      ? "This video has no indexed frame to use as a reference."
      : "This item has no indexed image to use as a reference.";
    blendDraft.set({ ...draft, error });
    if (!hasSearchChrome(current.mode)) setLibrary();
    return false;
  }
  // "Less like this" on Similar results keeps the anchor image as the positive basis.
  if (!draft.references.length && role === "avoid" && current.mode === "similar" && current.similarTo !== undefined) {
    const anchor = get(pins).find(item => item.imageId === current.similarTo);
    draft = { ...draft, references: [anchor ? libraryReference(anchor, "use") :
      { imageId: current.similarTo, name: `Image ${current.similarTo}`, role: "use" }] };
  }
  const existing = draft.references.find(ref => ref.imageId === pin.imageId);
  const error = !existing && draft.references.length >= 8 ? "Choose up to 8 reference images." : "";
  const references = error ? draft.references
    : !existing ? [...draft.references, libraryReference(pin, role)]
    : (existing.role ?? "use") === role ? draft.references.filter(ref => ref !== existing)
    : draft.references.map(ref => ref === existing ? { ...ref, role } : ref);
  blendDraft.set({ ...draft, error, references });
  if (!hasSearchChrome(current.mode)) setLibrary();
  return !error;
}

export function setBlend(files: readonly (File | Blob)[], text = "", textWeight = 0.5, name?: string,
  libraryReferences: readonly BlendReference[] = []): void {
  submitBlend([...files.map(file => ({ file, name: file instanceof File ? file.name : "pasted image" })), ...libraryReferences], text, textWeight, name);
}

/** Capture a new submitted snapshot only on Apply. */
export function submitBlend(references: readonly BlendReference[], text = "", textWeight = 0.5, name?: string): void {
  const use = references.filter(ref => ref.role !== "avoid");
  const avoid = references.filter(ref => ref.role === "avoid");
  const files = use.flatMap(ref => ref.file ? [ref.file] : []);
  const imageIds = use.flatMap(ref => ref.imageId !== undefined ? [ref.imageId] : []);
  const negativeFiles = avoid.flatMap(ref => ref.file ? [ref.file] : []);
  const negativeImageIds = avoid.flatMap(ref => ref.imageId !== undefined ? [ref.imageId] : []);
  validateBlend({ files, imageIds, negativeFiles, negativeImageIds, text, textWeight });
  const previous = get(queryImage);
  if (previous?.file) URL.revokeObjectURL(previous.previewUrl);
  const file = files[0];
  queryImageSeq += 1;
  queryImage.set({ id: queryImageSeq, references: references.map(ref => ({ ...ref })), file, files, imageIds, negativeFiles, negativeImageIds, text: text.trim(), textWeight,
    name: name ?? (references.length === 1 ? references[0].name : `${references.length} reference images`),
    previewUrl: file ? URL.createObjectURL(file) : use.find(ref => ref.previewUrl)?.previewUrl ?? "" });
  blendDraft.set({ references: references.map(ref => ({ ...ref })), text, textWeight, error: "" });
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

/** Target row height of the result grid in pixels. */
export const THUMB_SIZE = { min: 110, max: 320, fallback: 210 } as const;
export const thumbSize = persistedStore<number>("thumbSize", THUMB_SIZE.fallback, (raw) => {
  const value = Number(raw);
  return Number.isFinite(value) && value >= THUMB_SIZE.min && value <= THUMB_SIZE.max ? value : undefined;
});

/** Descriptions are long. The details panel shows four lines unless the user asked for all of it. */
export const descriptionOpen = persistedStore<boolean>("descriptionOpen", false, (raw) =>
  raw === "true" ? true : raw === "false" ? false : undefined,
);

/** The item shown in the details panel. null = closed. */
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
    return "Image search";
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
