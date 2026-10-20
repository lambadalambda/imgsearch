import type { UploadEntry } from "./types";

/**
 * Client-side upload preparation: which files the picker/drop accepts, how a
 * large selection is split into requests, and how folder drag-and-drop is
 * walked. Kept free of Svelte so it can be unit tested.
 */

// Per-file limits mirroring the server defaults (-max-image-upload-mb and
// -max-video-upload-mb). The server answers 413 with the applicable limit
// when its configured limits are lower.
export const UPLOAD_LIMIT_IMAGE_BYTES = 64 * 1024 * 1024;
export const UPLOAD_LIMIT_VIDEO_BYTES = 2 * 1024 * 1024 * 1024;

// One /api/upload request carries at most this many files or bytes, whichever
// comes first. Both stay well under the backend's own guards
// (internal/upload/http.go: 32 files per request, 32x the video limit). An
// operator who lowers -max-video-upload-mb far below 128 MiB shrinks the
// server's request cap under these numbers, and an oversized batch is then
// rejected as a whole.
export const UPLOAD_BATCH_MAX_FILES = 8;
export const UPLOAD_BATCH_MAX_BYTES = 4 * 1024 * 1024 * 1024;

// These lists mirror internal/upload/service.go; the server sniffs content and
// stays authoritative, this only keeps obviously unsupported files out of the
// queue.
const IMAGE_MIME_TYPES = ["image/png", "image/jpeg", "image/jpg", "image/webp", "image/avif"];
const VIDEO_MIME_TYPES = ["video/mp4", "video/quicktime", "video/webm", "video/x-matroska"];
const IMAGE_EXTENSIONS = [".png", ".jpg", ".jpeg", ".webp", ".avif"];
const VIDEO_EXTENSIONS = [".mp4", ".mov", ".webm", ".mkv"];

export const UPLOAD_ACCEPT = [
  ...IMAGE_MIME_TYPES,
  ...VIDEO_MIME_TYPES,
  ...IMAGE_EXTENSIONS,
  ...VIDEO_EXTENSIONS,
].join(",");

/** Files the drop zone, pickers and folder walk agree on. A concrete media
 *  type we cannot store (image/heic, video/x-msvideo) is a definite no; empty
 *  or generic types (application/octet-stream, as seen for .mkv and .avif in
 *  some browsers) fall back to the extension, the same way the server falls
 *  back to sniffing content. */
export function isSupportedMediaFile(file: { name?: string; type?: string }): boolean {
  const type = (file.type || "").toLowerCase();
  if (IMAGE_MIME_TYPES.includes(type) || VIDEO_MIME_TYPES.includes(type)) return true;
  if (type.startsWith("image/") || type.startsWith("video/")) return false;
  return extensionKind(file.name) !== null;
}

/** The default per-file limit for a File (the server may be configured lower). */
export function uploadLimitFor(file: { type?: string; name?: string }): {
  mediaType: "image" | "video";
  limitBytes: number;
} {
  const type = (file.type || "").toLowerCase();
  const kind =
    VIDEO_MIME_TYPES.includes(type)
      ? "video"
      : IMAGE_MIME_TYPES.includes(type)
        ? "image"
        : (extensionKind(file.name) ?? "image");
  return kind === "video"
    ? { mediaType: "video", limitBytes: UPLOAD_LIMIT_VIDEO_BYTES }
    : { mediaType: "image", limitBytes: UPLOAD_LIMIT_IMAGE_BYTES };
}

function extensionKind(name?: string): "image" | "video" | null {
  const lower = (name || "").toLowerCase();
  if (IMAGE_EXTENSIONS.some((ext) => lower.endsWith(ext))) return "image";
  if (VIDEO_EXTENSIONS.some((ext) => lower.endsWith(ext))) return "video";
  return null;
}

/** True when any segment of a relative path is a dotfile (".DS_Store",
 *  "._IMG_0001.JPG", ".git"). AppleDouble stubs would otherwise reach the
 *  server and fail as unsupported media. */
export function isHiddenPath(path: string): boolean {
  return path
    .split("/")
    .some((segment) => segment.length > 0 && segment.startsWith(".") && segment !== "." && segment !== "..");
}

/** A file queued for upload plus the path we show for it. Folder picks and
 *  drops keep their relative path so `a/img.jpg` and `b/img.jpg` stay
 *  distinguishable; only the base name goes to the server. */
export interface UploadCandidate {
  file: File;
  path: string;
}

export function candidateFromFile(file: File, path?: string): UploadCandidate {
  return { file, path: path || file.name };
}

/** Identity of a queued file: re-picking the same file yields the same key, so
 *  the queue can skip it instead of uploading it twice. */
export function candidateKey(candidate: UploadCandidate): string {
  const { file, path } = candidate;
  return `${path}\u0000${file.size}\u0000${file.lastModified}`;
}

/** Splits a selection into sequential request batches. A single file larger
 *  than the byte budget still gets a batch of its own. */
export function planUploadBatches(
  candidates: UploadCandidate[],
  limits: { maxFiles: number; maxBytes: number } = {
    maxFiles: UPLOAD_BATCH_MAX_FILES,
    maxBytes: UPLOAD_BATCH_MAX_BYTES,
  },
): UploadCandidate[][] {
  const batches: UploadCandidate[][] = [];
  let current: UploadCandidate[] = [];
  let currentBytes = 0;
  for (const candidate of candidates) {
    const size = candidate.file.size;
    const full =
      current.length > 0 && (current.length + 1 > limits.maxFiles || currentBytes + size > limits.maxBytes);
    if (full) {
      batches.push(current);
      current = [];
      currentBytes = 0;
    }
    current.push(candidate);
    currentBytes += size;
  }
  if (current.length > 0) batches.push(current);
  return batches;
}

/**
 * Maps one request's response onto the rows sent in it. The backend returns
 * one entry per file in submission order, so index is exact — unlike filenames,
 * which repeat across folders.
 */
export type UploadOutcome =
  | { kind: "created"; entry: UploadEntry }
  | { kind: "duplicate"; entry: UploadEntry }
  | { kind: "failed"; message: string; entry?: UploadEntry };

export function outcomesForBatch(entries: UploadEntry[], count: number): UploadOutcome[] {
  return Array.from({ length: count }, (_, index) => {
    const entry = entries[index];
    if (!entry) return { kind: "failed", message: "no result returned" };
    if (entry.error) return { kind: "failed", message: entry.error, entry };
    if (entry.duplicate) return { kind: "duplicate", entry };
    return { kind: "created", entry };
  });
}

/** The subset of the File and Directory Entries API used by drag-and-drop. */
export interface DropEntry {
  isFile: boolean;
  isDirectory: boolean;
  name?: string;
  fullPath?: string;
  file?(ok: (file: File | null) => void, err?: (error: unknown) => void): void;
  createReader?(): {
    readEntries(ok: (entries: DropEntry[]) => void, err?: (error: unknown) => void): void;
  };
}

export interface DropItem {
  webkitGetAsEntry?: () => DropEntry | null;
  getAsFile?: () => File | null;
}

/**
 * Walks dropped items, recursing into directories. Hidden files and folders
 * (".DS_Store", ".git", "._IMG.JPG") are skipped, as are entries that fail to
 * read — a library folder should enqueue what it can rather than abort.
 *
 * The entries are captured before the first await: the drop event's data
 * store is only valid while the handler runs, so a second read after awaiting
 * comes back empty.
 */
export async function collectDroppedCandidates(items: DropItem[]): Promise<UploadCandidate[]> {
  const snapshot = items.map((item) => ({
    entry: safeCall(() => item.webkitGetAsEntry?.() ?? null),
    file: safeCall(() => item.getAsFile?.() ?? null),
  }));
  const out: UploadCandidate[] = [];
  for (const { entry, file } of snapshot) {
    if (entry) {
      await collectEntry(entry, out);
      continue;
    }
    if (file) out.push(candidateFromFile(file));
  }
  return out;
}

function safeCall<T>(call: () => T): T | null {
  try {
    return call();
  } catch {
    return null;
  }
}

async function collectEntry(entry: DropEntry, out: UploadCandidate[]): Promise<void> {
  if (entry.name && isHiddenName(entry.name)) return;
  if (entry.isFile) {
    const file = await readEntryFile(entry);
    if (file && !isHiddenName(file.name)) {
      out.push(candidateFromFile(file, relativePath(entry, file)));
    }
    return;
  }
  if (!entry.isDirectory) return;
  const children = await readAllEntries(entry);
  for (const child of children) {
    if (isHiddenName(child.name || "")) continue;
    await collectEntry(child, out);
  }
}

function readEntryFile(entry: DropEntry): Promise<File | null> {
  return new Promise((resolve) => {
    if (!entry.file) {
      resolve(null);
      return;
    }
    entry.file(
      (file) => resolve(file),
      () => resolve(null),
    );
  });
}

function readAllEntries(entry: DropEntry): Promise<DropEntry[]> {
  const reader = entry.createReader?.();
  if (!reader) return Promise.resolve([]);
  // readEntries hands out entries in pages and signals the end with an empty
  // page. Awaiting each page keeps this out of the callback stack.
  return (async () => {
    const all: DropEntry[] = [];
    for (;;) {
      const page = await readEntryPage(reader);
      if (page.length === 0) return all;
      all.push(...page);
    }
  })();
}

function readEntryPage(reader: {
  readEntries(ok: (entries: DropEntry[]) => void, err?: (error: unknown) => void): void;
}): Promise<DropEntry[]> {
  return new Promise((resolve) => {
    reader.readEntries(
      (page) => resolve(page ?? []),
      () => resolve([]),
    );
  });
}

function relativePath(entry: DropEntry, file: File): string {
  const full = entry.fullPath || file.webkitRelativePath || "";
  const trimmed = full.replace(/^\/+/, "");
  return trimmed || file.name;
}

function isHiddenName(name: string): boolean {
  return name.startsWith(".");
}
