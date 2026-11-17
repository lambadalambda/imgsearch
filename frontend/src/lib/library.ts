import type { Pin } from "./types";

export type LibrarySortOrder = "random" | "newest" | "captured";

const RANDOM_SEED_MAX = 0x80000000;

/** A fresh 31-bit seed for the seeded random library order. */
export function newLibrarySeed(): number {
  if (globalThis.crypto?.getRandomValues) {
    const values = new Uint32Array(1);
    globalThis.crypto.getRandomValues(values);
    return values[0] & 0x7fffffff;
  }
  return Math.floor(Math.random() * RANDOM_SEED_MAX);
}

function parseTime(value: string | undefined): number {
  if (!value) return 0;
  // SQLite "YYYY-MM-DD HH:MM:SS" has no zone; read it as UTC like created_at.
  return Date.parse(value.includes("T") ? value : value.replace(" ", "T") + "Z") || 0;
}

/** Keep each API prefix in numeric ID order on equal timestamps.
 * Media type breaks cross-table ties (IDs belong to separate sequences).
 */
function comparePinIDs(left: Pin, right: Pin): number {
  return right.mediaType.localeCompare(left.mediaType)
    || (right.videoId ?? right.imageId) - (left.videoId ?? left.imageId);
}

/** Newest first by created_at, then by numeric media ID. */
export function compareRecentPins(left: Pin, right: Pin): number {
  return parseTime(right.createdAt) - parseTime(left.createdAt) || comparePinIDs(left, right);
}

/** Latest capture first, falling back to the upload time, then by numeric media ID. */
export function compareCapturedPins(left: Pin, right: Pin): number {
  const l = parseTime(left.capturedAt) || parseTime(left.createdAt);
  const r = parseTime(right.capturedAt) || parseTime(right.createdAt);
  return r - l || comparePinIDs(left, right);
}

/** Merge backend-ordered prefixes using the same recent/rank/ID order.
 * The first N items of each list contain the first N items of the merged list.
 */
export function combineLibraryPins(imagePins: Pin[], videoPins: Pin[], sort: LibrarySortOrder): Pin[] {
  const pins = [...imagePins, ...videoPins];
  if (sort === "newest") return pins.sort(compareRecentPins);
  if (sort === "captured") return pins.sort(compareCapturedPins);
  return pins.sort((left, right) =>
    Number(!!left.recent) - Number(!!right.recent)
    || (left.randomRank ?? 0) - (right.randomRank ?? 0)
    || left.mediaType.localeCompare(right.mediaType)
    || (left.videoId ?? left.imageId) - (right.videoId ?? right.imageId));
}

const HISTORY_KEY = "atelier.library.recent.v1";
const HISTORY_LIMIT = 200;
type HistoryStorage = Pick<Storage, "getItem" | "setItem">;

function browserStorage(): HistoryStorage | undefined {
  try { return globalThis.localStorage; } catch { return undefined; }
}

function validKey(key: unknown): key is string {
  return typeof key === "string" && /^(image|video):[1-9]\d*$/.test(key)
    && Number.isSafeInteger(Number(key.split(":")[1]));
}

/** Oldest to newest. A returned array is a snapshot, not live history. */
export function readLibraryHistory(storage = browserStorage()): string[] {
  try {
    const value: unknown = JSON.parse(storage?.getItem(HISTORY_KEY) ?? "[]");
    return Array.isArray(value) ? [...new Set(value.filter(validKey))].slice(-HISTORY_LIMIT) : [];
  } catch { return []; }
}

export function recentLibraryIDs(snapshot: readonly string[], media: "image" | "video"): number[] {
  return snapshot.filter(key => key.startsWith(`${media}:`)).map(key => Number(key.split(":")[1]));
}

/** Call only after a library response has been accepted for display. */
export function recordLibraryPage(pins: readonly Pin[], storage = browserStorage()): void {
  const history = new Set(readLibraryHistory(storage));
  for (const { key } of pins) {
    if (!validKey(key)) continue;
    history.delete(key);
    history.add(key);
  }
  try { storage?.setItem(HISTORY_KEY, JSON.stringify([...history].slice(-HISTORY_LIMIT))); } catch { /* Storage is optional. */ }
}

/** Fetch a complete prefix without exceeding the API's per-request limit. */
export async function loadLibraryPrefix<T>(
  limit: number,
  load: (limit: number, offset: number) => Promise<{ items: T[]; total: number }>,
): Promise<{ items: T[]; total: number }> {
  const items: T[] = [];
  let total = 0;
  do {
    const page = await load(Math.min(200, limit - items.length), items.length);
    total = page.total;
    items.push(...page.items);
    if (page.items.length === 0) break;
  } while (items.length < limit && items.length < total);
  return { items, total };
}
