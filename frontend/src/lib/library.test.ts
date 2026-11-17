import { describe, expect, it, vi } from "vitest";
import { combineLibraryPins, newLibrarySeed, readLibraryHistory, recordLibraryPage, recentLibraryIDs, loadLibraryPrefix } from "./library";
import type { Pin } from "./types";
import { listImages, listVideos } from "./api";
import { pinFromImage, pinFromVideo } from "./utils";

function pin(key: string, createdAt?: string, capturedAt?: string): Pin {
  return { key, imageId: Number(key.split(":")[1]), videoId: key.startsWith("video") ? Number(key.split(":")[1]) : undefined, mediaType: key.startsWith("video") ? "video" : "image", thumbUrl: "", mediaUrl: "", title: key, tags: [], createdAt, capturedAt } as unknown as Pin;
}

describe("newLibrarySeed", () => {
  it("produces 31-bit seeds", () => {
    for (let i = 0; i < 20; i += 1) {
      const seed = newLibrarySeed();
      expect(seed).toBeGreaterThanOrEqual(0);
      expect(seed).toBeLessThan(0x80000000);
    }
  });
});

describe("combineLibraryPins", () => {
  it("sorts newest first with stable media-type and numeric ID ties", () => {
    const out = combineLibraryPins(
      [pin("image:1", "2026-01-01T00:00:00Z"), pin("image:2", "2026-03-01T00:00:00Z")],
      [pin("video:1", "2026-02-01T00:00:00Z"), pin("video:2", "2026-03-01T00:00:00Z")],
      "newest",
    );
    expect(out.map((p) => p.key)).toEqual(["video:2", "image:2", "video:1", "image:1"]);
  });
  it("sorts by capture time with upload time as the fallback, accepting SQLite timestamps", () => {
    const out = combineLibraryPins(
      [pin("image:1", "2026-01-01 00:00:00", "2019-06-01 12:00:00"), pin("image:2", "2026-03-01 00:00:00", "")],
      [pin("video:1", "2026-02-01 00:00:00")],
      "captured",
    );
    expect(out.map((p) => p.key)).toEqual(["image:2", "video:1", "image:1"]);
  });
  it.each(["newest", "captured"] as const)("keeps numeric-ID pagination prefixes for %s", (sort) => {
    const timestamp = "2026-03-01 00:00:00";
    const images = Array.from({ length: 110 }, (_, i) => pin(`image:${110 - i}`, timestamp));
    // Videos have no captured_at; Date taken uses their upload time.
    const videos = [pin("video:10", timestamp), pin("video:9", timestamp)];
    const full = combineLibraryPins(images, videos, sort);
    expect(full.filter(p => p.mediaType === "image").map(p => p.imageId)).toEqual(images.map(p => p.imageId));
    const pages = [48, 96, 144].flatMap((n) =>
      combineLibraryPins(images.slice(0, n), videos.slice(0, n), sort).slice(n - 48, n));
    expect(pages).toEqual(full);
  });
  it("merges backend ranks, keeps pagination prefixes, and puts recent items last", () => {
    const ranked = (key: string, randomRank: number, recent = false) => ({ ...pin(key), randomRank, recent });
    const images = [ranked("image:1", 10), ranked("image:2", 20), ranked("image:3", 5, true)];
    const videos = [ranked("video:1", 30), ranked("video:2", 40), ranked("video:3", 1, true)];
    const full = combineLibraryPins(images, videos, "random");
    expect(full.map(p => p.key)).toEqual(["image:1", "image:2", "video:1", "video:2", "video:3", "image:3"]);
    for (let n = 1; n <= 6; n++) {
      expect(combineLibraryPins(images.slice(0, n), videos.slice(0, n), "random").slice(0, n)).toEqual(full.slice(0, n));
    }
    expect(combineLibraryPins(images, [], "random")).toEqual(images);
  });
});

describe("library history", () => {
  it("keeps the last 200 distinct displayed items and leaves shuffle snapshots unchanged", () => {
    let value: string | null = null;
    const storage = { getItem: () => value, setItem: (_key: string, next: string) => { value = next; } };
    const snapshot = readLibraryHistory(storage);
    recordLibraryPage(Array.from({ length: 205 }, (_, i) => pin(`image:${i + 1}`)), storage);
    recordLibraryPage([pin("image:6"), pin("video:6")], storage);
    const history = readLibraryHistory(storage);
    expect(snapshot).toEqual([]);
    expect(history).toHaveLength(200);
    expect(history.slice(-2)).toEqual(["image:6", "video:6"]);
    expect(recentLibraryIDs(history, "video")).toEqual([6]);
    expect(recentLibraryIDs(history, "image")).not.toContain(7);
  });

  it("ignores corrupt history and blocked storage", () => {
    const storage = { getItem: () => 'not JSON', setItem: () => { throw new Error("blocked"); } };
    expect(readLibraryHistory(storage)).toEqual([]);
    expect(() => recordLibraryPage([pin("image:1")], storage)).not.toThrow();
    storage.getItem = () => '["video:3", "image:-1", "bad", 4, "video:3"]';
    expect(readLibraryHistory(storage)).toEqual(["video:3"]);
  });
});

it("loads a mixed-merge prefix beyond the API's 200-item page cap", async () => {
  const all = Array.from({ length: 450 }, (_, i) => pin(`image:${i + 1}`));
  const calls: number[][] = [];
  const result = await loadLibraryPrefix(420, async (limit, offset) => {
    calls.push([limit, offset]);
    return { items: all.slice(offset, offset + Math.min(limit, 200)), total: all.length };
  });
  expect(result.items).toEqual(all.slice(0, 420));
  expect(result.total).toBe(450);
  expect(calls.every(([limit]) => limit <= 200)).toBe(true);
});

it("passes a shuffle snapshot to each API and preserves backend ranks on pins", async () => {
  const fetch = vi.fn().mockImplementation((url: string) => Promise.resolve(new Response(JSON.stringify(
    url.startsWith("/api/images")
      ? { images: [{ image_id: 1, random_rank: 10, recent: true }], total: 1 }
      : { videos: [{ video_id: 2, image_id: 50, random_rank: 20 }], total: 1 },
  ))));
  vi.stubGlobal("fetch", fetch);
  try {
    const snapshot = ["image:1", "video:2"];
    const options = { order: "random" as const, seed: 7, includeNSFW: true };
    const images = await listImages({ ...options, recentIDs: recentLibraryIDs(snapshot, "image") });
    const videos = await listVideos({ ...options, recentIDs: recentLibraryIDs(snapshot, "video") });
    const combined = combineLibraryPins(images.images.map(pinFromImage), videos.videos.map(pinFromVideo), "random");
    expect(combined.map(p => p.key)).toEqual(["video:2", "image:1"]);
    expect(combined.map(p => p.randomRank)).toEqual([20, 10]);
    for (const [i, [url]] of fetch.mock.calls.entries()) {
      const params = new URL(String(url), "http://local").searchParams;
      expect(params.get("seed")).toBe("7");
      expect(params.get("recent_ids")).toBe(String(i + 1));
      expect(params.get("include_nsfw")).toBe("1");
    }
  } finally { vi.unstubAllGlobals(); }
});
