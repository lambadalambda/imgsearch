import { describe, expect, it } from "vitest";
import { formatBytes } from "./utils";
import {
  UPLOAD_ACCEPT,
  UPLOAD_BATCH_MAX_BYTES,
  UPLOAD_BATCH_MAX_FILES,
  candidateFromFile,
  candidateKey,
  collectDroppedCandidates,
  isHiddenPath,
  isSupportedMediaFile,
  outcomesForBatch,
  planUploadBatches,
  uploadLimitFor,
  type DropEntry,
  type DropItem,
  type UploadCandidate,
} from "./uploadQueue";

function candidate(name: string, size = 10, path = name, modified = 0): UploadCandidate {
  const file = new File(["x".repeat(1)], name, { lastModified: modified });
  Object.defineProperty(file, "size", { value: size });
  return { file, path };
}

describe("isSupportedMediaFile", () => {
  it("accepts supported images and videos by MIME type", () => {
    expect(isSupportedMediaFile({ name: "a.png", type: "image/png" })).toBe(true);
    expect(isSupportedMediaFile({ name: "a.avif", type: "image/avif" })).toBe(true);
    expect(isSupportedMediaFile({ name: "a.mp4", type: "video/mp4" })).toBe(true);
    expect(isSupportedMediaFile({ name: "a.webm", type: "video/webm" })).toBe(true);
  });

  it("falls back to the extension when the browser reports no MIME type", () => {
    expect(isSupportedMediaFile({ name: "clip.MKV", type: "" })).toBe(true);
    expect(isSupportedMediaFile({ name: "clip.mov" })).toBe(true);
    expect(isSupportedMediaFile({ name: "still.webp" })).toBe(true);
  });

  it("accepts the image/jpg alias some servers use for JPEGs", () => {
    expect(isSupportedMediaFile({ name: "photo", type: "image/jpg" })).toBe(true);
  });

  it("falls back to the extension for generic MIME types, like the server's sniffing", () => {
    expect(isSupportedMediaFile({ name: "clip.mkv", type: "application/octet-stream" })).toBe(true);
    expect(isSupportedMediaFile({ name: "still.avif", type: "application/octet-stream" })).toBe(true);
    expect(isSupportedMediaFile({ name: "clip.mp4", type: "application/mp4" })).toBe(true);
  });

  it("rejects everything else", () => {
    expect(isSupportedMediaFile({ name: "notes.txt", type: "text/plain" })).toBe(false);
    expect(isSupportedMediaFile({ name: "archive.zip", type: "application/zip" })).toBe(false);
    expect(isSupportedMediaFile({ name: "photo.heic", type: "image/heic" })).toBe(false);
    expect(isSupportedMediaFile({ name: ".DS_Store" })).toBe(false);
    expect(isSupportedMediaFile({ name: "noextension" })).toBe(false);
  });
});

describe("UPLOAD_ACCEPT", () => {
  it("lists every extension the accept predicate understands", () => {
    for (const ext of [".png", ".jpg", ".jpeg", ".webp", ".avif", ".mp4", ".mov", ".webm", ".mkv"]) {
      expect(UPLOAD_ACCEPT.split(",")).toContain(ext);
    }
  });
});

describe("uploadLimitFor", () => {
  it("uses the video limit for video MIME types and video extensions", () => {
    expect(uploadLimitFor({ name: "a.mp4", type: "video/mp4" }).mediaType).toBe("video");
    expect(uploadLimitFor({ name: "a.mkv", type: "" }).mediaType).toBe("video");
    expect(uploadLimitFor({ name: "a.mkv", type: "application/octet-stream" }).mediaType).toBe("video");
    expect(uploadLimitFor({ name: "a.jpg", type: "image/jpeg" }).mediaType).toBe("image");
  });
});

describe("candidateFromFile", () => {
  it("prefers an explicit path and otherwise uses the base name", () => {
    const file = new File(["x"], "img.png", { type: "image/png" });
    expect(candidateFromFile(file).path).toBe("img.png");
    expect(candidateFromFile(file, "trip/day2/img.png").path).toBe("trip/day2/img.png");
  });
});

describe("planUploadBatches", () => {
  it("returns nothing for an empty selection", () => {
    expect(planUploadBatches([])).toEqual([]);
  });

  it("splits by file count while keeping submission order", () => {
    const items = ["a", "b", "c", "d", "e"].map((name) => candidate(`${name}.png`, 1, `${name}.png`));
    const batches = planUploadBatches(items, { maxFiles: 2, maxBytes: 10_000 });
    expect(batches.map((b) => b.map((c) => c.path))).toEqual([
      ["a.png", "b.png"],
      ["c.png", "d.png"],
      ["e.png"],
    ]);
  });

  it("splits by byte budget and gives an oversized file its own batch", () => {
    const gib = 1024 * 1024 * 1024;
    const items = [
      candidate("a.mp4", 2 * gib, "a.mp4"),
      candidate("b.mp4", 2 * gib, "b.mp4"),
      candidate("c.mp4", 2 * gib, "c.mp4"),
    ];
    const batches = planUploadBatches(items, { maxFiles: 8, maxBytes: 4 * gib });
    expect(batches.map((b) => b.map((c) => c.path))).toEqual([["a.mp4", "b.mp4"], ["c.mp4"]]);

    const alone = planUploadBatches([candidate("big.mp4", 8 * gib)], { maxFiles: 8, maxBytes: 4 * gib });
    expect(alone.map((b) => b.length)).toEqual([1]);
  });

  it("defaults to the shared per-request budget", () => {
    const items = Array.from({ length: UPLOAD_BATCH_MAX_FILES + 3 }, (_, i) => candidate(`${i}.png`));
    const batches = planUploadBatches(items);
    expect(batches.map((b) => b.length)).toEqual([UPLOAD_BATCH_MAX_FILES, 3]);
    expect(UPLOAD_BATCH_MAX_FILES).toBeLessThan(32);
    expect(UPLOAD_BATCH_MAX_BYTES).toBe(4 * 1024 * 1024 * 1024);
  });
});

describe("candidateKey", () => {
  it("identifies a re-picked file by path, size and modification time", () => {
    const a = candidate("a.png", 10, "trip/a.png", 111);
    expect(candidateKey(a)).toBe(candidateKey(candidate("a.png", 10, "trip/a.png", 111)));
    // Same name in another folder, another size, or a newer mtime are new files.
    expect(candidateKey(a)).not.toBe(candidateKey(candidate("a.png", 10, "other/a.png", 111)));
    expect(candidateKey(a)).not.toBe(candidateKey(candidate("a.png", 11, "trip/a.png", 111)));
    expect(candidateKey(a)).not.toBe(candidateKey(candidate("a.png", 10, "trip/a.png", 222)));
  });
});

describe("outcomesForBatch", () => {
  it("maps response entries onto rows by index and defaults to failure", () => {
    const outcomes = outcomesForBatch(
      [
        { filename: "a.png", media_type: "image", image_id: 1 },
        { filename: "a.png", media_type: "image", duplicate: true },
        { filename: "b.png", media_type: "image", error: "unsupported media format" },
      ] as never,
      4,
    );
    expect(outcomes.map((o) => o.kind)).toEqual(["created", "duplicate", "failed", "failed"]);
    expect(outcomes[2]).toMatchObject({ message: "unsupported media format" });
    expect(outcomes[3]).toMatchObject({ message: "no result returned" });
  });
});

describe("isHiddenPath", () => {
  it("flags dotfiles and dotfolders anywhere in the path", () => {
    expect(isHiddenPath(".DS_Store")).toBe(true);
    expect(isHiddenPath("trip/._IMG_0001.JPG")).toBe(true);
    expect(isHiddenPath("trip/.git/config.jpg")).toBe(true);
    expect(isHiddenPath("trip/day1/img.jpg")).toBe(false);
    expect(isHiddenPath("trip/my.folder/img.jpg")).toBe(false);
  });
});

describe("formatBytes", () => {
  it("formats byte counts compactly", () => {
    expect(formatBytes(512)).toBe("512 B");
    expect(formatBytes(2048)).toBe("2 KB");
    expect(formatBytes(5 * 1024 * 1024)).toBe("5.0 MB");
  });
});

// A minimal stand-in for the FileSystemEntry tree that drag-and-drop exposes.
function fileEntry(fullPath: string, name: string): DropEntry {
  return {
    isFile: true,
    isDirectory: false,
    name,
    fullPath,
    file: (ok) => ok(new File(["x"], name, { type: "image/png" })),
  };
}

function dirEntry(fullPath: string, name: string, children: DropEntry[][]): DropEntry {
  let batch = 0;
  return {
    isFile: false,
    isDirectory: true,
    name,
    fullPath,
    createReader: () => ({
      readEntries: (ok) => {
        const page = children[batch] ?? [];
        batch += 1;
        ok(page);
      },
    }),
  };
}

describe("collectDroppedCandidates", () => {
  it("walks nested folders, keeps relative paths and skips dotfiles", async () => {
    const tree = dirEntry("/trip", "trip", [
      [
        fileEntry("/trip/one.png", "one.png"),
        fileEntry("/trip/.DS_Store", ".DS_Store"),
        dirEntry("/trip/day2", "day2", [[fileEntry("/trip/day2/two.png", "two.png")], []]),
      ],
    ]);

    const out = await collectDroppedCandidates([{ webkitGetAsEntry: () => tree }]);
    expect(out.map((c) => c.path)).toEqual(["trip/one.png", "trip/day2/two.png"]);
    expect(out.map((c) => c.file.name)).toEqual(["one.png", "two.png"]);
  });

  it("reads directory batches until the reader reports an empty page", async () => {
    const tree = dirEntry("/many", "many", [
      [fileEntry("/many/a.png", "a.png")],
      [fileEntry("/many/b.png", "b.png")],
      [],
    ]);
    const out = await collectDroppedCandidates([{ webkitGetAsEntry: () => tree }]);
    expect(out.map((c) => c.path)).toEqual(["many/a.png", "many/b.png"]);
  });

  it("falls back to getAsFile when the browser exposes no entry", async () => {
    const file = new File(["x"], "flat.png", { type: "image/png" });
    const out = await collectDroppedCandidates([{ getAsFile: () => file }]);
    expect(out.map((c) => c.path)).toEqual(["flat.png"]);
  });

  it("reads every item while the drop event is still alive", async () => {
    // Browsers invalidate the DataTransferItemList once the drop handler
    // returns, so the entries must be captured before the first await.
    let alive = true;
    const snapshotSensitive = (fullPath: string): DropItem => ({
      webkitGetAsEntry: () => {
        if (!alive) throw new Error("data store is gone");
        return dirEntry(fullPath, fullPath.slice(1), [
          [
            {
              isFile: true,
              isDirectory: false,
              name: "img.png",
              fullPath: `${fullPath}/img.png`,
              file: (ok) => ok(new File(["x"], "img.png", { type: "image/png" })),
            },
          ],
          [],
        ]);
      },
    });
    const pending = collectDroppedCandidates([snapshotSensitive("/one"), snapshotSensitive("/two")]);
    alive = false;
    const out = await pending;
    expect(out.map((c) => c.path)).toEqual(["one/img.png", "two/img.png"]);
  });

  it("skips a dropped hidden folder", async () => {
    const out = await collectDroppedCandidates([
      { webkitGetAsEntry: () => dirEntry("/.git", ".git", [[fileEntry("/.git/x.png", "x.png")]]) },
    ]);
    expect(out).toEqual([]);
  });

  it("survives entries that fail to read", async () => {
    const broken: DropEntry = {
      isFile: true,
      isDirectory: false,
      name: "bad.png",
      fullPath: "/bad.png",
      file: (_ok, err) => err?.(new Error("gone")),
    };
    const out = await collectDroppedCandidates([
      { webkitGetAsEntry: () => broken },
      { webkitGetAsEntry: () => fileEntry("/ok.png", "ok.png") },
    ]);
    expect(out.map((c) => c.path)).toEqual(["ok.png"]);
  });
});
