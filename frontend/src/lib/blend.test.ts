import { describe, it, expect, vi } from "vitest";
import { ApiError, searchByImage } from "./api";
import { requestErrorMessage } from "./requestError";

describe("Blend request", () => {
  it("sends repeated files and trimmed steering with group balance", async () => {
    const fetchMock = vi.spyOn(globalThis, "fetch").mockResolvedValue(new Response(JSON.stringify({ results: [], total: 0 })));
    const files = [new File(["a"], "a.png"), new File(["b"], "b.png")];
    await searchByImage({ files, text: " blue ", textWeight: 0.75 });
    const body = fetchMock.mock.calls[0][1]!.body as FormData;
    expect(body.getAll("file").map((file) => (file as File).name)).toEqual(["a.png", "b.png"]);
    expect(body.get("text")).toBe("blue");
    expect(body.get("text_weight")).toBe("0.75");
    fetchMock.mockRestore();
  });
  it("keeps single-image callers and omits balance without text", async () => {
    const fetchMock = vi.spyOn(globalThis, "fetch").mockResolvedValue(new Response('{"results":[]}'));
    await searchByImage({ file: new File(["a"], "a.png"), textWeight: 1 });
    const body = fetchMock.mock.calls[0][1]!.body as FormData;
    expect(body.getAll("file")).toHaveLength(1);
    expect(body.has("text_weight")).toBe(false);
    fetchMock.mockRestore();
  });
  it("rejects invalid counts, byte totals, and non-finite balance before fetching", async () => {
    const file = new File(["a"], "a.png");
    for (const files of [[], Array(9).fill(file)]) {
      await expect(searchByImage({ files })).rejects.toThrow(/1 to 8/);
    }
    const large = new Blob();
    Object.defineProperty(large, "size", { value: 64 * 1024 * 1024 + 1 });
    await expect(searchByImage({ files: [large] })).rejects.toThrow(/64 MiB/);
    for (const textWeight of [NaN, Infinity, -0.1, 1.1]) {
      await expect(searchByImage({ file, text: "blue", textWeight })).rejects.toThrow(/between 0 and 1/);
    }
  });
});


describe("Library Blend request", () => {
  it("sends library IDs without files and supports mixed references", async () => {
    const fetchMock = vi.spyOn(globalThis, "fetch").mockImplementation(async () => new Response('{"results":[]}'));
    try {
      await searchByImage({ imageIds: [12, 34] });
      let body = fetchMock.mock.calls[0][1]!.body as FormData;
      expect(body.getAll("image_id")).toEqual(["12", "34"]);
      expect(body.getAll("file")).toEqual([]);
      await searchByImage({ imageIds: [12], file: new File(["x"], "x.png") });
      body = fetchMock.mock.calls[1][1]!.body as FormData;
      expect(body.getAll("image_id")).toEqual(["12"]);
      expect(body.getAll("file")).toHaveLength(1);
    } finally { fetchMock.mockRestore(); }
  });
  it("rejects duplicate IDs and combined counts above eight", async () => {
    await expect(searchByImage({ imageIds: [12, 12] })).rejects.toThrow(/already|duplicate/i);
    await expect(searchByImage({ imageIds: [1,2,3,4,5,6,7,8], file: new Blob() })).rejects.toThrow(/1 to 8/);
  });
});

it("shows actionable library reference errors only for image search", () => {
  for (const status of [404, 409]) {
    const error = new ApiError(status, "Reference image is unavailable. Choose another image.");
    expect(requestErrorMessage(error, true)).toBe(error.message);
    expect(requestErrorMessage(error)).not.toBe(error.message);
  }
});

it("sends Use and Avoid references in separate multipart fields", async () => {
  const fetchMock = vi.spyOn(globalThis, "fetch").mockImplementation(async () => new Response('{"results":[]}'));
  try {
    await searchByImage({ files: [new File(["a"], "use.png")], imageIds: [1],
      negativeFiles: [new File(["b"], "avoid.png")], negativeImageIds: [2], text: " blue " });
    const body = fetchMock.mock.calls[0][1]!.body as FormData;
    expect(body.getAll("image_id")).toEqual(["1"]);
    expect(body.getAll("negative_image_id")).toEqual(["2"]);
    expect((body.get("negative_file") as File).name).toBe("avoid.png");
    expect((body.get("file") as File).name).toBe("use.png");
    await searchByImage({ negativeImageIds: [2], text: "blue" });
    await expect(searchByImage({ negativeImageIds: [2] })).rejects.toThrow(/reference or search text/);
    await expect(searchByImage({ imageIds: [1], negativeImageIds: [1] })).rejects.toThrow(/already|duplicate/i);
    await expect(searchByImage({ imageIds: [1], negativeImageIds: [2,3,4,5,6,7,8,9] })).rejects.toThrow(/1 to 8/);
    const large = new Blob();
    Object.defineProperty(large, "size", { value: 64 * 1024 * 1024 });
    await expect(searchByImage({ files: [new Blob(["x"])], negativeFiles: [large] })).rejects.toThrow(/64 MiB/);
  } finally { fetchMock.mockRestore(); }
});
