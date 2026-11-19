import { describe, it, expect, vi } from "vitest";
import { searchByImage } from "./api";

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
