import { beforeEach, expect, it } from "vitest";
import { get } from "svelte/store";
import { addLibraryReference, blendDraft, clearQueryImage, mode, pins, queryImage, setBlend, setLibrary, setQuery, setSimilar, submitBlend } from "./stores";
import type { Pin } from "./types";

const pin = (imageId: number, mediaType = "image") => ({ imageId, mediaType, title: `Pin ${imageId}`, filename: "image.jpg", thumbUrl: "/thumb.jpg" }) as Pin;
beforeEach(() => { setLibrary(); clearQueryImage(); pins.set([]); });

it("moves a stored video frame between roles without duplicates, even at the limit", () => {
  const video = pin(42, "video");
  addLibraryReference(video);
  for (let i = 1; i < 8; i++) addLibraryReference(pin(i));
  expect(addLibraryReference(video, "avoid")).toBe(true);
  expect(get(blendDraft).references).toHaveLength(8);
  expect(get(blendDraft).references[0]).toMatchObject({ imageId: 42, role: "avoid", mediaType: "video" });
  expect(get(queryImage)).toBeNull();
});

it("preserves submitted identity and unsent text, balance, and Use refs when adding Avoid", () => {
  setBlend([], "submitted", 0.75, undefined, [{ imageId: 1, name: "Use" }]);
  const submitted = get(queryImage);
  blendDraft.update(d => ({ ...d, steering: "unsent", textWeight: 0.25 }));
  addLibraryReference(pin(2), "avoid");
  expect(get(queryImage)).toBe(submitted);
  expect(get(blendDraft)).toMatchObject({ steering: "unsent", textWeight: 0.25 });
  expect(get(blendDraft).references.map(r => r.imageId)).toEqual([1, 2]);
  submitBlend(get(blendDraft).references, get(blendDraft).steering, get(blendDraft).textWeight);
  expect(get(queryImage)).toMatchObject({ imageIds: [1], negativeImageIds: [2], text: "unsent", textWeight: 0.25 });
  expect(get(queryImage)?.id).not.toBe(submitted?.id);
});

it("seeds Avoid from the submitted text search, not unsent input", () => {
  setQuery("forest");
  blendDraft.update(d => ({ ...d, searchValue: "unsent" }));
  addLibraryReference(pin(2), "avoid");
  expect(get(blendDraft).steering).toBe("forest");
  submitBlend(get(blendDraft).references, get(blendDraft).steering);
  expect(get(queryImage)).toMatchObject({ imageIds: [], negativeImageIds: [2], text: "forest" });
});

it("seeds legacy Similar with the anchor metadata from pins", () => {
  pins.set([pin(1, "video"), pin(2)]);
  setSimilar(1);
  addLibraryReference(pin(2), "avoid");
  expect(get(blendDraft).references).toMatchObject([{ imageId: 1, role: "use", previewUrl: "/thumb.jpg" }, { imageId: 2, role: "avoid" }]);
  expect(get(mode).mode).toBe("similar");
});

it("allows an Avoid-only Library draft but requires a positive basis on Apply", () => {
  addLibraryReference(pin(2), "avoid");
  expect(() => submitBlend(get(blendDraft).references)).toThrow(/Use reference or text/);
  expect(get(queryImage)).toBeNull();
  submitBlend(get(blendDraft).references, "forest");
  expect(get(queryImage)?.negativeImageIds).toEqual([2]);
});

it("keeps uploaded reference roles in the draft and submitted snapshot", () => {
  const file = new File(["x"], "avoid.png");
  submitBlend([{ file, name: file.name, role: "avoid" }], "forest");
  expect(get(queryImage)).toMatchObject({ files: [], negativeFiles: [file] });
  blendDraft.update(d => ({ ...d, references: d.references.map(r => ({ ...r, role: "use" })) }));
  expect(get(queryImage)?.negativeFiles).toEqual([file]);
});

it("rejects a frameless video without changing an uploaded Use reference", () => {
  const file = new File(["x"], "use.png");
  setBlend([file], "forest", 0.75);
  const draft = get(blendDraft);
  const submitted = get(queryImage);
  const video = { ...pin(42, "video"), imageId: undefined } as unknown as Pin;
  expect(addLibraryReference(video, "avoid")).toBe(false);
  expect(get(blendDraft)).toMatchObject({ references: draft.references, steering: "forest", textWeight: 0.75 });
  expect(get(blendDraft).references[0].role).not.toBe("avoid");
  expect(get(blendDraft).error).toMatch(/video.*no.*frame/i);
  expect(get(queryImage)).toBe(submitted);
});

it.each(["stored", "uploaded"])("does not use a %s Avoid reference as the submitted preview", kind => {
  const reference = kind === "stored"
    ? { imageId: 2, name: "Avoid image", previewUrl: "/avoid.jpg", role: "avoid" as const }
    : { file: new File(["x"], "avoid.png"), name: "avoid.png", role: "avoid" as const };
  submitBlend([reference], "forest");
  expect(get(queryImage)?.previewUrl).toBe("");
  submitBlend([reference, { imageId: 1, name: "Use image", previewUrl: "/use.jpg" }], "forest");
  expect(get(queryImage)?.previewUrl).toBe("/use.jpg");
});
