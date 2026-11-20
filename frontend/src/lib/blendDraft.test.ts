import { describe, expect, it } from "vitest";
import { countChanges, pendingReferences } from "./blendDraft";

const use = (imageId: number) => ({ imageId, name: `Image ${imageId}` });
const avoid = (imageId: number) => ({ imageId, name: `Image ${imageId}`, role: "avoid" as const });
const applied = (references = [use(1)], text = "", textWeight = 0.5) => ({ references, text, textWeight });

describe("pendingReferences", () => {
  it("marks every reference as pending when no Blend is applied", () => {
    expect(pendingReferences([use(1), avoid(2)], null)).toEqual([true, true]);
  });

  it("marks only new references and role changes as pending", () => {
    expect(pendingReferences([use(1), avoid(2), use(3)], applied([use(1), use(2)]))).toEqual([false, true, true]);
  });

  it("matches uploaded references by file, not by name", () => {
    const file = new File(["a"], "same.png");
    const other = new File(["b"], "same.png");
    const draft = [{ file, name: "same.png" }, { file: other, name: "same.png" }];
    expect(pendingReferences(draft, applied([{ file, name: "same.png" }]))).toEqual([false, true]);
  });
});

describe("countChanges", () => {
  it("is zero when the draft equals the applied Blend", () => {
    expect(countChanges({ references: [use(1)], text: " sky ", textWeight: 0.5 }, applied([use(1)], "sky"))).toBe(0);
  });

  it("counts added, removed and re-roled references and a text change", () => {
    const draft = { references: [avoid(1), use(3)], text: "night", textWeight: 0.5 };
    expect(countChanges(draft, applied([use(1), use(2)], "sky"))).toBe(4);
  });

  it("counts a balance change only when the balance has an effect", () => {
    expect(countChanges({ references: [use(1)], text: "sky", textWeight: 0.8 }, applied([use(1)], "sky"))).toBe(1);
    expect(countChanges({ references: [use(1)], text: "", textWeight: 0.8 }, applied([use(1)], ""))).toBe(0);
  });

  it("counts every reference when no Blend is applied; plain text is not a pending change", () => {
    expect(countChanges({ references: [use(1), avoid(2)], text: "sky", textWeight: 0.5 }, null)).toBe(2);
    expect(countChanges({ references: [], text: "sky", textWeight: 0.5 }, null)).toBe(0);
  });
});
