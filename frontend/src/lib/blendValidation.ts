export interface BlendInputs {
  files?: readonly (File | Blob)[];
  imageIds?: readonly number[];
  negativeFiles?: readonly (File | Blob)[];
  negativeImageIds?: readonly number[];
  text?: string;
  textWeight?: number;
}

/** Both roles share one reference count and upload budget. */
export function validateBlend({ files = [], imageIds = [], negativeFiles = [], negativeImageIds = [], text = "", textWeight = 0.5 }: BlendInputs): void {
  const ids = [...imageIds, ...negativeImageIds];
  const uploads = [...files, ...negativeFiles];
  const count = ids.length + uploads.length;
  if (!count || count > 8) throw new Error("Choose 1 to 8 reference images.");
  if (new Set(ids).size !== ids.length) throw new Error("This image is already a reference.");
  if (!files.length && !imageIds.length && !text.trim()) throw new Error("Add a More like this reference or search text first.");
  if (uploads.reduce((sum, file) => sum + file.size, 0) > 64 * 1024 * 1024) throw new Error("Reference images must total 64 MiB or less.");
  if (!Number.isFinite(textWeight) || textWeight < 0 || textWeight > 1) throw new Error("Text weight must be between 0 and 1.");
}
