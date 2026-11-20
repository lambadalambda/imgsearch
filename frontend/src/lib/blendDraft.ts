import type { BlendReference, BlendRole } from "./stores";

/** The Blend that the current results show. */
export interface AppliedBlend {
  references: readonly BlendReference[];
  text: string;
  textWeight: number;
}

export interface BlendDraftState {
  references: readonly BlendReference[];
  text: string;
  textWeight: number;
}

const roleOf = (reference: BlendReference): BlendRole => reference.role ?? "use";
/** Library references match by image ID, uploads by the file object. */
const keyOf = (reference: BlendReference): unknown => reference.imageId ?? reference.file;

function appliedRoles(applied: AppliedBlend | null): Map<unknown, BlendRole> {
  return new Map((applied?.references ?? []).map((reference) => [keyOf(reference), roleOf(reference)]));
}

/** For each draft reference: true when the results do not yet use it with this role. */
export function pendingReferences(draft: readonly BlendReference[], applied: AppliedBlend | null): boolean[] {
  const roles = appliedRoles(applied);
  return draft.map((reference) => roles.get(keyOf(reference)) !== roleOf(reference));
}

/** Number of draft edits that "Update results" would apply. */
export function countChanges(draft: BlendDraftState, applied: AppliedBlend | null): number {
  const pending = pendingReferences(draft.references, applied).filter(Boolean).length;
  if (!applied) return pending;
  const draftKeys = new Set(draft.references.map(keyOf));
  const removed = applied.references.filter((reference) => !draftKeys.has(keyOf(reference))).length;
  const text = draft.text.trim();
  const textChanged = text !== applied.text ? 1 : 0;
  const balanceMatters = text !== "" && draft.references.some((reference) => roleOf(reference) === "use");
  const balanceChanged = balanceMatters && draft.textWeight !== applied.textWeight ? 1 : 0;
  return pending + removed + textChanged + balanceChanged;
}
