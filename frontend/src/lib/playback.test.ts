import { expect, test } from "vitest";
import { fallbackURL } from "./playback";

const original = `/media/videos/${"a".repeat(64)}`;
test("retry unsupported and undecodable media once, not network errors", () => {
  const mp4 = `/media/playback/${"a".repeat(64)}.mp4`;
  expect(fallbackURL(original, 4)).toBe(mp4);
  expect(fallbackURL(original, 3)).toBe(mp4);
  expect(fallbackURL(original, 2)).toBeNull();
  expect(fallbackURL(mp4, 4)).toBeNull();
});
