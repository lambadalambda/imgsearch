import { describe, expect, it } from "vitest";
import { justifyRows } from "./justify";

const row = (sizes: { width: number; height: number }[], y = sizes[0].height) => sizes.filter((s) => s.height === y);

describe("justifyRows", () => {
  it("fills each full row to the container width at one height", () => {
    const sizes = justifyRows([1.5, 1, 0.75, 1.5, 1, 1.33, 0.66, 1.5], 1000, 200, 4);
    const first = row(sizes);
    const used = first.reduce((sum, s) => sum + s.width, 0) + 4 * (first.length - 1);
    expect(first.length).toBeGreaterThan(1);
    expect(used).toBeLessThanOrEqual(1000);
    expect(used).toBeGreaterThan(1000 - first.length);
    expect(first[0].height).toBeLessThanOrEqual(200);
  });

  it("keeps the last row at the target height instead of stretching it", () => {
    expect(justifyRows([1, 1], 1000, 200, 4)).toEqual([
      { width: 200, height: 200 },
      { width: 200, height: 200 },
    ]);
  });

  it("limits extreme aspect ratios so one item cannot take a sliver or a whole row strip", () => {
    const [panorama, tall] = justifyRows([8, 0.1], 1000, 200, 4);
    expect(panorama.width).toBe(600);
    expect(tall.width).toBe(100);
  });

  it("never makes an item wider than the container", () => {
    expect(justifyRows([3], 300, 200, 4)).toEqual([{ width: 300, height: 100 }]);
  });

  it("returns nothing before the container has a width", () => {
    expect(justifyRows([1, 1], 0, 200, 4)).toEqual([]);
  });
});
