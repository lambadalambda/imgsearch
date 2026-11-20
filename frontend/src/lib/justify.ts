export interface TileSize {
  width: number;
  height: number;
}

const MIN_ASPECT = 0.5;
const MAX_ASPECT = 3;

/** Sizes for a justified grid: rows fill `width` at about `targetHeight`.
 *  Images are cropped to a clamped aspect ratio, so a panorama or a very tall
 *  screenshot cannot distort a row. The last row keeps the target height. */
export function justifyRows(aspects: readonly number[], width: number, targetHeight: number, gap: number): TileSize[] {
  if (width <= 0) return [];
  const sizes: TileSize[] = [];
  let row: number[] = [];
  let sum = 0;
  const flush = (height: number) => {
    for (const aspect of row) sizes.push({ width: Math.floor(aspect * height), height: Math.floor(height) });
    row = [];
    sum = 0;
  };
  for (const raw of aspects) {
    const aspect = Math.min(MAX_ASPECT, Math.max(MIN_ASPECT, raw > 0 ? raw : 1));
    row.push(aspect);
    sum += aspect;
    const height = (width - gap * (row.length - 1)) / sum;
    if (height <= targetHeight) flush(height);
  }
  if (row.length) flush(targetHeight);
  return sizes;
}
