import type { ImageRecord, Pin, SearchResult, VideoRecord } from "./types";

/** Build a media URL from a `storage_path` like "images/abc..." or "videos/abc...". */
export function mediaUrl(storagePath: string | undefined | null): string {
  if (!storagePath) return "";
  const trimmed = storagePath.replace(/^\/+/, "");
  return `/media/${trimmed}`;
}

/** Retry a failed image thumbnail with its original, but never retry a failed original. */
export function fallbackToOriginal(image: Pick<Element, "getAttribute" | "setAttribute">, originalUrl: string): void {
  if (originalUrl && image.getAttribute("src") !== originalUrl) {
    image.setAttribute("src", originalUrl);
  }
}

/** Convert backend `distance` (lower = closer) into a 0-1 similarity score. */
export function matchScore(distance: number | undefined): number | undefined {
  if (distance === undefined || distance === null || Number.isNaN(distance)) return undefined;
  return Math.max(0, Math.min(1, 1 - distance));
}

export function formatPercent(score: number | undefined): string {
  if (score === undefined) return "";
  return `${Math.round(score * 100)}%`;
}

export function formatDuration(ms: number | undefined): string {
  if (!ms || ms <= 0) return "";
  const seconds = Math.round(ms / 1000);
  const m = Math.floor(seconds / 60);
  const s = seconds % 60;
  return `${m}:${String(s).padStart(2, "0")}`;
}

export function trimTitle(text: string | undefined, max = 140): string {
  if (!text) return "";
  const cleaned = text.replace(/\s+/g, " ").trim();
  if (cleaned.length <= max) return cleaned;
  return cleaned.slice(0, max - 1).trimEnd() + "…";
}

/** Pick a best title for a pin: explicit title, first sentence of full text, else filename. */
export function deriveTitle(record: { title?: string; description?: string; full_description?: string; original_name?: string }): string {
  const explicitTitle = record.title?.trim();
  if (explicitTitle) return trimTitle(explicitTitle, 160);
  const desc = (record.full_description ?? record.description)?.trim();
  if (desc) {
    const firstSentence = desc.split(/(?<=[.!?])\s+/)[0] ?? desc;
    return trimTitle(firstSentence, 160);
  }
  return record.original_name ?? "Untitled";
}

export function deriveSummary(record: { summary?: string; description?: string; full_description?: string }): string | undefined {
  return (record.summary ?? record.description ?? record.full_description)?.trim() || undefined;
}

export function deriveFullDescription(record: { full_description?: string; description?: string; summary?: string }): string | undefined {
  return (record.full_description ?? record.description ?? record.summary)?.trim() || undefined;
}

function tagsIncludeNSFW(tags: string[] | undefined): boolean {
  if (!tags?.length) return false;
  return tags.some((tag) => tag.toLowerCase() === "nsfw");
}

export function pinFromImage(record: ImageRecord): Pin {
  const tags = record.tags ?? [];
  return {
    key: `image:${record.image_id}`,
    imageId: record.image_id,
    mediaType: "image",
    thumbUrl: mediaUrl(record.thumbnail_path || record.storage_path),
    mediaUrl: mediaUrl(record.storage_path),
    width: record.width,
    height: record.height,
    title: deriveTitle(record),
    summary: deriveSummary(record),
    fullDescription: deriveFullDescription(record),
    filename: record.original_name,
    tags,
    isNSFW: tagsIncludeNSFW(tags),
    createdAt: record.created_at,
    capturedAt: record.captured_at,
    randomRank: record.random_rank,
    recent: record.recent,
    annotationState: record.annotation_state,
    annotationUpdatedAt: record.annotation_updated_at,
  };
}

export function pinFromVideo(record: VideoRecord): Pin {
  const tags = record.tags ?? [];
  return {
    key: `video:${record.video_id}`,
    imageId: record.image_id,
    videoId: record.video_id,
    mediaType: "video",
    thumbUrl: mediaUrl(record.preview_path || record.storage_path),
    mediaUrl: mediaUrl(record.storage_path),
    width: record.preview_width || record.width,
    height: record.preview_height || record.height,
    title: deriveTitle(record),
    summary: deriveSummary(record),
    fullDescription: deriveFullDescription(record),
    transcriptText: record.transcript_text,
    filename: record.original_name,
    tags,
    durationMs: record.duration_ms,
    isNSFW: tagsIncludeNSFW(tags),
    mimeType: record.mime_type,
    createdAt: record.created_at,
    capturedAt: record.captured_at,
    randomRank: record.random_rank,
    recent: record.recent,
    annotationState: record.annotation_state,
    annotationUpdatedAt: record.annotation_updated_at,
  };
}

export function pinFromSearchResult(record: SearchResult): Pin {
  const thumb = mediaUrl(
    (record.media_type === "image" ? record.thumbnail_path : record.preview_path) || record.storage_path,
  );
  const media = mediaUrl(record.storage_path);
  const tags = record.tags ?? [];
  // Tag-based search results have no meaningful similarity score — `distance: 0`
  // would otherwise render as "100%". Skip the badge entirely for those.
  const score = record.search_source === "tag" ? undefined : matchScore(record.distance);
  return {
    key: `${record.media_type}:${record.video_id ?? record.image_id}`,
    imageId: record.image_id,
    videoId: record.video_id,
    mediaType: record.media_type,
    thumbUrl: thumb,
    mediaUrl: media,
    width: record.width,
    height: record.height,
    title: deriveTitle(record),
    summary: deriveSummary(record),
    fullDescription: deriveFullDescription(record),
    transcriptText: record.transcript_text,
    filename: record.original_name,
    tags,
    matchScore: score,
    distance: record.distance,
    matchTimestampMs: record.match_timestamp_ms,
    durationMs: record.duration_ms,
    isAnchor: record.is_anchor,
    isNSFW: tagsIncludeNSFW(tags),
    mimeType: record.mime_type,
  };
}

/**
 * Append `incoming` to `existing`, dropping any pin whose key is already
 * present. Offset-paginated modes can hand back an item twice when the
 * library shifts between pages, and a repeated key would crash the keyed
 * masonry list.
 */
export function appendUniquePins(existing: Pin[], incoming: Pin[]): Pin[] {
  const seen = new Set(existing.map((pin) => pin.key));
  const fresh = incoming.filter((pin) => {
    if (seen.has(pin.key)) return false;
    seen.add(pin.key);
    return true;
  });
  return fresh.length === 0 ? existing : [...existing, ...fresh];
}

const TAG_TONES = ["plum", "moss", "gold"] as const;
export type TagTone = (typeof TAG_TONES)[number];

/** Deterministic tone for a tag so the chip color stays stable across renders. */
export function tagTone(tag: string): TagTone | undefined {
  if (!tag) return undefined;
  let hash = 0;
  for (let i = 0; i < tag.length; i += 1) {
    hash = (hash * 31 + tag.charCodeAt(i)) >>> 0;
  }
  // Only colorize a third of tags to keep things calm.
  if (hash % 3 !== 0) return undefined;
  return TAG_TONES[(hash >> 2) % TAG_TONES.length];
}

export function pluralize(count: number, singular: string, plural?: string): string {
  return count === 1 ? singular : (plural ?? `${singular}s`);
}

export function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(0)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

export function formatCount(value: number): string {
  return value.toLocaleString();
}
