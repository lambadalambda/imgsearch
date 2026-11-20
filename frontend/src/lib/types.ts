export type MediaType = "image" | "video";

export type AnnotationState = "queued" | "annotating" | "failed" | "done" | "none";

export interface ImageRecord {
  random_rank?: number;
  recent?: boolean;
  image_id: number;
  original_name: string;
  storage_path: string;
  thumbnail_path?: string;
  mime_type: string;
  /** Available in duplicate discovery when the stored file can be read safely. */
  file_size_bytes?: number;
  width: number;
  height: number;
  index_state: string;
  created_at?: string;
  /** EXIF capture time when known, else the upload time. */
  captured_at?: string;
  annotation_state?: AnnotationState;
  annotation_updated_at?: string;
  title?: string;
  summary?: string;
  description?: string;
  full_description?: string;
  tags?: string[];
}

export interface VideoRecord extends ImageRecord {
  transcript_text?: string;
  video_id: number;
  preview_path?: string;
  preview_width?: number;
  preview_height?: number;
  duration_ms?: number;
  frame_count?: number;
}

export interface SearchResult {
  transcript_text?: string;
  image_id: number;
  media_type: MediaType;
  video_id?: number;
  preview_path?: string;
  match_timestamp_ms?: number;
  mime_type: string;
  duration_ms?: number;
  width: number;
  height: number;
  frame_count?: number;
  distance: number;
  original_name: string;
  storage_path: string;
  thumbnail_path?: string;
  title?: string;
  summary?: string;
  description?: string;
  full_description?: string;
  tags?: string[];
  is_anchor?: boolean;
  /** Tag-based searches set this to "tag" so the UI can suppress similarity badges. */
  search_source?: "tag" | "embedding" | string;
}

export interface SearchDebug {
  duration_ms?: number;
  index_backend?: string;
  index_strategy?: string;
  quantization?: string;
}

export interface ImagesPage {
  images: ImageRecord[];
  total: number;
}

export interface VideosPage {
  videos: VideoRecord[];
  total: number;
}

export interface SearchResponse {
  results: SearchResult[];
  total: number;
  debug?: SearchDebug;
}

export interface TagCloudEntry {
  tag: string;
  count: number;
}

export interface TagCloudResponse {
  tags: TagCloudEntry[];
}

export interface QueueStats {
  total: number;
  tracked: number;
  missing: number;
  annotations_missing: number;
  runnable: number;
  pending: number;
  leased: number;
  done: number;
  failed: number;
  oldest_runnable_age_seconds: number;
}

export interface JobKindStats {
  waiting?: number;
  processing?: number;
  tracked: number;
  runnable: number;
  pending: number;
  leased: number;
  done: number;
  failed: number;
  oldest_runnable_age_seconds: number;
}

export interface FailureItem {
  job_id: number;
  kind: string;
  media_type: MediaType;
  image_id?: number;
  video_id?: number;
  original_name: string;
  attempts: number;
  last_error: string;
  updated_at: string;
}

export interface BuildInfo {
  version: string;
  commit: string;
  date: string;
}

export type CapabilityState = "configured" | "disabled" | "unconfigured" | "unknown";

export interface StatsResponse {
  capabilities?: { worker: "local" | "unknown"; annotations: CapabilityState; transcription: CapabilityState };
  video_transcription_empty?: number;
  build?: BuildInfo;
  images_total: number;
  standalone_images_total: number;
  video_frame_images_total?: number;
  videos_total: number;
  queue?: QueueStats;
  image_annotation_expected?: number;
  image_annotation_missing?: number;
  video_annotation_expected?: number;
  video_annotation_missing?: number;
  video_transcription_expected?: number;
  video_transcription_missing?: number;
  job_kinds?: Record<string, JobKindStats>;
  recent_failures?: FailureItem[];
}

export interface UploadEntry {
  filename: string;
  media_type: MediaType;
  image_id?: number;
  video_id?: number;
  sha256?: string;
  duplicate?: boolean;
  error?: string;
}

export interface UploadBatchResponse {
  uploads: UploadEntry[];
  created: number;
  duplicates: number;
  failed: number;
}

/** A unified pin used by the masonry grid, abstracting over images, videos,
 *  and search results. */
export interface Pin {
  randomRank?: number;
  recent?: boolean;
  /** Stable id for the DOM key; combines media type + id. */
  key: string;
  imageId: number;
  videoId?: number;
  mediaType: MediaType;
  /** URL to render in the thumbnail. */
  thumbUrl: string;
  /** URL to play / open in a lightbox. */
  mediaUrl: string;
  width: number;
  height: number;
  title: string;
  summary?: string;
  fullDescription?: string;
  transcriptText?: string;
  filename: string;
  tags: string[];
  /** 0-1 similarity (1 - distance) when this pin came from a search result. */
  matchScore?: number;
  /** Raw backend vector distance; lower is closer. Used for Feed reranking. */
  distance?: number;
  /** Match offset within a video, when applicable. */
  matchTimestampMs?: number;
  /** Duration in ms for video pins. */
  durationMs?: number;
  /** ISO-ish backend creation timestamp. Used for client-side mixed-media sorting. */
  createdAt?: string;
  capturedAt?: string;
  /** Annotation progress for the badge; undefined when unknown (search results). */
  annotationState?: AnnotationState;
  annotationUpdatedAt?: string;
  /** Whether this is the anchor of a similar-search. */
  isAnchor?: boolean;
  /** Whether this pin is currently flagged as NSFW (best-effort, derived from tags). */
  isNSFW?: boolean;
  /** Stored media MIME type (e.g. video/mp4). Populated for video pins so the
   *  Feed launcher can call canPlayType() before opening. */
  mimeType?: string;
}

/** Shapes for /api/settings. */
export type AnnotationBackend = "native" | "openai";
export type NativeVariant = "e4b" | "26b";
export type TranscriptionModel = string;
export interface TranscriptionModelOption {
  family?: string;
  languages?: string[];
  long_form_strategy?: string;
  id: TranscriptionModel;
  name: string;
  size_bytes: number;
}
export type VideoAnnotationMode = "frame_descriptions" | "direct_frames";

export interface OpenAISettingsView {
  base_url: string;
  api_key_set: boolean;
  model: string;
  timeout_seconds: number;
  concurrency: number;
}

export interface AnnotationOutputTokens {
  image: number;
  image_retry: number;
  video_frame: number;
  video_frame_retry: number;
  video: number;
  video_retry: number;
}

export interface AnnotationSettingsView {
  transcription_model?: TranscriptionModel;
  video_mode?: VideoAnnotationMode;
  video_frame_count?: number;
  backend: AnnotationBackend;
  native_variant: NativeVariant;
  openai: OpenAISettingsView;
  output_tokens: AnnotationOutputTokens;
}

export interface ActiveAnnotation {
  backend: string;
  model: string;
  detail?: string;
  settings_version: number;
  source: "worker" | "settings";
}

export interface SettingsResponse {
  transcription_models?: TranscriptionModelOption[];
  version: number;
  annotation: AnnotationSettingsView;
  native_variant_locked: boolean;
  annotations_disabled: boolean;
  active?: ActiveAnnotation;
  active_error?: string;
}

/** Request body for PUT /api/settings and the remote probe endpoints. A
 *  blank api_key keeps the stored key. */
export interface AnnotationSettingsInput {
  transcription_model?: TranscriptionModel;
  video_mode?: VideoAnnotationMode;
  video_frame_count?: number;
  /** Omitted limits preserve stored values for older clients. */
  output_tokens?: Partial<AnnotationOutputTokens>;
  backend: AnnotationBackend;
  native_variant: NativeVariant;
  openai: {
    base_url: string;
    api_key?: string;
    model: string;
    timeout_seconds: number;
    concurrency: number;
  };
}

export interface SettingsUpdateRequest {
  annotation: AnnotationSettingsInput;
  clear_api_key?: boolean;
}

export interface ReannotateAllResponse {
  queued_images: number;
  queued_videos: number;
  skipped_leased: number;
}

export interface ProbeResult {
  ok: boolean;
  error?: string;
}

export interface ModelListResult {
  models: string[];
  error?: string;
}

export interface DuplicateGroup {
  items: ImageRecord[];
}

export interface DuplicatesResponse {
  groups: DuplicateGroup[];
  max_distance: number;
  scanned: number;
  unhashed: number;
}

export interface MediaStatusResponse {
  images: Array<{ image_id: number; index_state: string; annotation_state: AnnotationState; annotation_updated_at: string }>;
  videos: Array<{ video_id: number; annotation_state: AnnotationState; annotation_updated_at: string }>;
}

export interface Collection {
  id: number;
  name: string;
  created_at: string;
}

export interface CollectionCover {
  media_type: "image" | "video";
  media_id: number;
  thumbnail_path?: string;
}

/** Index-only summary; picker and CRUD continue to use basic Collection. */
export interface CollectionSummary extends Collection {
  item_count: number;
  visible_count: number;
  covers: CollectionCover[];
}

export type CollectionItem =
  | { media_type: "image"; image: ImageRecord }
  | { media_type: "video"; video: VideoRecord };

export interface CollectionItemsPage {
  items: CollectionItem[];
  total: number;
  item_count: number;
}

export interface DuplicateConsolidationRequest {
  keeper_id: number;
  group_ids: number[];
  distance: number;
  include_nsfw: boolean;
  confirm?: boolean;
  preview_token?: string;
}

export interface DuplicateConsolidationPreview {
  keeper_id: number;
  removed_ids: number[];
  affected_collections: number;
  file_policy: "retained";
  conflicts: string[];
  preview_token: string;
}

/** An API token as listed in Settings. The token itself is never listed. */
export interface ApiToken {
  id: number;
  name: string;
  /** The end of the token, to tell tokens apart. */
  hint: string;
  created_at: string;
  last_used_at?: string;
}

export interface ApiTokenList {
  tokens: ApiToken[];
  /** False while the API is open: no key and no tokens. */
  auth_required: boolean;
  /** True when an API key was set at startup. */
  env_key: boolean;
}

/** The create response is the only place that has the full token. */
export interface ApiTokenCreated extends ApiToken {
  token: string;
}
