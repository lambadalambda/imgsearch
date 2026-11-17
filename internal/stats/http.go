package stats

import (
	"context"
	"database/sql"
	"fmt"
	"imgsearch/internal/buildinfo"
	"net/http"

	"imgsearch/internal/httputil"
	"imgsearch/internal/jobkind"
)

type Handler struct {
	DB                  *sql.DB
	ModelID             int64
	Capabilities        Capabilities
	CurrentCapabilities func(context.Context) Capabilities
}

// Capabilities describe this runtime configuration, not worker liveness.
// API-only instances cannot observe a separately configured worker.
type Capabilities struct {
	Worker        string `json:"worker"`
	Annotations   string `json:"annotations"`
	Transcription string `json:"transcription"`
}

func UnknownCapabilities() Capabilities {
	return Capabilities{Worker: "unknown", Annotations: "unknown", Transcription: "unknown"}
}

type QueueStats struct {
	Total                    int64 `json:"total"`
	Tracked                  int64 `json:"tracked"`
	Missing                  int64 `json:"missing"`
	AnnotationsMissing       int64 `json:"annotations_missing"`
	Runnable                 int64 `json:"runnable"`
	Pending                  int64 `json:"pending"`
	Leased                   int64 `json:"leased"`
	Done                     int64 `json:"done"`
	Failed                   int64 `json:"failed"`
	OldestRunnableAgeSeconds int64 `json:"oldest_runnable_age_seconds"`
}

type JobKindStats struct {
	Waiting                  int64 `json:"waiting"`
	Processing               int64 `json:"processing"`
	Tracked                  int64 `json:"tracked"`
	Runnable                 int64 `json:"runnable"`
	Pending                  int64 `json:"pending"`
	Leased                   int64 `json:"leased"`
	Done                     int64 `json:"done"`
	Failed                   int64 `json:"failed"`
	OldestRunnableAgeSeconds int64 `json:"oldest_runnable_age_seconds"`
}

type FailureItem struct {
	JobID        int64  `json:"job_id"`
	Kind         string `json:"kind"`
	MediaType    string `json:"media_type"`
	ImageID      int64  `json:"image_id"`
	VideoID      int64  `json:"video_id"`
	OriginalName string `json:"original_name"`
	Attempts     int    `json:"attempts"`
	LastError    string `json:"last_error"`
	UpdatedAt    string `json:"updated_at"`
}

type Response struct {
	Capabilities            Capabilities `json:"capabilities"`
	VideoTranscriptionEmpty int64        `json:"video_transcription_empty"`
	ImagesTotal             int64        `json:"images_total"`
	StandaloneImagesTotal   int64        `json:"standalone_images_total"`
	VideoFrameImagesTotal   int64        `json:"video_frame_images_total"`
	VideosTotal             int64        `json:"videos_total"`
	Queue                   QueueStats   `json:"queue"`
	// Expected totals and missing counts per non-embed job kind. The embed
	// kind is reported via Queue (which already exposes total/missing).
	ImageAnnotationExpected    int64                   `json:"image_annotation_expected"`
	ImageAnnotationMissing     int64                   `json:"image_annotation_missing"`
	VideoAnnotationExpected    int64                   `json:"video_annotation_expected"`
	VideoAnnotationMissing     int64                   `json:"video_annotation_missing"`
	VideoTranscriptionExpected int64                   `json:"video_transcription_expected"`
	VideoTranscriptionMissing  int64                   `json:"video_transcription_missing"`
	JobKinds                   map[string]JobKindStats `json:"job_kinds,omitempty"`
	RecentFailures             []FailureItem           `json:"recent_failures"`
	Build                      buildinfo.Info          `json:"build"`
}

func Collect(ctx context.Context, db *sql.DB, modelID int64) (Response, error) {
	if db == nil {
		return Response{}, fmt.Errorf("stats database unavailable")
	}

	resp := Response{Build: buildinfo.Current(), Capabilities: UnknownCapabilities()}

	if err := db.QueryRowContext(ctx, `SELECT COUNT(*) FROM images`).Scan(&resp.ImagesTotal); err != nil {
		return Response{}, fmt.Errorf("count images: %w", err)
	}
	if err := db.QueryRowContext(ctx, `
SELECT COUNT(*)
FROM images i
WHERE NOT EXISTS (
  SELECT 1
  FROM video_frames vf
  WHERE vf.image_id = i.id
)
`).Scan(&resp.StandaloneImagesTotal); err != nil {
		return Response{}, fmt.Errorf("count standalone images: %w", err)
	}
	resp.VideoFrameImagesTotal = resp.ImagesTotal - resp.StandaloneImagesTotal
	if resp.VideoFrameImagesTotal < 0 {
		resp.VideoFrameImagesTotal = 0
	}
	if err := db.QueryRowContext(ctx, `SELECT COUNT(*) FROM videos`).Scan(&resp.VideosTotal); err != nil {
		return Response{}, fmt.Errorf("count videos: %w", err)
	}

	var err error
	resp, err = RefreshQueue(ctx, db, modelID, resp)
	if err != nil {
		return Response{}, err
	}
	jobKinds := resp.JobKinds

	resp.Queue.Missing = resp.ImagesTotal - resp.Queue.Tracked
	if resp.Queue.Missing < 0 {
		resp.Queue.Missing = 0
	}
	resp.Queue.AnnotationsMissing, err = countDoneJobsMissingAnnotations(ctx, db, modelID)
	if err != nil {
		return Response{}, err
	}
	resp.Queue.Total = resp.Queue.Tracked + resp.Queue.Missing

	// Expected totals and missing counts for the three non-embed kinds.
	resp.ImageAnnotationExpected = resp.StandaloneImagesTotal
	resp.ImageAnnotationMissing = expectedMinusTracked(resp.ImageAnnotationExpected, jobKinds[jobkind.AnnotateImage].Tracked)
	resp.VideoAnnotationExpected = resp.VideosTotal
	resp.VideoAnnotationMissing = expectedMinusTracked(resp.VideoAnnotationExpected, jobKinds[jobkind.AnnotateVideo].Tracked)
	resp.VideoTranscriptionExpected = resp.VideosTotal
	resp.VideoTranscriptionMissing = expectedMinusTracked(resp.VideoTranscriptionExpected, jobKinds[jobkind.TranscribeVideo].Tracked)

	if err := db.QueryRowContext(ctx, `SELECT COUNT(*) FROM index_jobs j JOIN videos v ON v.id=j.video_id WHERE j.model_id=? AND j.kind='transcribe_video' AND j.state='done' AND trim(COALESCE(v.transcript_text, ''))=''`, modelID).Scan(&resp.VideoTranscriptionEmpty); err != nil {
		return Response{}, fmt.Errorf("count empty transcripts: %w", err)
	}

	rows, err := db.QueryContext(ctx, `
SELECT j.id,
       j.kind,
       CASE WHEN j.video_id IS NOT NULL THEN 'video' ELSE 'image' END AS media_type,
       COALESCE(j.image_id, 0),
       COALESCE(j.video_id, 0),
       COALESCE(i.original_name, v.original_name, ''),
       j.attempts,
       COALESCE(j.last_error, ''),
       j.updated_at
FROM index_jobs j
LEFT JOIN images i ON i.id = j.image_id
LEFT JOIN videos v ON v.id = j.video_id
WHERE j.model_id = ?
  AND j.state = 'failed'
ORDER BY j.updated_at DESC, j.id DESC
LIMIT 10
`, modelID)
	if err != nil {
		return Response{}, fmt.Errorf("query recent failures: %w", err)
	}
	defer func() { _ = rows.Close() }()

	resp.RecentFailures = make([]FailureItem, 0, 10)
	for rows.Next() {
		var item FailureItem
		if err := rows.Scan(&item.JobID, &item.Kind, &item.MediaType, &item.ImageID, &item.VideoID, &item.OriginalName, &item.Attempts, &item.LastError, &item.UpdatedAt); err != nil {
			return Response{}, fmt.Errorf("decode failure row: %w", err)
		}
		resp.RecentFailures = append(resp.RecentFailures, item)
	}
	if err := rows.Err(); err != nil {
		return Response{}, fmt.Errorf("iterate failure rows: %w", err)
	}

	return resp, nil
}

// RefreshQueue refreshes time-dependent job statistics without querying media lists.
// It returns a new map so cached responses remain immutable for live readers.
func RefreshQueue(ctx context.Context, db *sql.DB, modelID int64, resp Response) (Response, error) {
	jobKinds, err := collectJobKindStats(ctx, db, modelID)
	if err != nil {
		return Response{}, err
	}
	resp.JobKinds = jobKinds
	if embedStats, ok := jobKinds[jobkind.EmbedImage]; ok {
		resp.Queue.Tracked = embedStats.Tracked
		resp.Queue.Runnable = embedStats.Runnable
		resp.Queue.Pending = embedStats.Pending
		resp.Queue.Leased = embedStats.Leased
		resp.Queue.Done = embedStats.Done
		resp.Queue.Failed = embedStats.Failed
		resp.Queue.OldestRunnableAgeSeconds = embedStats.OldestRunnableAgeSeconds
	}

	return resp, nil
}

func expectedMinusTracked(expected, tracked int64) int64 {
	if expected <= 0 {
		return 0
	}
	missing := expected - tracked
	if missing < 0 {
		return 0
	}
	return missing
}

func countDoneJobsMissingAnnotations(ctx context.Context, db *sql.DB, modelID int64) (int64, error) {
	var total int64
	if err := db.QueryRowContext(ctx, `
SELECT COUNT(*)
FROM index_jobs j
JOIN images i ON i.id = j.image_id
WHERE j.kind = ?
  AND j.model_id = ?
  AND j.state = 'done'
  AND NOT EXISTS (
    SELECT 1
    FROM video_frames vf
    WHERE vf.image_id = i.id
  )
  AND (
    trim(COALESCE(i.description, '')) = ''
    OR COALESCE(i.tags_json, '') = ''
    OR COALESCE(i.tags_json, '[]') = '[]'
  )
`, jobkind.EmbedImage, modelID).Scan(&total); err != nil {
		return 0, fmt.Errorf("count done jobs missing annotations: %w", err)
	}
	return total, nil
}

func collectJobKindStats(ctx context.Context, db *sql.DB, modelID int64) (map[string]JobKindStats, error) {
	rows, err := db.QueryContext(ctx, `
SELECT
  kind,
  COUNT(*) AS tracked,
 COALESCE(SUM(CASE WHEN state='pending' OR (state='leased' AND (leased_until IS NULL OR leased_until <= datetime('now'))) THEN 1 ELSE 0 END),0) AS waiting,
 COALESCE(SUM(CASE WHEN state='leased' AND leased_until > datetime('now') THEN 1 ELSE 0 END),0) AS processing,
  COALESCE(SUM(CASE
    WHEN (run_after IS NULL OR run_after <= datetime('now'))
      AND (
        state = 'pending'
        OR (state = 'leased' AND leased_until IS NOT NULL AND leased_until <= datetime('now'))
      )
    THEN 1 ELSE 0 END), 0) AS runnable,
  COALESCE(SUM(CASE WHEN state = 'pending' THEN 1 ELSE 0 END), 0) AS pending,
  COALESCE(SUM(CASE WHEN state = 'leased' THEN 1 ELSE 0 END), 0) AS leased,
  COALESCE(SUM(CASE WHEN state = 'done' THEN 1 ELSE 0 END), 0) AS done,
  COALESCE(SUM(CASE WHEN state = 'failed' THEN 1 ELSE 0 END), 0) AS failed,
  COALESCE(MAX(CASE
    WHEN state = 'pending'
      AND (run_after IS NULL OR run_after <= datetime('now'))
    THEN CAST((julianday('now') - julianday(COALESCE(run_after, created_at))) * 86400 AS INTEGER)
    WHEN state = 'leased'
      AND leased_until IS NOT NULL
      AND leased_until <= datetime('now')
      AND (run_after IS NULL OR run_after <= datetime('now'))
    THEN CAST((julianday('now') - julianday(
      CASE
        WHEN run_after IS NOT NULL AND run_after > leased_until THEN run_after
        ELSE leased_until
      END
    )) * 86400 AS INTEGER)
    ELSE 0 END), 0) AS oldest_runnable_age_seconds
FROM index_jobs
WHERE model_id = ?
GROUP BY kind
ORDER BY kind
`, modelID)
	if err != nil {
		return nil, fmt.Errorf("query queue stats: %w", err)
	}
	defer func() { _ = rows.Close() }()

	statsByKind := make(map[string]JobKindStats)
	for rows.Next() {
		var kind string
		var stats JobKindStats
		if err := rows.Scan(
			&kind,
			&stats.Tracked,
			&stats.Waiting,
			&stats.Processing,
			&stats.Runnable,
			&stats.Pending,
			&stats.Leased,
			&stats.Done,
			&stats.Failed,
			&stats.OldestRunnableAgeSeconds,
		); err != nil {
			return nil, fmt.Errorf("decode queue stats row: %w", err)
		}
		statsByKind[kind] = stats
	}
	if err := rows.Err(); err != nil {
		return nil, fmt.Errorf("iterate queue stats rows: %w", err)
	}

	return statsByKind, nil
}

func NewHandler(h *Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodGet {
			httputil.WriteMethodNotAllowed(w, http.MethodGet)
			return
		}
		if h == nil || h.DB == nil {
			httputil.WriteJSONError(w, http.StatusServiceUnavailable, "stats backend unavailable")
			return
		}

		resp, err := Collect(r.Context(), h.DB, h.ModelID)
		if err != nil {
			httputil.WriteJSONError(w, http.StatusInternalServerError, "query failed")
			return
		}

		if h.Capabilities.Worker != "" {
			resp.Capabilities = h.Capabilities
		}
		if h.CurrentCapabilities != nil {
			resp.Capabilities = h.CurrentCapabilities(r.Context())
		}
		httputil.WriteJSON(w, http.StatusOK, resp)
	})
}
