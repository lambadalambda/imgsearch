package worker

import (
	"context"
	"database/sql"
	"database/sql/driver"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	_ "github.com/mattn/go-sqlite3"

	"imgsearch/internal/db"
	"imgsearch/internal/embedder"
	"imgsearch/internal/jobkind"
	"imgsearch/internal/transcribe"
	"imgsearch/internal/vectorindex"
)

type fakeEmbedder struct {
	vec []float32
	err error
}

func (f *fakeEmbedder) EmbedImage(_ context.Context, _ string) ([]float32, error) {
	if f.err != nil {
		return nil, f.err
	}
	out := make([]float32, len(f.vec))
	copy(out, f.vec)
	return out, nil
}

func (f *fakeEmbedder) EmbedText(_ context.Context, _ string) ([]float32, error) {
	if f.err != nil {
		return nil, f.err
	}
	out := make([]float32, len(f.vec))
	copy(out, f.vec)
	return out, nil
}

type fakeBatchEmbedder struct {
	vec             []float32
	err             error
	batchErr        error
	batchDelay      time.Duration
	embedImageCalls int
	embedBatchCalls int
	batchPaths      []string
}

func (f *fakeBatchEmbedder) EmbedImage(_ context.Context, _ string) ([]float32, error) {
	f.embedImageCalls++
	if f.err != nil {
		return nil, f.err
	}
	out := make([]float32, len(f.vec))
	copy(out, f.vec)
	return out, nil
}

func (f *fakeBatchEmbedder) EmbedImages(ctx context.Context, paths []string) ([][]float32, error) {
	f.embedBatchCalls++
	f.batchPaths = append([]string(nil), paths...)
	if f.batchDelay > 0 {
		select {
		case <-time.After(f.batchDelay):
		case <-ctx.Done():
			return nil, ctx.Err()
		}
	}
	if f.batchErr != nil {
		return nil, f.batchErr
	}
	out := make([][]float32, len(paths))
	for i := range paths {
		vec := make([]float32, len(f.vec))
		copy(vec, f.vec)
		out[i] = vec
	}
	return out, nil
}

type fakeIndex struct {
	db      *sql.DB
	upserts []vectorindex.SearchHit
	err     error
}

type fakeAnnotator struct {
	annotation      embedder.ImageAnnotation
	err             error
	delay           time.Duration
	lastOpts        embedder.ImageAnnotationOptions
	optsCalls       int
	videoFrameCalls int
	lastFrameOpts   embedder.ImageAnnotationOptions
	videoAnnotation embedder.VideoAnnotation
	videoErr        error
	lastVideoInput  embedder.VideoAnnotationInput
	videoCalls      int
}

type fakeVideoTranscriber struct {
	transcript transcribe.Transcript
	err        error
}

func (f *fakeVideoTranscriber) TranscribeVideo(context.Context, string) (transcribe.Transcript, error) {
	if f.err != nil {
		return transcribe.Transcript{}, f.err
	}
	return f.transcript, nil
}

func (f *fakeAnnotator) AnnotateImage(context.Context, string) (embedder.ImageAnnotation, error) {
	if f.delay > 0 {
		time.Sleep(f.delay)
	}
	if f.err != nil {
		return embedder.ImageAnnotation{}, f.err
	}
	return f.annotation, nil
}

func (f *fakeAnnotator) AnnotateImageWithOptions(_ context.Context, _ string, opts embedder.ImageAnnotationOptions) (embedder.ImageAnnotation, error) {
	f.optsCalls++
	f.lastOpts = opts
	if f.delay > 0 {
		time.Sleep(f.delay)
	}
	if f.err != nil {
		return embedder.ImageAnnotation{}, f.err
	}
	return f.annotation, nil
}

func (f *fakeAnnotator) AnnotateVideoFrame(_ context.Context, _ string, opts embedder.ImageAnnotationOptions) (embedder.ImageAnnotation, error) {
	f.videoFrameCalls++
	f.lastFrameOpts = opts
	if f.delay > 0 {
		time.Sleep(f.delay)
	}
	if f.err != nil {
		return embedder.ImageAnnotation{}, f.err
	}
	return f.annotation, nil
}

func (f *fakeAnnotator) AnnotateVideo(_ context.Context, input embedder.VideoAnnotationInput) (embedder.VideoAnnotation, error) {
	f.videoCalls++
	f.lastVideoInput = input
	if f.delay > 0 {
		time.Sleep(f.delay)
	}
	if f.videoErr != nil {
		return embedder.VideoAnnotation{}, f.videoErr
	}
	return f.videoAnnotation, nil
}

func (f *fakeIndex) Upsert(_ context.Context, imageID int64, modelID int64, vec []float32) error {
	if f.err != nil {
		return f.err
	}
	if f.db != nil {
		if _, err := f.db.Exec(`
INSERT INTO image_embeddings(image_id, model_id, dim, vector_blob)
VALUES (?, ?, ?, ?)
ON CONFLICT(image_id, model_id)
DO UPDATE SET
  dim = excluded.dim,
  vector_blob = excluded.vector_blob,
  updated_at = datetime('now')
`, imageID, modelID, len(vec), vectorindex.FloatsToBlob(vec)); err != nil {
			return err
		}
	}
	f.upserts = append(f.upserts, vectorindex.SearchHit{ImageID: imageID, ModelID: modelID})
	return nil
}

func (f *fakeIndex) Delete(context.Context, int64, int64) error { return nil }

func (f *fakeIndex) Search(context.Context, int64, []float32, int) ([]vectorindex.SearchHit, error) {
	return nil, nil
}

func (f *fakeIndex) SearchByImageID(context.Context, int64, int64, int) ([]vectorindex.SearchHit, error) {
	return nil, nil
}

func setupQueueTest(t *testing.T) (*Queue, *sql.DB) {
	t.Helper()
	return setupQueueTestDSN(t, ":memory:")
}

// setupQueueTestFile uses a file-backed database with the production pool shape
// (one connection), so connection-level failures can be reproduced.
func setupQueueTestFile(t *testing.T) (*Queue, *sql.DB) {
	t.Helper()
	return setupQueueTestDSN(t, "file:"+filepath.Join(t.TempDir(), "queue.sqlite")+"?_journal_mode=WAL&_busy_timeout=2000")
}

func setupQueueTestDSN(t *testing.T, dsn string) (*Queue, *sql.DB) {
	t.Helper()

	sqlDB, err := sql.Open("sqlite3", dsn)
	if err != nil {
		t.Fatalf("open sqlite: %v", err)
	}
	sqlDB.SetMaxOpenConns(1)
	sqlDB.SetMaxIdleConns(1)
	t.Cleanup(func() { _ = sqlDB.Close() })

	if err := db.RunMigrations(context.Background(), sqlDB); err != nil {
		t.Fatalf("run migrations: %v", err)
	}

	modelID, err := db.EnsureEmbeddingModel(context.Background(), sqlDB, db.EmbeddingModelSpec{
		Name:       "test-model",
		Version:    "v1",
		Dimensions: 4,
		Metric:     "cosine",
		Normalized: true,
	})
	if err != nil {
		t.Fatalf("ensure model: %v", err)
	}

	dataDir := t.TempDir()
	if err := os.MkdirAll(filepath.Join(dataDir, "images"), 0o755); err != nil {
		t.Fatalf("mkdir images dir: %v", err)
	}

	q := &Queue{
		DB:            sqlDB,
		DataDir:       dataDir,
		LeaseDuration: 30 * time.Second,
		Embedder:      &fakeEmbedder{vec: []float32{1, 2, 3, 4}},
		TextEmbedder:  &fakeEmbedder{vec: []float32{1, 2, 3, 4}},
		Index:         &fakeIndex{db: sqlDB},
	}

	// Ensure at least one fixture image and job helper data exist.
	if _, err := sqlDB.Exec(`
INSERT INTO images(id, sha256, original_name, storage_path, mime_type, width, height)
VALUES (1, 'abc', 'a.jpg', 'images/abc', 'image/jpeg', 10, 10)
`); err != nil {
		t.Fatalf("insert image: %v", err)
	}

	if err := os.WriteFile(filepath.Join(dataDir, "images", "abc"), []byte("test"), 0o644); err != nil {
		t.Fatalf("write image file: %v", err)
	}

	if _, err := sqlDB.Exec(`
INSERT INTO index_jobs(kind, image_id, model_id, state)
VALUES ('embed_image', 1, ?, 'pending')
`, modelID); err != nil {
		t.Fatalf("insert job: %v", err)
	}

	return q, sqlDB
}

// poisonQueueConn leaves the worker's single pooled connection inside a SQLite
// transaction that database/sql does not know about, the state an interrupted
// COMMIT leaves behind.
func poisonQueueConn(t *testing.T, sqlDB *sql.DB) {
	t.Helper()
	conn, err := sqlDB.Conn(context.Background())
	if err != nil {
		t.Fatalf("acquire conn: %v", err)
	}
	defer func() { _ = conn.Close() }()
	if err := conn.Raw(func(dc any) error {
		execer, ok := dc.(driver.Execer)
		if !ok {
			return fmt.Errorf("driver connection does not implement driver.Execer")
		}
		_, err := execer.Exec("BEGIN", nil)
		return err
	}); err != nil {
		t.Fatalf("begin behind database/sql: %v", err)
	}
}

func TestClaimRecoversFromConnectionStuckInAbortedTransaction(t *testing.T) {
	q, sqlDB := setupQueueTestFile(t)
	poisonQueueConn(t, sqlDB)

	jobs, err := q.claimBatch(context.Background(), "test-worker", 1)
	if err != nil {
		t.Fatalf("claim batch after a poisoned connection: %v", err)
	}
	if len(jobs) != 1 {
		t.Fatalf("expected one claimed job, got %d", len(jobs))
	}
	if jobs[0].LeaseOwner != "test-worker" {
		t.Fatalf("unexpected lease owner: %+v", jobs[0])
	}
}

func seedVideoTranscribeJob(t *testing.T, q *Queue, sqlDB *sql.DB, videoID int64, jobID int64) int64 {
	t.Helper()

	if _, err := sqlDB.Exec(`
INSERT INTO videos(id, sha256, original_name, storage_path, mime_type, duration_ms, width, height, frame_count)
VALUES (?, ?, ?, ?, 'video/mp4', 1000, 640, 360, 1)
`, videoID, fmt.Sprintf("vid%d", videoID), fmt.Sprintf("clip-%d.mp4", videoID), fmt.Sprintf("videos/vid%d", videoID)); err != nil {
		t.Fatalf("insert video: %v", err)
	}
	if _, err := sqlDB.Exec(`
INSERT INTO video_frames(video_id, image_id, frame_index, timestamp_ms)
VALUES (?, 1, 0, 0)
`, videoID); err != nil {
		t.Fatalf("insert video frame: %v", err)
	}
	if _, err := sqlDB.Exec(`DELETE FROM index_jobs WHERE id = 1`); err != nil {
		t.Fatalf("delete default job: %v", err)
	}

	var modelID int64
	if err := sqlDB.QueryRow(`SELECT id FROM embedding_models LIMIT 1`).Scan(&modelID); err != nil {
		t.Fatalf("select model id: %v", err)
	}

	if _, err := sqlDB.Exec(`
INSERT INTO index_jobs(id, kind, image_id, video_id, model_id, state)
VALUES (?, 'transcribe_video', NULL, ?, ?, 'pending')
`, jobID, videoID, modelID); err != nil {
		t.Fatalf("insert transcribe job: %v", err)
	}

	if err := os.MkdirAll(filepath.Join(q.DataDir, "videos"), 0o755); err != nil {
		t.Fatalf("mkdir videos dir: %v", err)
	}
	if err := os.WriteFile(filepath.Join(q.DataDir, "videos", fmt.Sprintf("vid%d", videoID)), []byte("video"), 0o644); err != nil {
		t.Fatalf("write video file: %v", err)
	}

	return modelID
}

func TestEmbedImageHandlerSignalsSuccessfulWork(t *testing.T) {
	q, _ := setupQueueTest(t)
	job := claimedJob{ID: 1, Kind: jobkind.EmbedImage, ImageID: 1, ModelID: 1, Attempts: 1, MaxAttempts: 3}

	result := q.handleEmbedImageJob(context.Background(), job, filepath.Join(q.DataDir, "images", "abc"), imageTaskData{OriginalName: "a.jpg"})

	if !result.processed || !result.batchProcessed || result.skipCompletion || result.err != nil {
		t.Fatalf("unexpected embed result: %+v", result)
	}
}

func TestAnnotateImageHandlerSignalsUnavailableAnnotator(t *testing.T) {
	q, _ := setupQueueTest(t)
	job := claimedJob{ID: 1, Kind: jobkind.AnnotateImage, ImageID: 1, ModelID: 1, Attempts: 1, MaxAttempts: 3}

	result := q.handleAnnotateImageJob(context.Background(), job, filepath.Join(q.DataDir, "images", "abc"), imageTaskData{NeedsAnnotation: true})

	if result.processed || result.batchProcessed || result.skipCompletion || result.err != nil {
		t.Fatalf("unexpected annotate result: %+v", result)
	}
}

func TestAnnotateVideoHandlerSignalsUnavailableAnnotator(t *testing.T) {
	q, _ := setupQueueTest(t)
	job := claimedJob{ID: 1, Kind: jobkind.AnnotateVideo, VideoID: 1, ModelID: 1, Attempts: 1, MaxAttempts: 3}

	result := q.handleAnnotateVideoJob(context.Background(), job)

	if result.processed || result.batchProcessed || result.skipCompletion || result.err != nil {
		t.Fatalf("unexpected annotate video result: %+v", result)
	}
}

func TestTranscribeVideoHandlerSignalsMissingTranscriberFailure(t *testing.T) {
	q, sqlDB := setupQueueTest(t)
	modelID := seedVideoTranscribeJob(t, q, sqlDB, 7, 77)
	job := claimedJob{ID: 77, Kind: jobkind.TranscribeVideo, VideoID: 7, ModelID: modelID, Attempts: 1, MaxAttempts: 3}

	result := q.handleTranscribeVideoJob(context.Background(), job)

	if !result.processed || result.batchProcessed || !result.skipCompletion || result.err == nil {
		t.Fatalf("unexpected transcribe result: %+v", result)
	}
}

func TestProcessOneSuccessStoresEmbeddingAndMarksDone(t *testing.T) {
	q, sqlDB := setupQueueTest(t)

	processed, err := q.ProcessOne(context.Background(), "worker-1")
	if err != nil {
		t.Fatalf("process one: %v", err)
	}
	if !processed {
		t.Fatal("expected processed=true")
	}

	var state string
	if err := sqlDB.QueryRow(`SELECT state FROM index_jobs WHERE id = 1`).Scan(&state); err != nil {
		t.Fatalf("select job state: %v", err)
	}
	if state != "done" {
		t.Fatalf("expected job state done, got %s", state)
	}

	var dim int
	if err := sqlDB.QueryRow(`SELECT dim FROM image_embeddings WHERE image_id = 1`).Scan(&dim); err != nil {
		t.Fatalf("select embedding dim: %v", err)
	}
	if dim != 4 {
		t.Fatalf("expected dim 4, got %d", dim)
	}
}

func TestProcessOneTranscribeVideoStoresTranscriptAndEmbedding(t *testing.T) {
	q, sqlDB := setupQueueTest(t)
	q.Transcriber = &fakeVideoTranscriber{transcript: transcribe.Transcript{Text: "tis better to remain silent"}}
	q.TextEmbedder = &fakeEmbedder{vec: []float32{9, 8, 7, 6}}

	if _, err := sqlDB.Exec(`
INSERT INTO videos(id, sha256, original_name, storage_path, mime_type, duration_ms, width, height, frame_count)
VALUES (3, 'vid3', 'clip.mp4', 'videos/vid3', 'video/mp4', 1000, 640, 360, 1)
`); err != nil {
		t.Fatalf("insert video: %v", err)
	}
	if _, err := sqlDB.Exec(`
INSERT INTO video_frames(video_id, image_id, frame_index, timestamp_ms)
VALUES (3, 1, 0, 0)
`); err != nil {
		t.Fatalf("insert video frame: %v", err)
	}
	if _, err := sqlDB.Exec(`DELETE FROM index_jobs WHERE id = 1`); err != nil {
		t.Fatalf("delete default job: %v", err)
	}
	var modelID int64
	if err := sqlDB.QueryRow(`SELECT id FROM embedding_models LIMIT 1`).Scan(&modelID); err != nil {
		t.Fatalf("select model id: %v", err)
	}
	if _, err := sqlDB.Exec(`
INSERT INTO index_jobs(id, kind, image_id, video_id, model_id, state)
VALUES (10, 'transcribe_video', NULL, 3, ?, 'pending')
`, modelID); err != nil {
		t.Fatalf("insert transcribe job: %v", err)
	}
	if err := os.MkdirAll(filepath.Join(q.DataDir, "videos"), 0o755); err != nil {
		t.Fatalf("mkdir videos dir: %v", err)
	}
	if err := os.WriteFile(filepath.Join(q.DataDir, "videos", "vid3"), []byte("video"), 0o644); err != nil {
		t.Fatalf("write video file: %v", err)
	}

	processed, err := q.ProcessOne(context.Background(), "worker-1")
	if err != nil {
		t.Fatalf("process one: %v", err)
	}
	if !processed {
		t.Fatal("expected processed=true")
	}

	var transcriptText string
	if err := sqlDB.QueryRow(`SELECT transcript_text FROM videos WHERE id = 3`).Scan(&transcriptText); err != nil {
		t.Fatalf("select transcript: %v", err)
	}
	if transcriptText != "tis better to remain silent" {
		t.Fatalf("unexpected transcript text: %q", transcriptText)
	}

	var dim int
	if err := sqlDB.QueryRow(`SELECT dim FROM video_transcript_embeddings WHERE video_id = 3 AND model_id = ?`, modelID).Scan(&dim); err != nil {
		t.Fatalf("select transcript embedding dim: %v", err)
	}
	if dim != 4 {
		t.Fatalf("expected transcript dim 4, got %d", dim)
	}
}

func TestProcessOneTranscribeVideoWithEmptyTranscriptMarksDoneWithoutEmbedding(t *testing.T) {
	q, sqlDB := setupQueueTest(t)
	q.Transcriber = &fakeVideoTranscriber{transcript: transcribe.Transcript{Text: "   "}}
	q.TextEmbedder = &fakeEmbedder{err: errors.New("text embedder should not be called for empty transcript")}

	modelID := seedVideoTranscribeJob(t, q, sqlDB, 6, 16)

	processed, err := q.ProcessOne(context.Background(), "worker-1")
	if err != nil {
		t.Fatalf("process one: %v", err)
	}
	if !processed {
		t.Fatal("expected processed=true")
	}

	var transcriptText string
	if err := sqlDB.QueryRow(`SELECT transcript_text FROM videos WHERE id = 6`).Scan(&transcriptText); err != nil {
		t.Fatalf("select transcript: %v", err)
	}
	if transcriptText != "" {
		t.Fatalf("expected empty transcript text, got %q", transcriptText)
	}

	var jobState string
	if err := sqlDB.QueryRow(`SELECT state FROM index_jobs WHERE id = 16`).Scan(&jobState); err != nil {
		t.Fatalf("select transcribe job state: %v", err)
	}
	if jobState != "done" {
		t.Fatalf("expected transcribe job done, got %s", jobState)
	}

	var transcriptEmbeddings int
	if err := sqlDB.QueryRow(`SELECT COUNT(*) FROM video_transcript_embeddings WHERE video_id = 6 AND model_id = ?`, modelID).Scan(&transcriptEmbeddings); err != nil {
		t.Fatalf("count transcript embeddings: %v", err)
	}
	if transcriptEmbeddings != 0 {
		t.Fatalf("expected no transcript embeddings for empty transcript, got %d", transcriptEmbeddings)
	}
}

func TestProcessOneTranscribeVideoWithoutAudioMarksDoneWithoutEmbedding(t *testing.T) {
	q, sqlDB := setupQueueTest(t)
	q.Transcriber = &fakeVideoTranscriber{err: transcribe.ErrNoAudio}
	q.TextEmbedder = &fakeEmbedder{err: errors.New("text embedder should not be called when video has no audio")}

	modelID := seedVideoTranscribeJob(t, q, sqlDB, 7, 17)

	processed, err := q.ProcessOne(context.Background(), "worker-1")
	if err != nil {
		t.Fatalf("process one: %v", err)
	}
	if !processed {
		t.Fatal("expected processed=true")
	}

	var transcriptText string
	if err := sqlDB.QueryRow(`SELECT transcript_text FROM videos WHERE id = 7`).Scan(&transcriptText); err != nil {
		t.Fatalf("select transcript: %v", err)
	}
	if transcriptText != "" {
		t.Fatalf("expected empty transcript text for no-audio video, got %q", transcriptText)
	}

	var jobState string
	if err := sqlDB.QueryRow(`SELECT state FROM index_jobs WHERE id = 17`).Scan(&jobState); err != nil {
		t.Fatalf("select transcribe job state: %v", err)
	}
	if jobState != "done" {
		t.Fatalf("expected transcribe job done for no-audio video, got %s", jobState)
	}

	var transcriptEmbeddings int
	if err := sqlDB.QueryRow(`SELECT COUNT(*) FROM video_transcript_embeddings WHERE video_id = 7 AND model_id = ?`, modelID).Scan(&transcriptEmbeddings); err != nil {
		t.Fatalf("count transcript embeddings: %v", err)
	}
	if transcriptEmbeddings != 0 {
		t.Fatalf("expected no transcript embeddings for no-audio video, got %d", transcriptEmbeddings)
	}
}

func TestProcessOneDoesNotPersistEmbeddingWhenIndexUpsertFails(t *testing.T) {
	q, sqlDB := setupQueueTest(t)
	q.Index = &fakeIndex{db: sqlDB, err: errors.New("index unavailable")}

	processed, err := q.ProcessOne(context.Background(), "worker-1")
	if err == nil {
		t.Fatal("expected process error")
	}
	if !processed {
		t.Fatal("expected processed=true")
	}

	var state string
	if err := sqlDB.QueryRow(`SELECT state FROM index_jobs WHERE id = 1`).Scan(&state); err != nil {
		t.Fatalf("select job state: %v", err)
	}
	if state != "pending" {
		t.Fatalf("expected pending state after index failure, got %s", state)
	}

	var count int
	if err := sqlDB.QueryRow(`SELECT COUNT(*) FROM image_embeddings WHERE image_id = 1`).Scan(&count); err != nil {
		t.Fatalf("count embeddings: %v", err)
	}
	if count != 0 {
		t.Fatalf("expected no persisted embedding after index failure, got %d rows", count)
	}
}

func TestProcessOneEmbedJobLeavesAnnotationsUntouched(t *testing.T) {
	q, sqlDB := setupQueueTest(t)
	if _, err := sqlDB.Exec(`
INSERT INTO index_jobs(id, kind, image_id, model_id, state)
VALUES (2, 'annotate_image', 1, 1, 'pending')
`); err != nil {
		t.Fatalf("insert annotate job: %v", err)
	}
	q.Annotator = &fakeAnnotator{annotation: embedder.ImageAnnotation{
		Description: "A calm test image.",
		Tags:        []string{"test", "sample", "nsfw"},
	}}

	processed, err := q.ProcessOne(context.Background(), "worker-1")
	if err != nil {
		t.Fatalf("process one: %v", err)
	}
	if !processed {
		t.Fatal("expected processed=true")
	}

	var description string
	var tagsJSON string
	if err := sqlDB.QueryRow(`SELECT description, tags_json FROM images WHERE id = 1`).Scan(&description, &tagsJSON); err != nil {
		t.Fatalf("load stored annotations: %v", err)
	}
	if description != "" || tagsJSON != "[]" {
		t.Fatalf("expected embed job to leave annotations untouched, got description=%q tags_json=%q", description, tagsJSON)
	}

	var embedState string
	if err := sqlDB.QueryRow(`SELECT state FROM index_jobs WHERE id = 1`).Scan(&embedState); err != nil {
		t.Fatalf("load embed job state: %v", err)
	}
	if embedState != "done" {
		t.Fatalf("expected embed job done, got %s", embedState)
	}

	var annotateState string
	if err := sqlDB.QueryRow(`SELECT state FROM index_jobs WHERE id = 2`).Scan(&annotateState); err != nil {
		t.Fatalf("load annotate job state: %v", err)
	}
	if annotateState != "pending" {
		t.Fatalf("expected annotate job to remain pending, got %s", annotateState)
	}
}

func TestProcessOneProcessesAnnotateJobAndStoresGeneratedAnnotationsWhenAvailable(t *testing.T) {
	q, sqlDB := setupQueueTest(t)
	if _, err := sqlDB.Exec(`UPDATE index_jobs SET state = 'done' WHERE id = 1`); err != nil {
		t.Fatalf("mark embed job done: %v", err)
	}
	if _, err := sqlDB.Exec(`
INSERT INTO index_jobs(id, kind, image_id, model_id, state)
VALUES (2, 'annotate_image', 1, 1, 'pending')
`); err != nil {
		t.Fatalf("insert annotate job: %v", err)
	}
	annotator := &fakeAnnotator{annotation: embedder.ImageAnnotation{
		Description: "A calm test image.",
		Tags:        []string{"test", "sample", "nsfw"},
	}}
	q.Annotator = annotator

	processed, err := q.ProcessOne(context.Background(), "worker-1")
	if err != nil {
		t.Fatalf("process one: %v", err)
	}
	if !processed {
		t.Fatal("expected processed=true")
	}

	var description string
	var tagsJSON string
	if err := sqlDB.QueryRow(`SELECT description, tags_json FROM images WHERE id = 1`).Scan(&description, &tagsJSON); err != nil {
		t.Fatalf("load stored annotations: %v", err)
	}
	if description != "A calm test image." {
		t.Fatalf("unexpected description: %q", description)
	}
	var tags []string
	if err := json.Unmarshal([]byte(tagsJSON), &tags); err != nil {
		t.Fatalf("decode stored tags: %v", err)
	}
	if len(tags) != 3 || tags[2] != "nsfw" {
		t.Fatalf("unexpected tags: %v", tags)
	}

	var annotateState string
	if err := sqlDB.QueryRow(`SELECT state FROM index_jobs WHERE id = 2`).Scan(&annotateState); err != nil {
		t.Fatalf("load annotate job state: %v", err)
	}
	if annotateState != "done" {
		t.Fatalf("expected annotate job done, got %s", annotateState)
	}
	if annotator.optsCalls != 1 {
		t.Fatalf("expected annotate_image to use options-aware call once, got %d", annotator.optsCalls)
	}
	if annotator.lastOpts.OriginalName != "a.jpg" {
		t.Fatalf("expected annotate options to include original filename, got %q", annotator.lastOpts.OriginalName)
	}
}

func TestProcessOneReannotateImageUsesDoubleAnnotationImageMaxSide(t *testing.T) {
	q, sqlDB := setupQueueTest(t)
	if _, err := sqlDB.Exec(`UPDATE index_jobs SET state = 'done' WHERE id = 1`); err != nil {
		t.Fatalf("mark embed job done: %v", err)
	}
	if _, err := sqlDB.Exec(`
UPDATE images
SET description = '',
    tags_json = '[]',
    reannotate_requested = 1
WHERE id = 1
`); err != nil {
		t.Fatalf("seed reannotate image state: %v", err)
	}
	if _, err := sqlDB.Exec(`
INSERT INTO index_jobs(id, kind, image_id, model_id, state)
VALUES (2, 'annotate_image', 1, 1, 'pending')
`); err != nil {
		t.Fatalf("insert annotate job: %v", err)
	}
	annotator := &fakeAnnotator{annotation: embedder.ImageAnnotation{
		Description: "A refreshed test image annotation.",
		Tags:        []string{"refresh", "nsfw"},
	}}
	q.Annotator = annotator

	processed, err := q.ProcessOne(context.Background(), "worker-1")
	if err != nil {
		t.Fatalf("process one: %v", err)
	}
	if !processed {
		t.Fatal("expected processed=true")
	}
	if annotator.optsCalls != 1 {
		t.Fatalf("expected annotate_image to use options-aware call once, got %d", annotator.optsCalls)
	}
	if annotator.lastOpts.ImageMaxSideMultiplier != 2 {
		t.Fatalf("expected reannotate to use 2x image max side multiplier, got %d", annotator.lastOpts.ImageMaxSideMultiplier)
	}

	var reannotateRequested int
	if err := sqlDB.QueryRow(`SELECT reannotate_requested FROM images WHERE id = 1`).Scan(&reannotateRequested); err != nil {
		t.Fatalf("load image reannotate_requested: %v", err)
	}
	if reannotateRequested != 0 {
		t.Fatalf("expected image reannotate_requested reset to 0, got %d", reannotateRequested)
	}
}

func TestProcessOneProcessesAnnotateVideoJobAndStoresVideoAnnotations(t *testing.T) {
	q, sqlDB := setupQueueTest(t)
	if _, err := sqlDB.Exec(`DELETE FROM index_jobs WHERE id = 1`); err != nil {
		t.Fatalf("delete default embed job: %v", err)
	}
	if _, err := sqlDB.Exec(`
UPDATE images
SET description = 'A singer on stage under bright lights.',
    tags_json = '["frame","stage"]'
WHERE id = 1
`); err != nil {
		t.Fatalf("seed frame annotations: %v", err)
	}
	if _, err := sqlDB.Exec(`
INSERT INTO videos(id, sha256, original_name, storage_path, mime_type, duration_ms, width, height, frame_count, transcript_text)
VALUES (9, 'vid9', 'concert_clip.mp4', 'videos/vid9', 'video/mp4', 9000, 1280, 720, 1, 'crowd cheering loudly')
`); err != nil {
		t.Fatalf("insert video: %v", err)
	}
	if _, err := sqlDB.Exec(`
INSERT INTO video_frames(video_id, image_id, frame_index, timestamp_ms)
VALUES (9, 1, 0, 1000)
`); err != nil {
		t.Fatalf("insert video frame: %v", err)
	}
	if _, err := sqlDB.Exec(`
INSERT INTO index_jobs(id, kind, image_id, video_id, model_id, state)
VALUES (30, 'annotate_video', NULL, 9, 1, 'pending')
`); err != nil {
		t.Fatalf("insert annotate_video job: %v", err)
	}

	annotator := &fakeAnnotator{videoAnnotation: embedder.VideoAnnotation{
		Description: "A live concert performance with energetic stage lighting and crowd movement.",
		Tags:        []string{"concert", "music", "crowd"},
		IsNSFW:      false,
	}}
	q.Annotator = annotator

	processed, err := q.ProcessOne(context.Background(), "worker-1")
	if err != nil {
		t.Fatalf("process one: %v", err)
	}
	if !processed {
		t.Fatal("expected processed=true")
	}

	if annotator.videoCalls != 1 {
		t.Fatalf("expected one video annotation call, got %d", annotator.videoCalls)
	}
	if annotator.lastVideoInput.OriginalName != "concert_clip.mp4" {
		t.Fatalf("expected video input original name, got %q", annotator.lastVideoInput.OriginalName)
	}
	if annotator.lastVideoInput.RepresentativeFramePath != filepath.Join(q.DataDir, filepath.FromSlash("images/abc")) {
		t.Fatalf("expected representative frame path %q, got %q", filepath.Join(q.DataDir, filepath.FromSlash("images/abc")), annotator.lastVideoInput.RepresentativeFramePath)
	}
	if len(annotator.lastVideoInput.Frames) != 1 {
		t.Fatalf("expected one frame annotation in video input, got %d", len(annotator.lastVideoInput.Frames))
	}

	var storedDescription string
	var storedTagsJSON string
	if err := sqlDB.QueryRow(`SELECT description, tags_json FROM videos WHERE id = 9`).Scan(&storedDescription, &storedTagsJSON); err != nil {
		t.Fatalf("load stored video annotations: %v", err)
	}
	if storedDescription != "A live concert performance with energetic stage lighting and crowd movement." {
		t.Fatalf("unexpected stored video description: %q", storedDescription)
	}
	var storedTags []string
	if err := json.Unmarshal([]byte(storedTagsJSON), &storedTags); err != nil {
		t.Fatalf("decode stored video tags: %v", err)
	}
	if len(storedTags) != 3 || storedTags[0] != "concert" {
		t.Fatalf("unexpected stored video tags: %v", storedTags)
	}

	var jobState string
	if err := sqlDB.QueryRow(`SELECT state FROM index_jobs WHERE id = 30`).Scan(&jobState); err != nil {
		t.Fatalf("load annotate_video state: %v", err)
	}
	if jobState != "done" {
		t.Fatalf("expected annotate_video job done, got %s", jobState)
	}
}

func TestProcessOneReannotateVideoUsesDoubleAnnotationImageMaxSide(t *testing.T) {
	q, sqlDB := setupQueueTest(t)
	if _, err := sqlDB.Exec(`DELETE FROM index_jobs WHERE id = 1`); err != nil {
		t.Fatalf("delete default embed job: %v", err)
	}
	if _, err := sqlDB.Exec(`
UPDATE images
SET description = 'A singer on stage under bright lights.',
    tags_json = '["frame","stage"]'
WHERE id = 1
`); err != nil {
		t.Fatalf("seed frame annotations: %v", err)
	}
	if _, err := sqlDB.Exec(`
INSERT INTO videos(id, sha256, original_name, storage_path, mime_type, duration_ms, width, height, frame_count, transcript_text, reannotate_requested)
VALUES (11, 'vid11', 'concert_clip.mp4', 'videos/vid11', 'video/mp4', 9000, 1280, 720, 1, 'crowd cheering loudly', 1)
`); err != nil {
		t.Fatalf("insert video: %v", err)
	}
	if _, err := sqlDB.Exec(`
INSERT INTO video_frames(video_id, image_id, frame_index, timestamp_ms)
VALUES (11, 1, 0, 1000)
`); err != nil {
		t.Fatalf("insert video frame: %v", err)
	}
	if _, err := sqlDB.Exec(`
INSERT INTO index_jobs(id, kind, image_id, video_id, model_id, state)
VALUES (32, 'annotate_video', NULL, 11, 1, 'pending')
`); err != nil {
		t.Fatalf("insert annotate_video job: %v", err)
	}

	annotator := &fakeAnnotator{videoAnnotation: embedder.VideoAnnotation{
		Description: "A live concert performance with energetic stage lighting and crowd movement.",
		Tags:        []string{"concert", "music", "crowd"},
		IsNSFW:      false,
	}}
	q.Annotator = annotator

	processed, err := q.ProcessOne(context.Background(), "worker-1")
	if err != nil {
		t.Fatalf("process one: %v", err)
	}
	if !processed {
		t.Fatal("expected processed=true")
	}

	if annotator.videoCalls != 1 {
		t.Fatalf("expected one video annotation call, got %d", annotator.videoCalls)
	}
	if annotator.lastVideoInput.ImageMaxSideMultiplier != 2 {
		t.Fatalf("expected reannotate video to use 2x image max side multiplier, got %d", annotator.lastVideoInput.ImageMaxSideMultiplier)
	}

	var reannotateRequested int
	if err := sqlDB.QueryRow(`SELECT reannotate_requested FROM videos WHERE id = 11`).Scan(&reannotateRequested); err != nil {
		t.Fatalf("load video reannotate_requested: %v", err)
	}
	if reannotateRequested != 0 {
		t.Fatalf("expected video reannotate_requested reset to 0, got %d", reannotateRequested)
	}
}

func TestProcessOneAnnotateVideoWithMissingFrameAnnotationsSingleConn(t *testing.T) {
	// setupQueueTest already pins the production pool shape (one connection).
	q, sqlDB := setupQueueTest(t)

	if _, err := sqlDB.Exec(`DELETE FROM index_jobs WHERE id = 1`); err != nil {
		t.Fatalf("delete default embed job: %v", err)
	}
	if _, err := sqlDB.Exec(`
INSERT INTO videos(id, sha256, original_name, storage_path, mime_type, duration_ms, width, height, frame_count, transcript_text)
VALUES (10, 'vid10', 'clip.mp4', 'videos/vid10', 'video/mp4', 5000, 1280, 720, 1, 'hello crowd')
`); err != nil {
		t.Fatalf("insert video: %v", err)
	}
	if _, err := sqlDB.Exec(`
INSERT INTO video_frames(video_id, image_id, frame_index, timestamp_ms)
VALUES (10, 1, 0, 1000)
`); err != nil {
		t.Fatalf("insert video frame: %v", err)
	}
	if _, err := sqlDB.Exec(`
INSERT INTO index_jobs(id, kind, image_id, video_id, model_id, state)
VALUES (31, 'annotate_video', NULL, 10, 1, 'pending')
`); err != nil {
		t.Fatalf("insert annotate_video job: %v", err)
	}

	annotator := &fakeAnnotator{
		annotation: embedder.ImageAnnotation{
			Description: "A frame showing a cheering crowd.",
			Tags:        []string{"crowd", "stage"},
		},
		videoAnnotation: embedder.VideoAnnotation{
			Description: "A concert clip with a lively crowd and stage lights.",
			Tags:        []string{"concert", "crowd", "stage"},
		},
	}
	q.Annotator = annotator

	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
	defer cancel()

	processed, err := q.ProcessOne(ctx, "worker-1")
	if err != nil {
		t.Fatalf("process one: %v", err)
	}
	if !processed {
		t.Fatal("expected processed=true")
	}
	if annotator.videoFrameCalls != 1 {
		t.Fatalf("expected one compact video-frame annotation call, got %d", annotator.videoFrameCalls)
	}
	if annotator.optsCalls != 0 {
		t.Fatalf("expected no standalone annotate_image calls for video frame evidence, got %d", annotator.optsCalls)
	}
	if annotator.videoCalls != 1 {
		t.Fatalf("expected one video annotation call, got %d", annotator.videoCalls)
	}

	var frameDescription string
	var frameTagsJSON string
	if err := sqlDB.QueryRow(`SELECT description, tags_json FROM images WHERE id = 1`).Scan(&frameDescription, &frameTagsJSON); err != nil {
		t.Fatalf("load frame annotations: %v", err)
	}
	if frameDescription == "" {
		t.Fatalf("expected frame description to be stored")
	}

	var jobState string
	if err := sqlDB.QueryRow(`SELECT state FROM index_jobs WHERE id = 31`).Scan(&jobState); err != nil {
		t.Fatalf("load annotate_video state: %v", err)
	}
	if jobState != "done" {
		t.Fatalf("expected annotate_video job done, got %s", jobState)
	}
}

func TestProcessOneAnnotateVideoReusesDuplicateFrameAnnotation(t *testing.T) {
	q, sqlDB := setupQueueTest(t)
	if _, err := sqlDB.Exec(`DELETE FROM index_jobs WHERE id = 1`); err != nil {
		t.Fatalf("delete default embed job: %v", err)
	}
	if _, err := sqlDB.Exec(`
INSERT INTO videos(id, sha256, original_name, storage_path, mime_type, duration_ms, width, height, frame_count)
VALUES (12, 'vid12', 'loop.mp4', 'videos/vid12', 'video/mp4', 2000, 640, 360, 2)
`); err != nil {
		t.Fatalf("insert video: %v", err)
	}
	if _, err := sqlDB.Exec(`
INSERT INTO video_frames(video_id, image_id, frame_index, timestamp_ms)
VALUES (12, 1, 0, 0), (12, 1, 1, 1000)
`); err != nil {
		t.Fatalf("insert duplicate video frames: %v", err)
	}
	if _, err := sqlDB.Exec(`
INSERT INTO index_jobs(id, kind, image_id, video_id, model_id, state)
VALUES (33, 'annotate_video', NULL, 12, 1, 'pending')
`); err != nil {
		t.Fatalf("insert annotate_video job: %v", err)
	}

	annotator := &fakeAnnotator{
		annotation: embedder.ImageAnnotation{
			Description: "A duplicated sampled frame showing a looping scene.",
			Tags:        []string{"loop", "duplicate"},
		},
		videoAnnotation: embedder.VideoAnnotation{
			Description: "A short looping clip.",
			Tags:        []string{"loop"},
		},
	}
	q.Annotator = annotator

	processed, err := q.ProcessOne(context.Background(), "worker-1")
	if err != nil {
		t.Fatalf("process one: %v", err)
	}
	if !processed {
		t.Fatal("expected processed=true")
	}
	if annotator.videoFrameCalls != 1 {
		t.Fatalf("expected duplicate image_id to be annotated once, got %d calls", annotator.videoFrameCalls)
	}
	if annotator.videoCalls != 1 {
		t.Fatalf("expected one video annotation call, got %d", annotator.videoCalls)
	}
	if len(annotator.lastVideoInput.Frames) != 2 {
		t.Fatalf("expected both duplicate frame entries in video input, got %d", len(annotator.lastVideoInput.Frames))
	}
	for _, frame := range annotator.lastVideoInput.Frames {
		if frame.Description != "A duplicated sampled frame showing a looping scene." || len(frame.Tags) != 2 {
			t.Fatalf("expected duplicate frame input to reuse generated annotation, got %+v", frame)
		}
	}
}

func TestProcessOneRetriesAnnotateJobOnFailure(t *testing.T) {
	q, sqlDB := setupQueueTest(t)
	if _, err := sqlDB.Exec(`UPDATE index_jobs SET state = 'done' WHERE id = 1`); err != nil {
		t.Fatalf("mark embed job done: %v", err)
	}
	if _, err := sqlDB.Exec(`
INSERT INTO index_jobs(id, kind, image_id, model_id, state)
VALUES (2, 'annotate_image', 1, 1, 'pending')
`); err != nil {
		t.Fatalf("insert annotate job: %v", err)
	}
	q.Annotator = &fakeAnnotator{err: errors.New("annotate failed")}

	processed, err := q.ProcessOne(context.Background(), "worker-1")
	if err != nil {
		t.Fatalf("process one: %v", err)
	}
	if !processed {
		t.Fatal("expected processed=true")
	}

	var state string
	var description string
	var tagsJSON string
	if err := sqlDB.QueryRow(`SELECT j.state, i.description, i.tags_json FROM index_jobs j JOIN images i ON i.id = j.image_id WHERE j.id = 2`).Scan(&state, &description, &tagsJSON); err != nil {
		t.Fatalf("load final state: %v", err)
	}
	if state != "pending" {
		t.Fatalf("expected annotate job state pending for retry, got %s", state)
	}
	if description != "" || tagsJSON != "[]" {
		t.Fatalf("expected annotations to remain empty, got description=%q tags_json=%q", description, tagsJSON)
	}
}

func TestProcessOneSkipsAnnotateJobsWhenNoAnnotatorAvailable(t *testing.T) {
	q, sqlDB := setupQueueTest(t)
	if _, err := sqlDB.Exec(`UPDATE index_jobs SET state = 'done' WHERE id = 1`); err != nil {
		t.Fatalf("mark embed job done: %v", err)
	}
	if _, err := sqlDB.Exec(`
INSERT INTO index_jobs(id, kind, image_id, model_id, state)
VALUES (2, 'annotate_image', 1, 1, 'pending')
`); err != nil {
		t.Fatalf("insert annotate job: %v", err)
	}

	processed, err := q.ProcessOne(context.Background(), "worker-1")
	if err != nil {
		t.Fatalf("process one: %v", err)
	}
	if processed {
		t.Fatal("expected processed=false when only annotate jobs remain and annotator is unavailable")
	}
}

func TestProcessOneRetriesThenFailsAfterMaxAttempts(t *testing.T) {
	q, sqlDB := setupQueueTest(t)
	q.Embedder = &fakeEmbedder{err: errors.New("embed failed")}

	for i := 1; i <= 3; i++ {
		processed, err := q.ProcessOne(context.Background(), "worker-1")
		if err != nil {
			t.Fatalf("attempt %d process one: %v", i, err)
		}
		if !processed {
			t.Fatalf("attempt %d expected processed=true", i)
		}
	}

	var state string
	var attempts int
	if err := sqlDB.QueryRow(`SELECT state, attempts FROM index_jobs WHERE id = 1`).Scan(&state, &attempts); err != nil {
		t.Fatalf("select job final state: %v", err)
	}
	if state != "failed" {
		t.Fatalf("expected failed state, got %s", state)
	}
	if attempts != 3 {
		t.Fatalf("expected attempts=3, got %d", attempts)
	}
}

func TestProcessOneReturnsFalseWhenNoEligibleJobs(t *testing.T) {
	q, _ := setupQueueTest(t)

	// First run consumes the only pending job.
	_, _ = q.ProcessOne(context.Background(), "worker-1")

	processed, err := q.ProcessOne(context.Background(), "worker-1")
	if err != nil {
		t.Fatalf("process one: %v", err)
	}
	if processed {
		t.Fatal("expected processed=false when queue is empty")
	}
}

func TestProcessOneReclaimsExpiredLease(t *testing.T) {
	q, sqlDB := setupQueueTest(t)

	if _, err := sqlDB.Exec(`
UPDATE index_jobs
SET state = 'leased', leased_until = datetime('now', '-1 minute')
WHERE id = 1
`); err != nil {
		t.Fatalf("update job lease: %v", err)
	}

	processed, err := q.ProcessOne(context.Background(), "worker-1")
	if err != nil {
		t.Fatalf("process one: %v", err)
	}
	if !processed {
		t.Fatal("expected lease reclaim to process a job")
	}

	var state string
	if err := sqlDB.QueryRow(`SELECT state FROM index_jobs WHERE id = 1`).Scan(&state); err != nil {
		t.Fatalf("select state: %v", err)
	}
	if state != "done" {
		t.Fatalf("expected done after reclaim, got %s", state)
	}
}

func setupMultiImageQueue(t *testing.T, imageCount int) (*Queue, *sql.DB) {
	t.Helper()

	sqlDB, err := sql.Open("sqlite3", ":memory:")
	if err != nil {
		t.Fatalf("open sqlite: %v", err)
	}
	t.Cleanup(func() { _ = sqlDB.Close() })

	if err := db.RunMigrations(context.Background(), sqlDB); err != nil {
		t.Fatalf("run migrations: %v", err)
	}

	modelID, err := db.EnsureEmbeddingModel(context.Background(), sqlDB, db.EmbeddingModelSpec{
		Name:       "test-model",
		Version:    "v1",
		Dimensions: 4,
		Metric:     "cosine",
		Normalized: true,
	})
	if err != nil {
		t.Fatalf("ensure model: %v", err)
	}

	dataDir := t.TempDir()
	if err := os.MkdirAll(filepath.Join(dataDir, "images"), 0o755); err != nil {
		t.Fatalf("mkdir images dir: %v", err)
	}

	for i := 1; i <= imageCount; i++ {
		sha := fmt.Sprintf("sha%d", i)
		name := fmt.Sprintf("img%d.jpg", i)
		storagePath := fmt.Sprintf("images/%s", sha)
		if _, err := sqlDB.Exec(`
INSERT INTO images(id, sha256, original_name, storage_path, mime_type, width, height)
VALUES (?, ?, ?, ?, 'image/jpeg', 10, 10)
`, int64(i), sha, name, storagePath); err != nil {
			t.Fatalf("insert image %d: %v", i, err)
		}
		if err := os.WriteFile(filepath.Join(dataDir, "images", sha), []byte("test"), 0o644); err != nil {
			t.Fatalf("write image file %d: %v", i, err)
		}
		if _, err := sqlDB.Exec(`
INSERT INTO index_jobs(kind, image_id, model_id, state)
VALUES ('embed_image', ?, ?, 'pending')
`, int64(i), modelID); err != nil {
			t.Fatalf("insert job %d: %v", i, err)
		}
	}

	q := &Queue{
		DB:            sqlDB,
		DataDir:       dataDir,
		LeaseDuration: 30 * time.Second,
		Embedder:      &fakeEmbedder{vec: []float32{1, 2, 3, 4}},
		Index:         &fakeIndex{db: sqlDB},
	}

	return q, sqlDB
}

func TestClaimBatchClaimsUpToLimitJobsOfSameKind(t *testing.T) {
	q, _ := setupMultiImageQueue(t, 5)
	q.Embedder = &fakeBatchEmbedder{vec: []float32{1, 2, 3, 4}}

	jobs, err := q.claimBatch(context.Background(), "worker-1", 3)
	if err != nil {
		t.Fatalf("claim batch: %v", err)
	}
	if len(jobs) != 3 {
		t.Fatalf("expected 3 jobs, got %d", len(jobs))
	}
	for _, j := range jobs {
		if j.Kind != "embed_image" {
			t.Fatalf("expected embed_image kind, got %s", j.Kind)
		}
		if j.Attempts != 1 {
			t.Fatalf("expected attempts=1, got %d", j.Attempts)
		}
	}
}

func TestClaimBatchReturnsFewerWhenNotEnoughEligible(t *testing.T) {
	q, _ := setupMultiImageQueue(t, 2)
	q.Embedder = &fakeBatchEmbedder{vec: []float32{1, 2, 3, 4}}

	jobs, err := q.claimBatch(context.Background(), "worker-1", 5)
	if err != nil {
		t.Fatalf("claim batch: %v", err)
	}
	if len(jobs) != 2 {
		t.Fatalf("expected 2 jobs, got %d", len(jobs))
	}
}

func TestClaimBatchReturnsEmptyWhenNoEligibleJobs(t *testing.T) {
	q, _ := setupMultiImageQueue(t, 2)
	q.Embedder = &fakeBatchEmbedder{vec: []float32{1, 2, 3, 4}}

	_, _ = q.claimBatch(context.Background(), "worker-1", 10)

	jobs, err := q.claimBatch(context.Background(), "worker-1", 5)
	if err != nil {
		t.Fatalf("claim batch: %v", err)
	}
	if len(jobs) != 0 {
		t.Fatalf("expected 0 jobs, got %d", len(jobs))
	}
}

func TestClaimBatchAllLeasedWithSameOwner(t *testing.T) {
	q, sqlDB := setupMultiImageQueue(t, 3)
	q.Embedder = &fakeBatchEmbedder{vec: []float32{1, 2, 3, 4}}

	jobs, err := q.claimBatch(context.Background(), "batch-worker", 3)
	if err != nil {
		t.Fatalf("claim batch: %v", err)
	}
	if len(jobs) != 3 {
		t.Fatalf("expected 3 jobs, got %d", len(jobs))
	}

	for _, j := range jobs {
		var owner string
		var state string
		if err := sqlDB.QueryRow(`SELECT lease_owner, state FROM index_jobs WHERE id = ?`, j.ID).Scan(&owner, &state); err != nil {
			t.Fatalf("select job %d: %v", j.ID, err)
		}
		if owner != "batch-worker" {
			t.Fatalf("expected owner batch-worker, got %s", owner)
		}
		if state != "leased" {
			t.Fatalf("expected state leased, got %s", state)
		}
	}
}

func TestProcessBatchDefaultsOwnerBeforeClaiming(t *testing.T) {
	q, sqlDB := setupMultiImageQueue(t, 2)
	q.Embedder = &fakeBatchEmbedder{vec: []float32{1, 2, 3, 4}}
	if _, err := sqlDB.Exec(`
CREATE TRIGGER require_default_batch_owner
BEFORE UPDATE ON index_jobs
WHEN NEW.state = 'leased' AND NEW.lease_owner <> 'worker'
BEGIN
  SELECT RAISE(ABORT, 'unexpected lease owner');
END;
`); err != nil {
		t.Fatalf("create trigger: %v", err)
	}

	count, err := q.ProcessBatch(context.Background(), "", 2)
	if err != nil {
		t.Fatalf("process batch: %v", err)
	}
	if count != 2 {
		t.Fatalf("expected 2 processed jobs, got %d", count)
	}
}

func TestClaimBatchReturnsOnlyJobsLeasedByOwner(t *testing.T) {
	q, sqlDB := setupMultiImageQueue(t, 3)
	q.Embedder = &fakeBatchEmbedder{vec: []float32{1, 2, 3, 4}}

	if _, err := sqlDB.Exec(`
CREATE TRIGGER ignore_second_job_batch_claim
BEFORE UPDATE ON index_jobs
WHEN OLD.image_id = 2 AND NEW.state = 'leased'
BEGIN
  SELECT RAISE(IGNORE);
END;
`); err != nil {
		t.Fatalf("create trigger: %v", err)
	}

	jobs, err := q.claimBatch(context.Background(), "worker-1", 3)
	if err != nil {
		t.Fatalf("claim batch: %v", err)
	}
	if len(jobs) != 2 {
		t.Fatalf("expected only 2 successfully leased jobs, got %d: %+v", len(jobs), jobs)
	}
	for _, job := range jobs {
		if job.ImageID == 2 {
			t.Fatalf("claimBatch returned unleased job: %+v", job)
		}
	}

	var state string
	var owner sql.NullString
	if err := sqlDB.QueryRow(`SELECT state, lease_owner FROM index_jobs WHERE image_id = 2`).Scan(&state, &owner); err != nil {
		t.Fatalf("select skipped job: %v", err)
	}
	if state != "pending" || owner.Valid {
		t.Fatalf("expected skipped job to remain pending with no owner, got state=%s owner=%q valid=%v", state, owner.String, owner.Valid)
	}
}

func TestClaimBatchSkipsExpiredLeasesAndPendingOnly(t *testing.T) {
	q, sqlDB := setupMultiImageQueue(t, 4)
	q.Embedder = &fakeBatchEmbedder{vec: []float32{1, 2, 3, 4}}

	if _, err := sqlDB.Exec(`UPDATE index_jobs SET state = 'leased', leased_until = datetime('now', '-1 minute') WHERE image_id = 1`); err != nil {
		t.Fatalf("expire lease: %v", err)
	}
	if _, err := sqlDB.Exec(`UPDATE index_jobs SET state = 'done' WHERE image_id = 2`); err != nil {
		t.Fatalf("mark done: %v", err)
	}

	jobs, err := q.claimBatch(context.Background(), "worker-1", 4)
	if err != nil {
		t.Fatalf("claim batch: %v", err)
	}
	if len(jobs) != 3 {
		t.Fatalf("expected 3 jobs (1 expired lease + 2 pending, skipping 1 done), got %d", len(jobs))
	}
}

func TestClaimBatchWithAnnotatorClaimsEmbedFirst(t *testing.T) {
	q, sqlDB := setupMultiImageQueue(t, 3)
	q.Embedder = &fakeBatchEmbedder{vec: []float32{1, 2, 3, 4}}
	if _, err := sqlDB.Exec(`UPDATE index_jobs SET state = 'done' WHERE image_id = 1`); err != nil {
		t.Fatalf("mark done: %v", err)
	}
	if _, err := sqlDB.Exec(`
INSERT INTO index_jobs(kind, image_id, model_id, state)
VALUES ('annotate_image', 1, 1, 'pending')
`); err != nil {
		t.Fatalf("insert annotate job: %v", err)
	}
	q.Annotator = &fakeAnnotator{annotation: embedder.ImageAnnotation{Description: "desc", Tags: []string{"t"}}}

	jobs, err := q.claimBatch(context.Background(), "worker-1", 5)
	if err != nil {
		t.Fatalf("claim batch: %v", err)
	}
	if len(jobs) < 2 {
		t.Fatalf("expected at least 2 jobs, got %d", len(jobs))
	}
	for _, j := range jobs {
		if j.Kind != "embed_image" {
			t.Fatalf("expected all batched jobs to be embed_image, got %s", j.Kind)
		}
	}
}

func TestClaimBatchWithAnnotatorClaimsAnnotateImagesAfterEmbedsDone(t *testing.T) {
	q, sqlDB := setupMultiImageQueue(t, 2)
	if _, err := sqlDB.Exec(`UPDATE index_jobs SET state = 'done' WHERE kind = ?`, jobkind.EmbedImage); err != nil {
		t.Fatalf("mark embed jobs done: %v", err)
	}
	if _, err := sqlDB.Exec(`
INSERT INTO index_jobs(kind, image_id, model_id, state)
VALUES (?, 1, 1, 'pending'), (?, 2, 1, 'pending')
`, jobkind.AnnotateImage, jobkind.AnnotateImage); err != nil {
		t.Fatalf("insert annotate jobs: %v", err)
	}
	q.Annotator = &fakeAnnotator{annotation: embedder.ImageAnnotation{Description: "desc", Tags: []string{"t"}}}

	jobs, err := q.claimBatch(context.Background(), "worker-1", 2)
	if err != nil {
		t.Fatalf("claim batch: %v", err)
	}
	if len(jobs) != 1 {
		t.Fatalf("expected 1 immediately runnable annotate job, got %d", len(jobs))
	}
	for _, job := range jobs {
		if job.Kind != jobkind.AnnotateImage {
			t.Fatalf("claimed kind: got=%q want=%q", job.Kind, jobkind.AnnotateImage)
		}
	}
}

func TestProcessBatchProcessesMultipleJobs(t *testing.T) {
	q, sqlDB := setupMultiImageQueue(t, 5)
	q.Embedder = &fakeBatchEmbedder{vec: []float32{1, 2, 3, 4}}

	count, err := q.ProcessBatch(context.Background(), "worker-1", 3)
	if err != nil {
		t.Fatalf("process batch: %v", err)
	}
	if count != 3 {
		t.Fatalf("expected 3 processed, got %d", count)
	}

	var doneCount int
	if err := sqlDB.QueryRow(`SELECT COUNT(*) FROM index_jobs WHERE state = 'done'`).Scan(&doneCount); err != nil {
		t.Fatalf("count done: %v", err)
	}
	if doneCount != 3 {
		t.Fatalf("expected 3 done jobs, got %d", doneCount)
	}

	var pendingCount int
	if err := sqlDB.QueryRow(`SELECT COUNT(*) FROM index_jobs WHERE state = 'pending'`).Scan(&pendingCount); err != nil {
		t.Fatalf("count pending: %v", err)
	}
	if pendingCount != 2 {
		t.Fatalf("expected 2 pending jobs, got %d", pendingCount)
	}
}

func TestProcessBatchProcessesAnnotateImageJob(t *testing.T) {
	q, sqlDB := setupQueueTest(t)
	if _, err := sqlDB.Exec(`UPDATE index_jobs SET state = 'done' WHERE id = 1`); err != nil {
		t.Fatalf("mark embed job done: %v", err)
	}
	if _, err := sqlDB.Exec(`
INSERT INTO index_jobs(id, kind, image_id, model_id, state)
VALUES (2, 'annotate_image', 1, 1, 'pending')
`); err != nil {
		t.Fatalf("insert annotate job: %v", err)
	}
	annotator := &fakeAnnotator{annotation: embedder.ImageAnnotation{
		Description: "Batch-annotated description.",
		Tags:        []string{"batch", "annotated"},
	}}
	q.Annotator = annotator

	count, err := q.ProcessBatch(context.Background(), "worker-1", 1)
	if err != nil {
		t.Fatalf("process batch: %v", err)
	}
	if count != 1 {
		t.Fatalf("expected 1 processed annotate job, got %d", count)
	}

	var description string
	var tagsJSON string
	if err := sqlDB.QueryRow(`SELECT description, tags_json FROM images WHERE id = 1`).Scan(&description, &tagsJSON); err != nil {
		t.Fatalf("load stored annotations: %v", err)
	}
	if description != "Batch-annotated description." {
		t.Fatalf("unexpected description: %q", description)
	}
	var tags []string
	if err := json.Unmarshal([]byte(tagsJSON), &tags); err != nil {
		t.Fatalf("decode stored tags: %v", err)
	}
	if len(tags) != 2 || tags[0] != "batch" {
		t.Fatalf("unexpected tags: %v", tags)
	}
}

func TestProcessBatchClaimsOneAnnotateImageJobWhenEmbedsDone(t *testing.T) {
	q, sqlDB := setupMultiImageQueue(t, 2)
	if _, err := sqlDB.Exec(`UPDATE index_jobs SET state = 'done' WHERE kind = ?`, jobkind.EmbedImage); err != nil {
		t.Fatalf("mark embed jobs done: %v", err)
	}
	if _, err := sqlDB.Exec(`
INSERT INTO index_jobs(kind, image_id, model_id, state)
VALUES (?, 1, 1, 'pending'), (?, 2, 1, 'pending')
`, jobkind.AnnotateImage, jobkind.AnnotateImage); err != nil {
		t.Fatalf("insert annotate jobs: %v", err)
	}
	q.Annotator = &fakeAnnotator{annotation: embedder.ImageAnnotation{Description: "Batch desc", Tags: []string{"batch"}}}

	count, err := q.ProcessBatch(context.Background(), "worker-1", 2)
	if err != nil {
		t.Fatalf("process batch: %v", err)
	}
	if count != 1 {
		t.Fatalf("expected 1 processed annotate job, got %d", count)
	}

	var pending int
	if err := sqlDB.QueryRow(`SELECT COUNT(*) FROM index_jobs WHERE kind = ? AND state = 'pending'`, jobkind.AnnotateImage).Scan(&pending); err != nil {
		t.Fatalf("count pending annotate jobs: %v", err)
	}
	if pending != 1 {
		t.Fatalf("expected 1 unclaimed annotate job, got %d", pending)
	}
}

func TestProcessBatchTranscribeVideoWithoutAudioMarksDone(t *testing.T) {
	q, sqlDB := setupQueueTest(t)
	q.Transcriber = &fakeVideoTranscriber{err: transcribe.ErrNoAudio}
	q.TextEmbedder = &fakeEmbedder{err: errors.New("text embedder should not be called when video has no audio")}

	modelID := seedVideoTranscribeJob(t, q, sqlDB, 8, 18)

	count, err := q.ProcessBatch(context.Background(), "worker-1", 1)
	if err != nil {
		t.Fatalf("process batch: %v", err)
	}
	if count != 1 {
		t.Fatalf("expected 1 processed transcribe job, got %d", count)
	}

	var transcriptText string
	if err := sqlDB.QueryRow(`SELECT transcript_text FROM videos WHERE id = 8`).Scan(&transcriptText); err != nil {
		t.Fatalf("select transcript: %v", err)
	}
	if transcriptText != "" {
		t.Fatalf("expected empty transcript text for no-audio video, got %q", transcriptText)
	}

	var jobState string
	if err := sqlDB.QueryRow(`SELECT state FROM index_jobs WHERE id = 18`).Scan(&jobState); err != nil {
		t.Fatalf("select transcribe job state: %v", err)
	}
	if jobState != "done" {
		t.Fatalf("expected transcribe job done for no-audio video, got %s", jobState)
	}

	var transcriptEmbeddings int
	if err := sqlDB.QueryRow(`SELECT COUNT(*) FROM video_transcript_embeddings WHERE video_id = 8 AND model_id = ?`, modelID).Scan(&transcriptEmbeddings); err != nil {
		t.Fatalf("count transcript embeddings: %v", err)
	}
	if transcriptEmbeddings != 0 {
		t.Fatalf("expected no transcript embeddings for no-audio video, got %d", transcriptEmbeddings)
	}
}

func TestProcessBatchReturnsZeroWhenEmpty(t *testing.T) {
	q, _ := setupMultiImageQueue(t, 0)

	count, err := q.ProcessBatch(context.Background(), "worker-1", 5)
	if err != nil {
		t.Fatalf("process batch: %v", err)
	}
	if count != 0 {
		t.Fatalf("expected 0 processed, got %d", count)
	}
}

func TestProcessBatchContinuesOnSingleJobFailure(t *testing.T) {
	q, sqlDB := setupMultiImageQueue(t, 3)
	q.Embedder = &fakeBatchEmbedder{vec: []float32{1, 2, 3, 4}}

	if _, err := sqlDB.Exec(`DELETE FROM image_embeddings WHERE image_id = 2`); err != nil {
		t.Fatalf("cleanup: %v", err)
	}
	q.Index = &failingAtIndex{failAtImageID: 2, db: sqlDB}

	count, err := q.ProcessBatch(context.Background(), "worker-1", 3)
	if err != nil {
		t.Fatalf("process batch: %v", err)
	}
	if count != 2 {
		t.Fatalf("expected 2 processed (skipping 1 failure), got %d", count)
	}

	var doneCount int
	if err := sqlDB.QueryRow(`SELECT COUNT(*) FROM index_jobs WHERE state = 'done'`).Scan(&doneCount); err != nil {
		t.Fatalf("count done: %v", err)
	}
	if doneCount != 2 {
		t.Fatalf("expected 2 done jobs, got %d", doneCount)
	}

	var pendingCount int
	if err := sqlDB.QueryRow(`SELECT COUNT(*) FROM index_jobs WHERE state = 'pending'`).Scan(&pendingCount); err != nil {
		t.Fatalf("count pending: %v", err)
	}
	if pendingCount != 1 {
		t.Fatalf("expected 1 pending job (retried), got %d", pendingCount)
	}
}

func TestProcessBatchUsesEmbedImagesWhenAvailable(t *testing.T) {
	q, sqlDB := setupMultiImageQueue(t, 3)
	batch := &fakeBatchEmbedder{vec: []float32{1, 2, 3, 4}}
	q.Embedder = batch

	count, err := q.ProcessBatch(context.Background(), "worker-1", 3)
	if err != nil {
		t.Fatalf("process batch: %v", err)
	}
	if count != 3 {
		t.Fatalf("expected 3 processed jobs, got %d", count)
	}
	if batch.embedBatchCalls != 1 {
		t.Fatalf("expected 1 EmbedImages call, got %d", batch.embedBatchCalls)
	}
	if batch.embedImageCalls != 0 {
		t.Fatalf("expected 0 EmbedImage calls, got %d", batch.embedImageCalls)
	}
	if len(batch.batchPaths) != 3 {
		t.Fatalf("expected 3 batch paths, got %d", len(batch.batchPaths))
	}

	var doneCount int
	if err := sqlDB.QueryRow(`SELECT COUNT(*) FROM index_jobs WHERE state = 'done'`).Scan(&doneCount); err != nil {
		t.Fatalf("count done: %v", err)
	}
	if doneCount != 3 {
		t.Fatalf("expected 3 done jobs, got %d", doneCount)
	}
}

func TestProcessBatchRetriesAllJobsWhenBatchEmbedFails(t *testing.T) {
	q, sqlDB := setupMultiImageQueue(t, 3)
	q.Embedder = &fakeBatchEmbedder{vec: []float32{1, 2, 3, 4}, batchErr: errors.New("batch failed")}

	count, err := q.ProcessBatch(context.Background(), "worker-1", 3)
	if err != nil {
		t.Fatalf("process batch: %v", err)
	}
	if count != 0 {
		t.Fatalf("expected 0 processed jobs, got %d", count)
	}

	var pendingCount int
	if err := sqlDB.QueryRow(`SELECT COUNT(*) FROM index_jobs WHERE state = 'pending'`).Scan(&pendingCount); err != nil {
		t.Fatalf("count pending: %v", err)
	}
	if pendingCount != 3 {
		t.Fatalf("expected 3 pending jobs after retry, got %d", pendingCount)
	}
}

func TestProcessBatchRenewsLeasesForSlowBatchEmbed(t *testing.T) {
	q, sqlDB := setupMultiImageQueue(t, 2)
	q.LeaseDuration = 2 * time.Second
	batch := &fakeBatchEmbedder{vec: []float32{1, 2, 3, 4}, batchDelay: 3200 * time.Millisecond}
	q.Embedder = batch

	count, err := q.ProcessBatch(context.Background(), "worker-1", 2)
	if err != nil {
		t.Fatalf("process batch: %v", err)
	}
	if count != 2 {
		t.Fatalf("expected 2 processed jobs, got %d", count)
	}
	if batch.embedBatchCalls != 1 {
		t.Fatalf("expected 1 EmbedImages call, got %d", batch.embedBatchCalls)
	}

	var doneCount, otherCount int
	if err := sqlDB.QueryRow(`SELECT COUNT(*) FROM index_jobs WHERE state = 'done'`).Scan(&doneCount); err != nil {
		t.Fatalf("count done: %v", err)
	}
	if err := sqlDB.QueryRow(`SELECT COUNT(*) FROM index_jobs WHERE state != 'done'`).Scan(&otherCount); err != nil {
		t.Fatalf("count other: %v", err)
	}
	if doneCount != 2 || otherCount != 0 {
		t.Fatalf("expected 2 done and 0 other jobs, got done=%d other=%d", doneCount, otherCount)
	}

	// Nothing is left to reclaim.
	again, err := q.ProcessBatch(context.Background(), "worker-1", 2)
	if err != nil {
		t.Fatalf("second process batch: %v", err)
	}
	if again != 0 || batch.embedBatchCalls != 1 {
		t.Fatalf("expected no re-claim, got processed=%d calls=%d", again, batch.embedBatchCalls)
	}
}

func TestProcessBatchFailsSlowFailingBatchAfterMaxAttempts(t *testing.T) {
	q, sqlDB := setupMultiImageQueue(t, 2)
	q.LeaseDuration = 2 * time.Second
	q.Embedder = &fakeBatchEmbedder{vec: []float32{1, 2, 3, 4}, batchDelay: 3200 * time.Millisecond, batchErr: errors.New("batch failed")}
	if _, err := sqlDB.Exec(`UPDATE index_jobs SET max_attempts = 1`); err != nil {
		t.Fatalf("seed max_attempts: %v", err)
	}

	count, err := q.ProcessBatch(context.Background(), "worker-1", 2)
	if err != nil {
		t.Fatalf("process batch: %v", err)
	}
	if count != 0 {
		t.Fatalf("expected 0 processed jobs, got %d", count)
	}

	var failedCount int
	if err := sqlDB.QueryRow(`SELECT COUNT(*) FROM index_jobs WHERE state = 'failed'`).Scan(&failedCount); err != nil {
		t.Fatalf("count failed: %v", err)
	}
	if failedCount != 2 {
		t.Fatalf("expected 2 failed jobs, got %d", failedCount)
	}
}

type failingAtIndex struct {
	failAtImageID int64
	db            *sql.DB
	upserts       int
}

func (f *failingAtIndex) Upsert(_ context.Context, imageID int64, modelID int64, vec []float32) error {
	if imageID == f.failAtImageID {
		return errors.New("index unavailable")
	}
	if f.db != nil {
		if _, err := f.db.Exec(`
INSERT INTO image_embeddings(image_id, model_id, dim, vector_blob)
VALUES (?, ?, ?, ?)
ON CONFLICT(image_id, model_id)
DO UPDATE SET
  dim = excluded.dim,
  vector_blob = excluded.vector_blob,
  updated_at = datetime('now')
`, imageID, modelID, len(vec), vectorindex.FloatsToBlob(vec)); err != nil {
			return err
		}
	}
	f.upserts++
	return nil
}

func (f *failingAtIndex) Delete(context.Context, int64, int64) error { return nil }

func (f *failingAtIndex) Search(context.Context, int64, []float32, int) ([]vectorindex.SearchHit, error) {
	return nil, nil
}

func (f *failingAtIndex) SearchByImageID(context.Context, int64, int64, int) ([]vectorindex.SearchHit, error) {
	return nil, nil
}

func TestProcessOneSetsRunAfterWhenRetryDelayConfigured(t *testing.T) {
	q, sqlDB := setupQueueTest(t)
	q.Embedder = &fakeEmbedder{err: errors.New("sidecar unavailable")}
	q.RetryBaseDelay = 2 * time.Second

	processed, err := q.ProcessOne(context.Background(), "worker-1")
	if err != nil {
		t.Fatalf("process one: %v", err)
	}
	if !processed {
		t.Fatal("expected processed=true")
	}

	var state string
	var runAfter sql.NullString
	if err := sqlDB.QueryRow(`SELECT state, run_after FROM index_jobs WHERE id = 1`).Scan(&state, &runAfter); err != nil {
		t.Fatalf("select job retry data: %v", err)
	}
	if state != "pending" {
		t.Fatalf("expected pending state for retry, got %s", state)
	}
	if !runAfter.Valid || runAfter.String == "" {
		t.Fatal("expected run_after to be set for delayed retry")
	}

	var future int
	if err := sqlDB.QueryRow(`
SELECT CASE WHEN run_after > datetime('now') THEN 1 ELSE 0 END
FROM index_jobs
WHERE id = 1
`).Scan(&future); err != nil {
		t.Fatalf("compare run_after with now: %v", err)
	}
	if future != 1 {
		t.Fatalf("expected run_after in the future, got run_after=%q", runAfter.String)
	}
}

// TestCompleteJobRejectsStaleClaimByOtherOwner is the regression test for
// issue #057: a worker whose lease expired and was reclaimed by a different
// owner must not be able to overwrite metadata. The completion and failure
// paths must check lease_owner + state + leased_until and return
// ErrStaleClaim instead of a successful write.
func TestCompleteJobRejectsStaleClaimByOtherOwner(t *testing.T) {
	q, sqlDB := setupQueueTest(t)

	// Pretend worker-A finished work, then its lease expired and worker-B
	// reclaimed the same job. The image metadata under worker-A's view
	// must not be persisted.
	if _, err := sqlDB.Exec(`
UPDATE index_jobs
SET state = 'leased',
    lease_owner = 'worker-B',
    leased_until = datetime('now', '+1 minute'),
    attempts = 2,
    last_error = NULL
WHERE id = 1
`); err != nil {
		t.Fatalf("simulate reclaim by worker-B: %v", err)
	}
	if _, err := sqlDB.Exec(`
UPDATE images
SET description = 'original-description', tags_json = '["original-tag"]'
WHERE id = 1
`); err != nil {
		t.Fatalf("seed original image metadata: %v", err)
	}

	job := claimedJob{
		ID:          1,
		Kind:        jobkind.AnnotateImage,
		ImageID:     1,
		ModelID:     1,
		Attempts:    2,
		MaxAttempts: 3,
		LeaseOwner:  "worker-A",
	}
	annotation := &embedder.ImageAnnotation{
		Description: "stale-description",
		Tags:        []string{"stale-tag"},
	}

	err := q.completeJob(context.Background(), job, annotation)
	if !errors.Is(err, ErrStaleClaim) {
		t.Fatalf("expected ErrStaleClaim, got %v", err)
	}

	// The job must remain leased by worker-B, not done.
	var state string
	var owner string
	if err := sqlDB.QueryRow(`SELECT state, lease_owner FROM index_jobs WHERE id = 1`).Scan(&state, &owner); err != nil {
		t.Fatalf("select job after stale claim: %v", err)
	}
	if state != "leased" {
		t.Fatalf("expected state=leased after stale claim, got %q", state)
	}
	if owner != "worker-B" {
		t.Fatalf("expected lease_owner=worker-B after stale claim, got %q", owner)
	}

	// The image metadata must not have been overwritten by worker-A.
	var desc, tagsJSON string
	if err := sqlDB.QueryRow(`SELECT description, tags_json FROM images WHERE id = 1`).Scan(&desc, &tagsJSON); err != nil {
		t.Fatalf("select image after stale claim: %v", err)
	}
	if desc != "original-description" {
		t.Fatalf("image description was overwritten by stale claim: got %q", desc)
	}
	if tagsJSON != `["original-tag"]` {
		t.Fatalf("image tags were overwritten by stale claim: got %q", tagsJSON)
	}
}

// TestFailOrRetryRejectsStaleClaimByOtherOwner covers the failure path for
// issue #057: a worker that fails after its lease was reclaimed must not
// be able to mark the job pending/failed and steal attempts from the new
// owner.
func TestFailOrRetryRejectsStaleClaimByOtherOwner(t *testing.T) {
	q, sqlDB := setupQueueTest(t)

	if _, err := sqlDB.Exec(`
UPDATE index_jobs
SET state = 'leased',
    lease_owner = 'worker-B',
    leased_until = datetime('now', '+1 minute'),
    attempts = 2,
    last_error = NULL
WHERE id = 1
`); err != nil {
		t.Fatalf("simulate reclaim by worker-B: %v", err)
	}

	job := claimedJob{
		ID:          1,
		Kind:        jobkind.EmbedImage,
		ImageID:     1,
		ModelID:     1,
		Attempts:    2,
		MaxAttempts: 3,
		LeaseOwner:  "worker-A",
	}

	err := q.failOrRetry(context.Background(), job, errors.New("worker-A slow"))
	if !errors.Is(err, ErrStaleClaim) {
		t.Fatalf("expected ErrStaleClaim, got %v", err)
	}

	var state string
	var owner string
	var lastError string
	if err := sqlDB.QueryRow(`SELECT state, lease_owner, COALESCE(last_error, '') FROM index_jobs WHERE id = 1`).Scan(&state, &owner, &lastError); err != nil {
		t.Fatalf("select job after stale fail: %v", err)
	}
	if state != "leased" || owner != "worker-B" {
		t.Fatalf("expected leased by worker-B after stale fail, got state=%q owner=%q", state, owner)
	}
	if lastError != "" {
		t.Fatalf("expected last_error to remain empty, got %q", lastError)
	}
}

// TestCompleteVideoJobRejectsStaleClaimByOtherOwner covers the video
// completion path (annotate_video / transcribe_video) for issue #057.
func TestCompleteVideoJobRejectsStaleClaimByOtherOwner(t *testing.T) {
	q, sqlDB := setupQueueTest(t)

	// Add a video row and a video transcribe job leased by worker-B.
	if _, err := sqlDB.Exec(`
INSERT INTO videos(id, sha256, original_name, storage_path, mime_type, duration_ms, width, height, frame_count)
VALUES (3, 'v3', 'clip.mp4', 'videos/clip', 'video/mp4', 1000, 640, 360, 1)
`); err != nil {
		t.Fatalf("insert video: %v", err)
	}
	if _, err := sqlDB.Exec(`
INSERT INTO video_frames(video_id, image_id, frame_index, timestamp_ms)
VALUES (3, 1, 0, 0)
`); err != nil {
		t.Fatalf("insert video frame: %v", err)
	}
	if err := os.MkdirAll(filepath.Join(q.DataDir, "videos"), 0o755); err != nil {
		t.Fatalf("mkdir videos: %v", err)
	}
	var modelID int64
	if err := sqlDB.QueryRow(`SELECT id FROM embedding_models LIMIT 1`).Scan(&modelID); err != nil {
		t.Fatalf("select model id: %v", err)
	}
	if _, err := sqlDB.Exec(`
INSERT INTO index_jobs(id, kind, image_id, video_id, model_id, state, lease_owner, leased_until, attempts, max_attempts)
VALUES (10, 'transcribe_video', NULL, 3, ?, 'leased', 'worker-B', datetime('now', '+1 minute'), 2, 3)
`, modelID); err != nil {
		t.Fatalf("insert transcribe job: %v", err)
	}
	if _, err := sqlDB.Exec(`
UPDATE videos SET transcript_text = 'original-transcript' WHERE id = 3
`); err != nil {
		t.Fatalf("seed original transcript: %v", err)
	}

	job := claimedJob{
		ID:          10,
		Kind:        jobkind.TranscribeVideo,
		VideoID:     3,
		ModelID:     modelID,
		Attempts:    2,
		MaxAttempts: 3,
		LeaseOwner:  "worker-A",
	}

	err := q.completeVideoTranscriptJob(context.Background(), job, 3, transcribe.Transcript{Text: "stale-transcript"}, nil)
	if !errors.Is(err, ErrStaleClaim) {
		t.Fatalf("expected ErrStaleClaim, got %v", err)
	}

	var state string
	var owner string
	if err := sqlDB.QueryRow(`SELECT state, lease_owner FROM index_jobs WHERE id = 10`).Scan(&state, &owner); err != nil {
		t.Fatalf("select job after stale complete: %v", err)
	}
	if state != "leased" || owner != "worker-B" {
		t.Fatalf("expected leased by worker-B, got state=%q owner=%q", state, owner)
	}
	var transcript string
	if err := sqlDB.QueryRow(`SELECT transcript_text FROM videos WHERE id = 3`).Scan(&transcript); err != nil {
		t.Fatalf("select transcript: %v", err)
	}
	if transcript != "original-transcript" {
		t.Fatalf("transcript was overwritten by stale claim: got %q", transcript)
	}
}

// TestRenewLeaseExtendsActiveOwner ensures lease renewal only succeeds for
// the current owner; once reclaimed, the original owner cannot extend the
// lease and trip up the new owner.
func TestRenewLeaseExtendsActiveOwner(t *testing.T) {
	q, sqlDB := setupQueueTest(t)

	if _, err := sqlDB.Exec(`
UPDATE index_jobs
SET state = 'leased', lease_owner = 'worker-A', leased_until = datetime('now', '+5 seconds'), attempts = 1
WHERE id = 1
`); err != nil {
		t.Fatalf("seed leased by worker-A: %v", err)
	}
	if err := q.RenewLease(context.Background(), 1, "worker-A", 30*time.Second); err != nil {
		t.Fatalf("renew lease as owner: %v", err)
	}
	var newUntil string
	if err := sqlDB.QueryRow(`SELECT leased_until FROM index_jobs WHERE id = 1`).Scan(&newUntil); err != nil {
		t.Fatalf("select renewed lease: %v", err)
	}
	if newUntil == "" {
		t.Fatal("expected renewed leased_until to be set")
	}

	// Reclaim by worker-B, then worker-A's renewal must fail.
	if _, err := sqlDB.Exec(`
UPDATE index_jobs SET lease_owner = 'worker-B', leased_until = datetime('now', '+30 seconds')
WHERE id = 1
`); err != nil {
		t.Fatalf("reclaim by worker-B: %v", err)
	}
	err := q.RenewLease(context.Background(), 1, "worker-A", 30*time.Second)
	if !errors.Is(err, ErrStaleClaim) {
		t.Fatalf("expected ErrStaleClaim from stale renewal, got %v", err)
	}
}

func TestProcessOneRenewsLeaseForSlowAnnotateImageJob(t *testing.T) {
	q, sqlDB := setupQueueTest(t)
	q.LeaseDuration = 2 * time.Second
	q.Annotator = &fakeAnnotator{
		delay:      3200 * time.Millisecond,
		annotation: embedder.ImageAnnotation{Description: "slow but valid", Tags: []string{"slow"}},
	}

	if _, err := sqlDB.Exec(`
UPDATE index_jobs
SET kind = 'annotate_image', state = 'pending', attempts = 0, max_attempts = 3,
    leased_until = NULL, lease_owner = NULL, last_error = NULL
WHERE id = 1
`); err != nil {
		t.Fatalf("seed annotate job: %v", err)
	}

	processed, err := q.ProcessOne(context.Background(), "worker-1")
	if err != nil {
		t.Fatalf("process slow annotation: %v", err)
	}
	if !processed {
		t.Fatal("expected slow annotation job to process")
	}

	var state string
	var desc string
	var tagsJSON string
	if err := sqlDB.QueryRow(`
SELECT j.state, COALESCE(i.description, ''), COALESCE(i.tags_json, '')
FROM index_jobs j
JOIN images i ON i.id = j.image_id
WHERE j.id = 1
`).Scan(&state, &desc, &tagsJSON); err != nil {
		t.Fatalf("select completed slow annotation: %v", err)
	}
	if state != "done" {
		t.Fatalf("expected slow annotation job done, got %q", state)
	}
	if desc != "slow but valid" || tagsJSON != `["slow"]` {
		t.Fatalf("expected annotation persisted, got desc=%q tags=%q", desc, tagsJSON)
	}
}

func TestProcessOneReannotatesImageWithExistingTextWhenFlagged(t *testing.T) {
	q, sqlDB := setupQueueTest(t)
	if _, err := sqlDB.Exec(`UPDATE index_jobs SET state = 'done' WHERE id = 1`); err != nil {
		t.Fatalf("mark embed job done: %v", err)
	}
	if _, err := sqlDB.Exec(`
UPDATE images
SET title = 'Old', summary = 'Old summary', description = 'An old annotation.', tags_json = '["old"]', reannotate_requested = 1
WHERE id = 1
`); err != nil {
		t.Fatalf("seed flagged image with existing text: %v", err)
	}
	if _, err := sqlDB.Exec(`
INSERT INTO index_jobs(id, kind, image_id, model_id, state)
VALUES (2, 'annotate_image', 1, 1, 'pending')
`); err != nil {
		t.Fatalf("insert annotate job: %v", err)
	}
	annotator := &fakeAnnotator{annotation: embedder.ImageAnnotation{
		Title:       "New",
		Description: "A refreshed annotation.",
		Tags:        []string{"new"},
	}}
	q.Annotator = annotator

	processed, err := q.ProcessOne(context.Background(), "worker-1")
	if err != nil {
		t.Fatalf("process one: %v", err)
	}
	if !processed {
		t.Fatal("expected processed=true")
	}
	if annotator.optsCalls != 1 {
		t.Fatalf("expected the flagged image to be re-annotated despite existing text, got %d calls", annotator.optsCalls)
	}
	var description string
	var reannotateRequested int
	if err := sqlDB.QueryRow(`SELECT description, reannotate_requested FROM images WHERE id = 1`).Scan(&description, &reannotateRequested); err != nil {
		t.Fatal(err)
	}
	if description != "A refreshed annotation." || reannotateRequested != 0 {
		t.Fatalf("expected replaced text and cleared flag, got description=%q flag=%d", description, reannotateRequested)
	}
}

// Re-annotation must merge with manual edits (meta/issues/110): user tags
// stay, removed annotator tags stay hidden, a manual title is kept.
func TestReannotationPreservesManualTagsAndTitle(t *testing.T) {
	q, sqlDB := setupQueueTest(t)
	if _, err := sqlDB.Exec(`UPDATE index_jobs SET state = 'done' WHERE id = 1`); err != nil {
		t.Fatalf("mark embed job done: %v", err)
	}
	if _, err := sqlDB.Exec(`
UPDATE images
SET title = 'My title', user_title = 'My title', description = 'Old text.',
    tags_json = '["cat","holiday"]', annotator_tags_json = '["cat","blurry"]',
    user_tags_json = '["holiday"]', removed_tags_json = '["blurry"]', reannotate_requested = 1
WHERE id = 1
`); err != nil {
		t.Fatalf("seed edited image: %v", err)
	}
	if _, err := sqlDB.Exec(`INSERT INTO index_jobs(id, kind, image_id, model_id, state) VALUES (2, 'annotate_image', 1, 1, 'pending')`); err != nil {
		t.Fatalf("seed annotate job: %v", err)
	}
	q.Annotator = &fakeAnnotator{annotation: embedder.ImageAnnotation{
		Title:       "Annotator title",
		Description: "Fresh text.",
		Tags:        []string{"cat", "blurry", "outdoor"},
	}}

	processed, err := q.ProcessOne(context.Background(), "worker-1")
	if err != nil || !processed {
		t.Fatalf("process: processed=%v err=%v", processed, err)
	}
	var title, tags, annotator string
	if err := sqlDB.QueryRow(`SELECT title, tags_json, annotator_tags_json FROM images WHERE id = 1`).Scan(&title, &tags, &annotator); err != nil {
		t.Fatal(err)
	}
	if title != "My title" || tags != `["cat","outdoor","holiday"]` || annotator != `["cat","blurry","outdoor"]` {
		t.Fatalf("after reannotate: title=%q tags=%s annotator=%s", title, tags, annotator)
	}
}

// An NSFW flag the user switched off must stay off when the annotator
// emits "nsfw" again (meta/issues/110).
func TestReannotationKeepsUserRemovedNSFWOff(t *testing.T) {
	q, sqlDB := setupQueueTest(t)
	if _, err := sqlDB.Exec(`UPDATE index_jobs SET state = 'done' WHERE id = 1`); err != nil {
		t.Fatalf("mark embed job done: %v", err)
	}
	if _, err := sqlDB.Exec(`
UPDATE images
SET description = 'Old.', tags_json = '["cat"]', annotator_tags_json = '["cat","nsfw"]',
    user_tags_json = '[]', removed_tags_json = '["nsfw"]', reannotate_requested = 1
WHERE id = 1
`); err != nil {
		t.Fatalf("seed: %v", err)
	}
	if _, err := sqlDB.Exec(`INSERT INTO index_jobs(id, kind, image_id, model_id, state) VALUES (2, 'annotate_image', 1, 1, 'pending')`); err != nil {
		t.Fatalf("seed annotate job: %v", err)
	}
	q.Annotator = &fakeAnnotator{annotation: embedder.ImageAnnotation{Description: "New.", Tags: []string{"cat", "nsfw"}}}
	if processed, err := q.ProcessOne(context.Background(), "worker-1"); err != nil || !processed {
		t.Fatalf("process: processed=%v err=%v", processed, err)
	}
	var tags string
	if err := sqlDB.QueryRow(`SELECT tags_json FROM images WHERE id = 1`).Scan(&tags); err != nil {
		t.Fatal(err)
	}
	if tags != `["cat"]` {
		t.Fatalf("expected nsfw to stay removed, got %s", tags)
	}
}

// The annotator receives the library's most used tags so it can reuse them
// (meta/issues/122); the list is cached between jobs.
func TestAnnotationPassesKnownTagsToAnnotator(t *testing.T) {
	q, sqlDB := setupQueueTest(t)
	if _, err := sqlDB.Exec(`UPDATE index_jobs SET state = 'done' WHERE id = 1`); err != nil {
		t.Fatal(err)
	}
	if _, err := sqlDB.Exec(`
INSERT INTO images(id, sha256, original_name, storage_path, mime_type, width, height, tags_json) VALUES
  (11, 'k1', 'k1.jpg', 'images/k1', 'image/jpeg', 1, 1, '["cat","indoor"]'),
  (12, 'k2', 'k2.jpg', 'images/k2', 'image/jpeg', 1, 1, '["cat","outdoor"]'),
  (13, 'k3', 'k3.jpg', 'images/k3', 'image/jpeg', 1, 1, '["cat","indoor","rare"]');
INSERT INTO index_jobs(id, kind, image_id, model_id, state) VALUES (2, 'annotate_image', 1, 1, 'pending');
`); err != nil {
		t.Fatalf("seed: %v", err)
	}
	annotator := &fakeAnnotator{annotation: embedder.ImageAnnotation{Description: "Text.", Tags: []string{"cat"}}}
	q.Annotator = annotator
	if processed, err := q.ProcessOne(context.Background(), "worker-1"); err != nil || !processed {
		t.Fatalf("process: %v %v", processed, err)
	}
	if strings.Join(annotator.lastOpts.KnownTags, ",") != "cat,indoor" {
		t.Fatalf("known tags passed to annotator: %v", annotator.lastOpts.KnownTags)
	}
	// Cached: a new tag added now is not visible until the TTL passes.
	if _, err := sqlDB.Exec(`UPDATE images SET tags_json = '["zebra","cat"]' WHERE id IN (11, 12)`); err != nil {
		t.Fatal(err)
	}
	if got := q.knownTags(context.Background()); strings.Join(got, ",") != "cat,indoor" {
		t.Fatalf("expected cached vocabulary, got %v", got)
	}
	q.knownTagsAt = time.Time{}
	if got := q.knownTags(context.Background()); strings.Join(got, ",") != "cat,zebra" {
		t.Fatalf("expected refreshed vocabulary, got %v", got)
	}
}
