package worker

import (
	"context"
	"database/sql"
	"errors"
	"fmt"
	"log"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"time"

	"imgsearch/internal/annotationtext"
	"imgsearch/internal/db"
	"imgsearch/internal/embedder"
	"imgsearch/internal/jobkind"
	"imgsearch/internal/mediaops"
	"imgsearch/internal/tagutil"
	"imgsearch/internal/transcribe"
	"imgsearch/internal/vectorindex"
)

// Queue configuration is immutable while a worker is running. Live annotation
// settings belong to the synchronized resolver, not mutable Queue fields.
type Queue struct {
	DB      *sql.DB
	DataDir string
	// Cached tag vocabulary for annotation prompts; see knownTags.
	knownTagsMu     sync.Mutex
	knownTagsCached []string
	knownTagsAt     time.Time
	LeaseDuration   time.Duration
	RetryBaseDelay  time.Duration
	Embedder        embedder.ImageEmbedder
	TextEmbedder    embedder.TextEmbedder
	Annotator       embedder.ImageAnnotator
	Transcriber     transcribe.VideoTranscriber
	Index           vectorindex.VectorIndex
	// ModelID enables missing transcript job reconciliation for this runtime model.
	ModelID                   int64
	transcriptionMu           sync.Mutex
	transcriptionAvailable    bool
	transcriptionReconciledAt time.Time
}

const reannotateImageMaxSideMultiplier = 2

// ErrStaleClaim signals that a job completion, failure, or lease renewal
// targeted a job that is no longer leased by the calling worker — either
// because the lease expired and was reclaimed, or because the job was
// re-queued. Callers must treat this as a non-error: the new owner (if any)
// owns the row, and the worker's own result must not be persisted.
var ErrStaleClaim = errors.New("worker: stale job claim")

type claimedJob struct {
	ID          int64
	Kind        string
	ImageID     int64
	VideoID     int64
	ModelID     int64
	Attempts    int
	MaxAttempts int
	// LeaseOwner is the worker owner that originally claimed the job.
	// Completion, failure, and lease renewal must check the row against
	// this value to detect reclaim.
	LeaseOwner string
}

type imageTaskData struct {
	OriginalName        string
	StoragePath         string
	NeedsAnnotation     bool
	ReannotateRequested bool
	VideoID             int64
	VideoName           string
	FrameIndex          int
	VideoFrameCount     int
}

type jobHandlerResult struct {
	processed         bool
	batchProcessed    bool
	skipCompletion    bool
	annotation        *embedder.ImageAnnotation
	videoAnnotation   *embedder.VideoAnnotation
	annotationErrText string
	err               error
}

func (q *Queue) ProcessOne(ctx context.Context, owner string) (bool, error) {
	if err := q.validate(); err != nil {
		return false, err
	}
	if owner == "" {
		owner = "worker"
	}

	job, ok, err := q.claimNext(ctx, owner)
	if err != nil {
		return false, err
	}
	if !ok {
		return false, nil
	}
	processOneProcessed, _, execErr := q.executeClaimedJob(ctx, job)
	return processOneProcessed, execErr
}

func (q *Queue) claimNext(ctx context.Context, owner string) (claimedJob, bool, error) {
	available, err := q.transcriptionReady(ctx)
	if err != nil {
		return claimedJob{}, false, err
	}
	tx, err := q.beginTx(ctx)
	if err != nil {
		return claimedJob{}, false, fmt.Errorf("begin claim tx: %w", err)
	}

	kindFilter, orderBy := q.claimableKindSQL(available)

	var job claimedJob
	err = tx.QueryRowContext(ctx, fmt.Sprintf(`
SELECT id, kind, COALESCE(image_id, 0), COALESCE(video_id, 0), model_id, attempts, max_attempts
FROM index_jobs
WHERE %s
  AND (run_after IS NULL OR run_after <= datetime('now'))
  AND (
    state = 'pending'
    OR (state = 'leased' AND leased_until IS NOT NULL AND leased_until <= datetime('now'))
  )
ORDER BY %s
LIMIT 1
`, kindFilter, orderBy)).Scan(&job.ID, &job.Kind, &job.ImageID, &job.VideoID, &job.ModelID, &job.Attempts, &job.MaxAttempts)
	if err == sql.ErrNoRows {
		_ = tx.Rollback()
		return claimedJob{}, false, nil
	}
	if err != nil {
		_ = tx.Rollback()
		if isSQLiteLockError(err) {
			return claimedJob{}, false, nil
		}
		return claimedJob{}, false, fmt.Errorf("select claimable job: %w", err)
	}

	leaseSeconds := int(q.LeaseDuration.Seconds())
	if leaseSeconds <= 0 {
		leaseSeconds = 30
	}

	res, err := tx.ExecContext(ctx, `
UPDATE index_jobs
SET state = 'leased',
    attempts = attempts + 1,
    lease_owner = ?,
    leased_until = datetime('now', ?),
    updated_at = datetime('now')
WHERE id = ?
  AND (
    state = 'pending'
    OR (state = 'leased' AND leased_until IS NOT NULL AND leased_until <= datetime('now'))
  )
`, owner, fmt.Sprintf("+%d seconds", leaseSeconds), job.ID)
	if err != nil {
		_ = tx.Rollback()
		if isSQLiteLockError(err) {
			return claimedJob{}, false, nil
		}
		return claimedJob{}, false, fmt.Errorf("update claimed job: %w", err)
	}

	rows, err := res.RowsAffected()
	if err != nil {
		_ = tx.Rollback()
		return claimedJob{}, false, fmt.Errorf("rows affected claim job: %w", err)
	}
	if rows == 0 {
		_ = tx.Rollback()
		return claimedJob{}, false, nil
	}

	if err := q.commitTx(tx); err != nil {
		return claimedJob{}, false, fmt.Errorf("commit claim tx: %w", err)
	}

	job.Attempts++
	job.LeaseOwner = owner
	return job, true, nil
}

// beginTx starts a transaction, recovering from a pooled connection that is
// stuck inside an aborted SQLite transaction (see db.IsStuckTransaction).
func (q *Queue) beginTx(ctx context.Context) (*sql.Tx, error) {
	return db.BeginTxRecovering(ctx, q.DB, db.DefaultMaxIdleConns)
}

// commitTx commits a transaction. A failed COMMIT can leave the connection
// inside the transaction, so the idle connections are discarded and the next
// transaction starts on a clean connection instead of failing forever.
func (q *Queue) commitTx(tx *sql.Tx) error {
	if err := tx.Commit(); err != nil {
		log.Printf("worker: commit failed, discarding idle sqlite connections: %v", err)
		db.DiscardIdle(q.DB, db.DefaultMaxIdleConns)
		return err
	}
	return nil
}

func (q *Queue) claimBatch(ctx context.Context, owner string, limit int) ([]claimedJob, error) {
	limit = max(1, limit)
	// ProcessBatch runs annotations sequentially; only the dispatcher has parallel slots.
	return q.claimBatchWithLimits(ctx, owner, claimLimits{batchSize: limit, annotationSlots: 1})
}

type claimLimits struct {
	batchSize       int
	annotationSlots int
	// Drain before switching job kinds (especially frames before video summaries).
	activeKind string
	activeIDs  map[int64]struct{}
}

// claimBatchWithLimits separates annotation slots from embedding batch size.
// Only the dispatcher claims jobs; it never leases work to wait in a backlog.
func (q *Queue) claimBatchWithLimits(ctx context.Context, owner string, limits claimLimits) ([]claimedJob, error) {
	available, err := q.transcriptionReady(ctx)
	if err != nil {
		return nil, err
	}
	limit, annotationSlots := limits.batchSize, limits.annotationSlots
	if limit <= 0 {
		limit = 1
	}

	tx, err := q.beginTx(ctx)
	if err != nil {
		return nil, fmt.Errorf("begin claim batch tx: %w", err)
	}

	kindFilter, orderBy := q.claimableKindSQL(available)
	annotationKinds := "kind IN ('annotate_image', 'annotate_video')"
	if annotationSlots <= 0 {
		kindFilter += " AND NOT (" + annotationKinds + ")"
	}
	// Requeues/expired leases must not cause this dispatcher to run a second
	// call for a job whose old call has not returned yet.
	if len(limits.activeIDs) > 0 {
		ids := make([]string, 0, len(limits.activeIDs))
		for id := range limits.activeIDs {
			ids = append(ids, strconv.FormatInt(id, 10))
		}
		kindFilter += " AND id NOT IN (" + strings.Join(ids, ",") + ")"
	}
	queryLimit := max(limit, annotationSlots)

	rows, err := tx.QueryContext(ctx, fmt.Sprintf(`
SELECT id, kind FROM index_jobs
WHERE %s
  AND (run_after IS NULL OR run_after <= datetime('now'))
  AND (
    state = 'pending'
    OR (state = 'leased' AND leased_until IS NOT NULL AND leased_until <= datetime('now'))
  )
ORDER BY %s
LIMIT ?
`, kindFilter, orderBy), queryLimit)
	if err != nil {
		_ = tx.Rollback()
		if isSQLiteLockError(err) {
			return nil, nil
		}
		return nil, fmt.Errorf("select claimable jobs: %w", err)
	}

	type idKind struct {
		id   int64
		kind string
	}
	var candidates []idKind
	for rows.Next() {
		var ik idKind
		if err := rows.Scan(&ik.id, &ik.kind); err != nil {
			_ = rows.Close()
			_ = tx.Rollback()
			return nil, fmt.Errorf("scan claimable job: %w", err)
		}
		candidates = append(candidates, ik)
	}
	if err := rows.Err(); err != nil {
		_ = rows.Close()
		_ = tx.Rollback()
		return nil, fmt.Errorf("iterate claimable jobs: %w", err)
	}
	_ = rows.Close()

	if len(candidates) == 0 {
		_ = tx.Rollback()
		return nil, nil
	}

	chosenKind := candidates[0].kind
	if limits.activeKind != "" && chosenKind != limits.activeKind {
		_ = tx.Rollback()
		return nil, nil
	}
	switch {
	case isAnnotationKind(chosenKind):
		limit = annotationSlots
	case chosenKind == jobkind.EmbedImage:
		if _, ok := q.Embedder.(embedder.BatchImageEmbedder); !ok {
			limit = 1
		}
	default:
		limit = 1
	}
	var filtered []idKind
	for _, c := range candidates {
		if c.kind == chosenKind && len(filtered) < limit {
			filtered = append(filtered, c)
		}
	}

	leaseSeconds := int(q.LeaseDuration.Seconds())
	if leaseSeconds <= 0 {
		leaseSeconds = 30
	}

	claimedIDs := make([]int64, 0, len(filtered))
	for _, f := range filtered {
		res, err := tx.ExecContext(ctx, `
UPDATE index_jobs
SET state = 'leased',
    attempts = attempts + 1,
    lease_owner = ?,
    leased_until = datetime('now', ?),
    updated_at = datetime('now')
WHERE id = ?
  AND (
    state = 'pending'
    OR (state = 'leased' AND leased_until IS NOT NULL AND leased_until <= datetime('now'))
  )
	`, owner, fmt.Sprintf("+%d seconds", leaseSeconds), f.id)
		if err != nil {
			_ = tx.Rollback()
			if isSQLiteLockError(err) {
				return nil, nil
			}
			return nil, fmt.Errorf("update claimed batch: %w", err)
		}
		updated, err := res.RowsAffected()
		if err != nil {
			_ = tx.Rollback()
			return nil, fmt.Errorf("rows affected claim batch job: %w", err)
		}
		if updated > 0 {
			claimedIDs = append(claimedIDs, f.id)
		}
	}
	if len(claimedIDs) == 0 {
		_ = tx.Rollback()
		return nil, nil
	}

	idArgs := make([]any, 0, len(claimedIDs)+1)
	for _, id := range claimedIDs {
		idArgs = append(idArgs, id)
	}
	idArgs = append(idArgs, owner)
	ph := make([]string, len(claimedIDs))
	for i := range ph {
		ph[i] = "?"
	}

	var jobs []claimedJob
	jobRows, err := tx.QueryContext(ctx, fmt.Sprintf(`
SELECT id, kind, COALESCE(image_id, 0), COALESCE(video_id, 0), model_id, attempts, max_attempts
FROM index_jobs
WHERE id IN (%s)
  AND state = 'leased'
  AND lease_owner = ?
ORDER BY created_at ASC
`, strings.Join(ph, ",")), idArgs...)
	if err != nil {
		_ = tx.Rollback()
		return nil, fmt.Errorf("select claimed jobs: %w", err)
	}
	for jobRows.Next() {
		var j claimedJob
		if err := jobRows.Scan(&j.ID, &j.Kind, &j.ImageID, &j.VideoID, &j.ModelID, &j.Attempts, &j.MaxAttempts); err != nil {
			_ = jobRows.Close()
			_ = tx.Rollback()
			return nil, fmt.Errorf("scan claimed job: %w", err)
		}
		j.LeaseOwner = owner
		jobs = append(jobs, j)
	}
	if err := jobRows.Err(); err != nil {
		_ = jobRows.Close()
		_ = tx.Rollback()
		return nil, fmt.Errorf("iterate claimed jobs: %w", err)
	}
	_ = jobRows.Close()

	if len(jobs) == 0 {
		_ = tx.Rollback()
		return nil, nil
	}

	if err := q.commitTx(tx); err != nil {
		return nil, fmt.Errorf("commit claim batch tx: %w", err)
	}

	return jobs, nil
}

func (q *Queue) ProcessBatch(ctx context.Context, owner string, batchSize int) (int, error) {
	if err := q.validate(); err != nil {
		return 0, err
	}
	if batchSize <= 0 {
		batchSize = 1
	}
	if owner == "" {
		owner = "worker"
	}

	jobs, err := q.claimBatch(ctx, owner, batchSize)
	if err != nil {
		return 0, err
	}
	if len(jobs) == 0 {
		return 0, nil
	}

	return q.processClaimedBatch(ctx, jobs)
}

func (q *Queue) processClaimedBatch(ctx context.Context, jobs []claimedJob) (int, error) {
	if len(jobs) > 1 {
		if batcher, ok := q.Embedder.(embedder.BatchImageEmbedder); ok && allClaimedJobsAreKind(jobs, jobkind.EmbedImage) {
			return q.processEmbedJobsBatch(ctx, batcher, jobs), nil
		}
	}

	processed := 0
	for _, job := range jobs {
		if err := ctx.Err(); err != nil {
			return processed, err
		}
		if q.processJob(ctx, job) {
			processed++
		}
	}
	return processed, nil
}

func allClaimedJobsAreKind(jobs []claimedJob, kind string) bool {
	if len(jobs) == 0 {
		return false
	}
	for _, job := range jobs {
		if job.Kind != kind {
			return false
		}
	}
	return true
}

func (q *Queue) processEmbedJobsBatch(ctx context.Context, batcher embedder.BatchImageEmbedder, jobs []claimedJob) int {
	type preparedJob struct {
		job              claimedJob
		absPath          string
		task             imageTaskData
		needsAnnotations bool
	}

	prepared := make([]preparedJob, 0, len(jobs))
	for _, job := range jobs {
		log.Printf("worker claimed job id=%d kind=%s image_id=%d attempt=%d/%d", job.ID, job.Kind, job.ImageID, job.Attempts, job.MaxAttempts)

		imageTask, err := q.loadImageTaskData(ctx, job.ImageID)
		if err != nil {
			_ = q.failOrRetry(ctx, job, err)
			continue
		}

		absPath := filepath.Join(q.DataDir, filepath.FromSlash(imageTask.StoragePath))
		if _, err := os.Stat(absPath); err != nil {
			_ = q.failOrRetry(ctx, job, fmt.Errorf("stat image file: %w", err))
			continue
		}

		prepared = append(prepared, preparedJob{
			job:              job,
			absPath:          absPath,
			task:             imageTask,
			needsAnnotations: imageTask.NeedsAnnotation,
		})
		log.Printf("%s", formatImageProgress("embedding", job.ImageID, imageTask))
	}

	if len(prepared) == 0 {
		return 0
	}

	paths := make([]string, len(prepared))
	for i, item := range prepared {
		paths[i] = item.absPath
	}

	leasedJobs := make([]claimedJob, len(prepared))
	for i, item := range prepared {
		leasedJobs[i] = item.job
	}
	ctx, stopRenewingLeases := q.startLeaseRenewer(ctx, leasedJobs...)
	defer stopRenewingLeases()

	batchStartedAt := time.Now()
	vecs, err := batcher.EmbedImages(ctx, paths)
	batchDuration := time.Since(batchStartedAt)
	if err != nil {
		for _, item := range prepared {
			_ = q.failOrRetry(ctx, item.job, err)
		}
		return 0
	}
	if len(vecs) != len(prepared) {
		err := fmt.Errorf("batch embedding count mismatch: got %d want %d", len(vecs), len(prepared))
		for _, item := range prepared {
			_ = q.failOrRetry(ctx, item.job, err)
		}
		return 0
	}

	avgEmbedDuration := batchDuration / time.Duration(len(prepared))
	processed := 0
	for i, item := range prepared {
		if len(vecs[i]) == 0 {
			_ = q.failOrRetry(ctx, item.job, fmt.Errorf("empty embedding vector"))
			continue
		}

		if err := q.Index.Upsert(ctx, item.job.ImageID, item.job.ModelID, vecs[i]); err != nil {
			_ = q.failOrRetry(ctx, item.job, err)
			continue
		}
		if err := q.completeJob(ctx, item.job, nil); err != nil {
			_ = q.failOrRetry(ctx, item.job, err)
			continue
		}

		_ = avgEmbedDuration
		_ = item.needsAnnotations
		log.Printf(
			"worker completed job id=%d kind=%s image_id=%d video_id=%d total=%s",
			item.job.ID,
			item.job.Kind,
			item.job.ImageID,
			item.task.VideoID,
			batchDuration.Round(time.Millisecond),
		)
		processed++
	}

	return processed
}

func (q *Queue) processJob(ctx context.Context, job claimedJob) bool {
	_, batchProcessed, _ := q.executeClaimedJob(ctx, job)
	return batchProcessed
}

func (q *Queue) executeClaimedJob(ctx context.Context, job claimedJob) (bool, bool, error) {
	log.Printf("worker claimed job id=%d kind=%s image_id=%d attempt=%d/%d", job.ID, job.Kind, job.ImageID, job.Attempts, job.MaxAttempts)
	ctx, stopRenewingLease := q.startLeaseRenewer(ctx, job)
	defer stopRenewingLease()
	jobStartedAt := time.Now()
	var completeDuration time.Duration
	var stageStartedAt time.Time
	var err error

	imageTask := imageTaskData{}
	absPath := ""
	if job.Kind != jobkind.TranscribeVideo && job.Kind != jobkind.AnnotateVideo {
		stageStartedAt := time.Now()
		imageTask, err = q.loadImageTaskData(ctx, job.ImageID)
		_ = time.Since(stageStartedAt)
		if err != nil {
			_ = q.failOrRetry(ctx, job, err)
			return true, false, err
		}

		absPath = filepath.Join(q.DataDir, filepath.FromSlash(imageTask.StoragePath))
		stageStartedAt = time.Now()
		if _, err := os.Stat(absPath); err != nil {
			_ = time.Since(stageStartedAt)
			_ = q.failOrRetry(ctx, job, fmt.Errorf("stat image file: %w", err))
			return true, false, err
		}
		_ = time.Since(stageStartedAt)
	}

	result := jobHandlerResult{}
	switch job.Kind {
	case jobkind.EmbedImage:
		result = q.handleEmbedImageJob(ctx, job, absPath, imageTask)
	case jobkind.AnnotateImage:
		result = q.handleAnnotateImageJob(ctx, job, absPath, imageTask)
	case jobkind.AnnotateVideo:
		result = q.handleAnnotateVideoJob(ctx, job)
	case jobkind.TranscribeVideo:
		result = q.handleTranscribeVideoJob(ctx, job)
	default:
		err := fmt.Errorf("unsupported job kind %q", job.Kind)
		_ = q.failOrRetry(ctx, job, err)
		return true, false, err
	}
	if result.err != nil || !result.processed || result.skipCompletion {
		return result.processed, result.batchProcessed, result.err
	}

	if job.Kind == jobkind.AnnotateVideo {
		stageStartedAt = time.Now()
		if err := q.completeVideoAnnotationJob(ctx, job, result.videoAnnotation); err != nil {
			completeDuration = time.Since(stageStartedAt)
			if !errors.Is(err, ErrStaleClaim) {
				_ = q.failOrRetry(ctx, job, err)
			}
			return true, false, err
		}
		completeDuration = time.Since(stageStartedAt)
	} else if job.Kind != jobkind.TranscribeVideo {
		stageStartedAt = time.Now()
		if err := q.completeJob(ctx, job, result.annotation); err != nil {
			completeDuration = time.Since(stageStartedAt)
			if !errors.Is(err, ErrStaleClaim) {
				_ = q.failOrRetry(ctx, job, err)
			}
			return true, false, err
		}
		completeDuration = time.Since(stageStartedAt)
	}

	_ = completeDuration

	if result.annotationErrText != "" {
		log.Printf(
			"worker completed job id=%d kind=%s image_id=%d video_id=%d total=%s annotation_error=%q",
			job.ID,
			job.Kind,
			job.ImageID,
			job.VideoID,
			time.Since(jobStartedAt).Round(time.Millisecond),
			result.annotationErrText,
		)
	} else {
		log.Printf(
			"worker completed job id=%d kind=%s image_id=%d video_id=%d total=%s",
			job.ID,
			job.Kind,
			job.ImageID,
			job.VideoID,
			time.Since(jobStartedAt).Round(time.Millisecond),
		)
	}

	return true, true, nil
}

func (q *Queue) handleEmbedImageJob(ctx context.Context, job claimedJob, absPath string, imageTask imageTaskData) jobHandlerResult {
	log.Printf("%s", formatImageProgress("embedding", job.ImageID, imageTask))
	vec, err := q.Embedder.EmbedImage(ctx, absPath)
	if err != nil {
		_ = q.failOrRetry(ctx, job, err)
		return jobHandlerResult{processed: true, skipCompletion: true}
	}
	if len(vec) == 0 {
		_ = q.failOrRetry(ctx, job, fmt.Errorf("empty embedding vector"))
		return jobHandlerResult{processed: true, skipCompletion: true}
	}
	if err := q.Index.Upsert(ctx, job.ImageID, job.ModelID, vec); err != nil {
		_ = q.failOrRetry(ctx, job, err)
		return jobHandlerResult{processed: true, skipCompletion: true, err: err}
	}
	return jobHandlerResult{processed: true, batchProcessed: true}
}

func (q *Queue) handleAnnotateImageJob(ctx context.Context, job claimedJob, absPath string, imageTask imageTaskData) jobHandlerResult {
	if !imageTask.NeedsAnnotation {
		return jobHandlerResult{processed: true, batchProcessed: true}
	}
	if q.Annotator == nil {
		return jobHandlerResult{}
	}
	log.Printf("%s", formatImageProgress("annotating", job.ImageID, imageTask))
	generated, err := q.annotateImage(ctx, absPath, imageTask.OriginalName, imageTask.ReannotateRequested)
	if err != nil {
		_ = q.failOrRetry(ctx, job, err)
		return jobHandlerResult{processed: true, skipCompletion: true, annotationErrText: err.Error()}
	}
	return jobHandlerResult{processed: true, batchProcessed: true, annotation: &generated}
}

func (q *Queue) handleAnnotateVideoJob(ctx context.Context, job claimedJob) jobHandlerResult {
	videoAnnotator, ok := q.Annotator.(embedder.VideoAnnotator)
	if q.Annotator == nil || !ok {
		return jobHandlerResult{}
	}
	// Acquire before loading evidence: preparation and the final call must use
	// the same backend/mode even if settings change partway through a video.
	annotator := q.Annotator
	if acquirer, ok := annotator.(embedder.VideoAnnotatorAcquirer); ok {
		pinned, release, err := acquirer.AcquireVideoAnnotator(ctx)
		if err != nil {
			_ = q.failOrRetry(ctx, job, err)
			return jobHandlerResult{processed: true, skipCompletion: true, err: err}
		}
		defer release()
		annotator, videoAnnotator = pinned, pinned
	}
	direct := false
	if mode, ok := annotator.(embedder.VideoInputMode); ok {
		direct = mode.VideoMode() == "direct_frames"
	}
	videoInput, needsVideoAnnotations, err := q.loadVideoAnnotationTaskData(ctx, job.VideoID, annotator, direct)
	if err != nil {
		_ = q.failOrRetry(ctx, job, err)
		return jobHandlerResult{processed: true, skipCompletion: true, err: err}
	}
	if !needsVideoAnnotations {
		return jobHandlerResult{processed: true, batchProcessed: true}
	}
	log.Printf("worker summarizing video id=%d file=%q using %d sampled frames", job.VideoID, strings.TrimSpace(videoInput.OriginalName), len(videoInput.Frames))
	generated, err := videoAnnotator.AnnotateVideo(ctx, videoInput)
	if err != nil {
		_ = q.failOrRetry(ctx, job, err)
		return jobHandlerResult{processed: true, skipCompletion: true, annotationErrText: err.Error()}
	}
	return jobHandlerResult{processed: true, batchProcessed: true, videoAnnotation: &generated}
}

func (q *Queue) handleTranscribeVideoJob(ctx context.Context, job claimedJob) jobHandlerResult {
	// Transcript jobs complete through completeVideoTranscriptJob because completion also stores transcript text and embeddings.
	if q.Transcriber == nil {
		err := fmt.Errorf("video transcriber is unavailable")
		_ = q.failOrRetry(ctx, job, err)
		return jobHandlerResult{processed: true, skipCompletion: true, err: err}
	}
	if q.TextEmbedder == nil {
		err := fmt.Errorf("text embedder is unavailable")
		_ = q.failOrRetry(ctx, job, err)
		return jobHandlerResult{processed: true, skipCompletion: true, err: err}
	}
	videoID, videoOriginalName, videoStoragePath, err := q.loadVideoTaskData(ctx, job.VideoID)
	if err != nil {
		_ = q.failOrRetry(ctx, job, err)
		return jobHandlerResult{processed: true, skipCompletion: true, err: err}
	}
	videoAbsPath := filepath.Join(q.DataDir, filepath.FromSlash(videoStoragePath))
	log.Printf("worker transcribing video id=%d file=%q path=%s", videoID, videoOriginalName, videoStoragePath)
	if _, err := os.Stat(videoAbsPath); err != nil {
		_ = q.failOrRetry(ctx, job, fmt.Errorf("stat video file: %w", err))
		return jobHandlerResult{processed: true, skipCompletion: true, err: err}
	}

	transcript, err := q.Transcriber.TranscribeVideo(ctx, videoAbsPath)
	if err != nil {
		if isNoAudioTranscriptError(err) {
			if err := q.completeVideoTranscriptJob(ctx, job, videoID, transcribe.Transcript{Text: ""}, nil); err != nil {
				_ = q.failOrRetry(ctx, job, err)
				return jobHandlerResult{processed: true, skipCompletion: true, err: err}
			}
			return jobHandlerResult{processed: true, batchProcessed: true}
		}
		_ = q.failOrRetry(ctx, job, err)
		return jobHandlerResult{processed: true, skipCompletion: true}
	}
	transcript.Text = strings.TrimSpace(transcript.Text)
	if transcript.Text == "" {
		if err := q.completeVideoTranscriptJob(ctx, job, videoID, transcript, nil); err != nil {
			_ = q.failOrRetry(ctx, job, err)
			return jobHandlerResult{processed: true, skipCompletion: true, err: err}
		}
		return jobHandlerResult{processed: true, batchProcessed: true}
	}

	vec, err := q.TextEmbedder.EmbedText(ctx, transcript.Text)
	if err != nil {
		_ = q.failOrRetry(ctx, job, err)
		return jobHandlerResult{processed: true, skipCompletion: true}
	}
	if len(vec) == 0 {
		_ = q.failOrRetry(ctx, job, fmt.Errorf("empty transcript embedding vector"))
		return jobHandlerResult{processed: true, skipCompletion: true}
	}
	if err := q.completeVideoTranscriptJob(ctx, job, videoID, transcript, vec); err != nil {
		_ = q.failOrRetry(ctx, job, err)
		return jobHandlerResult{processed: true, skipCompletion: true, err: err}
	}
	return jobHandlerResult{processed: true, batchProcessed: true}
}

// Known-tag vocabulary passed to the annotator (meta/issues/122): the most
// used tags, refreshed at most every knownTagsTTL so it is not recomputed
// per job. Tags seen fewer than knownTagsMinCount times are left out.
const (
	knownTagsLimit    = 150
	knownTagsMinCount = 2
	knownTagsTTL      = 5 * time.Minute
)

func (q *Queue) knownTags(ctx context.Context) []string {
	q.knownTagsMu.Lock()
	defer q.knownTagsMu.Unlock()
	if q.knownTagsCached != nil && time.Since(q.knownTagsAt) < knownTagsTTL {
		return q.knownTagsCached
	}
	tags, err := db.TopTags(ctx, q.DB, knownTagsLimit, knownTagsMinCount)
	if err != nil {
		log.Printf("worker known tags lookup failed: %v", err)
		return q.knownTagsCached
	}
	if tags == nil {
		tags = []string{}
	}
	q.knownTagsCached = tags
	q.knownTagsAt = time.Now()
	return tags
}

func (q *Queue) annotateImage(ctx context.Context, imagePath string, originalName string, reannotateRequested bool) (embedder.ImageAnnotation, error) {
	opts := embedder.ImageAnnotationOptions{OriginalName: originalName, KnownTags: q.knownTags(ctx)}
	if reannotateRequested {
		opts.ImageMaxSideMultiplier = reannotateImageMaxSideMultiplier
	}
	if annotatorWithOptions, ok := q.Annotator.(embedder.ImageAnnotatorWithOptions); ok {
		return annotatorWithOptions.AnnotateImageWithOptions(ctx, imagePath, opts)
	}
	return q.Annotator.AnnotateImage(ctx, imagePath)
}

func (q *Queue) annotateVideoFrame(ctx context.Context, annotator embedder.ImageAnnotator, imagePath string, originalName string, reannotateRequested bool) (embedder.ImageAnnotation, error) {
	opts := embedder.ImageAnnotationOptions{OriginalName: originalName, KnownTags: q.knownTags(ctx)}
	if reannotateRequested {
		opts.ImageMaxSideMultiplier = reannotateImageMaxSideMultiplier
	}
	if frameAnnotator, ok := annotator.(embedder.VideoFrameAnnotator); ok {
		return frameAnnotator.AnnotateVideoFrame(ctx, imagePath, opts)
	}
	if withOptions, ok := annotator.(embedder.ImageAnnotatorWithOptions); ok {
		return withOptions.AnnotateImageWithOptions(ctx, imagePath, opts)
	}
	return annotator.AnnotateImage(ctx, imagePath)
}

func formatImageProgress(action string, imageID int64, task imageTaskData) string {
	action = strings.TrimSpace(action)
	if action == "" {
		action = "processing"
	}
	if task.VideoID > 0 && task.FrameIndex >= 0 && task.VideoFrameCount > 0 {
		return fmt.Sprintf("worker %s image %d/%d of video id=%d file=%q (image_id=%d)", action, task.FrameIndex+1, task.VideoFrameCount, task.VideoID, strings.TrimSpace(task.VideoName), imageID)
	}
	name := strings.TrimSpace(task.OriginalName)
	if name != "" {
		return fmt.Sprintf("worker %s image id=%d file=%q", action, imageID, name)
	}
	return fmt.Sprintf("worker %s image id=%d", action, imageID)
}

func (q *Queue) loadImageTaskData(ctx context.Context, imageID int64) (imageTaskData, error) {
	var task imageTaskData
	var needsAnnotation int
	var reannotateRequested int
	if err := q.DB.QueryRowContext(ctx, `
SELECT i.original_name,
  i.storage_path,
  CASE
    WHEN trim(COALESCE(i.description, '')) = ''
      OR COALESCE(i.tags_json, '') = ''
      OR COALESCE(i.tags_json, '[]') = '[]'
      OR COALESCE(i.reannotate_requested, 0) = 1
    THEN 1 ELSE 0
  END,
  COALESCE(i.reannotate_requested, 0),
  COALESCE(vf.video_id, 0),
  COALESCE(v.original_name, ''),
  COALESCE(vf.frame_index, -1),
  COALESCE(v.frame_count, 0)
FROM images i
LEFT JOIN video_frames vf ON vf.image_id = i.id
LEFT JOIN videos v ON v.id = vf.video_id
WHERE i.id = ?
`, imageID).Scan(
		&task.OriginalName,
		&task.StoragePath,
		&needsAnnotation,
		&reannotateRequested,
		&task.VideoID,
		&task.VideoName,
		&task.FrameIndex,
		&task.VideoFrameCount,
	); err != nil {
		return imageTaskData{}, fmt.Errorf("load image task data: %w", err)
	}
	task.NeedsAnnotation = needsAnnotation == 1
	task.ReannotateRequested = reannotateRequested == 1
	return task, nil
}

func (q *Queue) loadVideoTaskData(ctx context.Context, videoID int64) (int64, string, string, error) {
	var originalName string
	var storagePath string
	if err := q.DB.QueryRowContext(ctx, `
SELECT id, original_name, storage_path
FROM videos
WHERE id = ?
`, videoID).Scan(&videoID, &originalName, &storagePath); err != nil {
		return 0, "", "", fmt.Errorf("load video task data: %w", err)
	}
	return videoID, originalName, storagePath, nil
}

func (q *Queue) loadVideoAnnotationTaskData(ctx context.Context, videoID int64, annotator embedder.ImageAnnotator, direct bool) (embedder.VideoAnnotationInput, bool, error) {
	if videoID <= 0 {
		return embedder.VideoAnnotationInput{}, false, fmt.Errorf("invalid video id")
	}

	var input embedder.VideoAnnotationInput
	var existingDescription string
	var existingTagsJSON string
	var reannotateRequested int
	if err := q.DB.QueryRowContext(ctx, `
SELECT original_name,
       duration_ms,
       COALESCE(transcript_text, ''),
       COALESCE(description, ''),
       COALESCE(tags_json, '[]'),
       COALESCE(reannotate_requested, 0)
FROM videos
WHERE id = ?
`, videoID).Scan(&input.OriginalName, &input.DurationMS, &input.TranscriptText, &existingDescription, &existingTagsJSON, &reannotateRequested); err != nil {
		return embedder.VideoAnnotationInput{}, false, fmt.Errorf("load video annotation task data: %w", err)
	}
	if reannotateRequested == 1 {
		input.ImageMaxSideMultiplier = reannotateImageMaxSideMultiplier
	}
	input.KnownTags = q.knownTags(ctx)

	existingTags, err := tagutil.DecodeJSON(existingTagsJSON)
	if err != nil {
		return embedder.VideoAnnotationInput{}, false, fmt.Errorf("decode existing video %d tags: %w", videoID, err)
	}
	needsVideoAnnotations := annotationMissing(existingDescription, existingTags) || reannotateRequested == 1
	type frameRow struct {
		imageID      int64
		originalName string
		storagePath  string
		frameIndex   int
		timestampMS  int64
		description  string
		tags         []string
		absolutePath string
	}
	type frameEvidence struct {
		description string
		tags        []string
	}
	frameRows := make([]frameRow, 0, 12)

	rows, err := q.DB.QueryContext(ctx, `
SELECT i.id,
       i.original_name,
       i.storage_path,
       vf.frame_index,
       vf.timestamp_ms,
       COALESCE(i.description, ''),
       COALESCE(i.tags_json, '[]')
FROM video_frames vf
JOIN images i ON i.id = vf.image_id
WHERE vf.video_id = ?
ORDER BY vf.timestamp_ms ASC, vf.frame_index ASC
`, videoID)
	if err != nil {
		return embedder.VideoAnnotationInput{}, false, fmt.Errorf("query video frames for annotation %d: %w", videoID, err)
	}
	defer func() { _ = rows.Close() }()

	input.Frames = make([]embedder.VideoFrameAnnotation, 0, 12)
	firstFrame := true
	for rows.Next() {
		var row frameRow
		var frameTagsJSON string
		if err := rows.Scan(&row.imageID, &row.originalName, &row.storagePath, &row.frameIndex, &row.timestampMS, &row.description, &frameTagsJSON); err != nil {
			return embedder.VideoAnnotationInput{}, false, fmt.Errorf("scan video frame for annotation %d: %w", videoID, err)
		}
		frameTags, err := tagutil.DecodeJSON(frameTagsJSON)
		if err != nil {
			return embedder.VideoAnnotationInput{}, false, fmt.Errorf("decode frame tags for image %d: %w", row.imageID, err)
		}
		row.tags = frameTags
		row.absolutePath = filepath.Join(q.DataDir, filepath.FromSlash(row.storagePath))
		frameRows = append(frameRows, row)
	}
	if err := rows.Err(); err != nil {
		return embedder.VideoAnnotationInput{}, false, fmt.Errorf("iterate video frames for annotation %d: %w", videoID, err)
	}

	frameEvidenceByImageID := make(map[int64]frameEvidence, len(frameRows))
	for i, row := range frameRows {
		if firstFrame {
			input.RepresentativeFramePath = row.absolutePath
			firstFrame = false
		}

		frameDescription := strings.TrimSpace(row.description)
		frameTags := row.tags
		if cached, ok := frameEvidenceByImageID[row.imageID]; ok {
			frameDescription = cached.description
			frameTags = cached.tags
		} else if !direct && needsVideoAnnotations && annotationMissing(frameDescription, frameTags) {
			log.Printf("worker annotating image %d/%d of video id=%d file=%q (image_id=%d)", i+1, len(frameRows), videoID, strings.TrimSpace(input.OriginalName), row.imageID)
			generated, err := q.annotateVideoFrame(ctx, annotator, row.absolutePath, row.originalName, input.ImageMaxSideMultiplier > 1)
			if err != nil {
				return embedder.VideoAnnotationInput{}, false, fmt.Errorf("annotate frame image %d for video %d: %w", row.imageID, videoID, err)
			}
			frameDescription = strings.TrimSpace(generated.Description)
			frameTags = generated.Tags
			if err := q.storeImageAnnotation(ctx, row.imageID, generated); err != nil {
				return embedder.VideoAnnotationInput{}, false, fmt.Errorf("store frame annotation image %d: %w", row.imageID, err)
			}
		}
		if !annotationMissing(frameDescription, frameTags) {
			frameEvidenceByImageID[row.imageID] = frameEvidence{description: frameDescription, tags: append([]string(nil), frameTags...)}
		}

		input.Frames = append(input.Frames, embedder.VideoFrameAnnotation{
			Path:        row.absolutePath,
			FrameIndex:  row.frameIndex,
			TimestampMS: row.timestampMS,
			Description: frameDescription,
			Tags:        frameTags,
		})
	}
	if len(input.Frames) == 0 {
		return embedder.VideoAnnotationInput{}, false, fmt.Errorf("video %d has no sampled frames", videoID)
	}
	return input, needsVideoAnnotations, nil
}

func annotationMissing(description string, tags []string) bool {
	return strings.TrimSpace(description) == "" || len(tags) == 0
}

func (q *Queue) storeImageAnnotation(ctx context.Context, imageID int64, annotation embedder.ImageAnnotation) error {
	tx, err := q.beginTx(ctx)
	if err != nil {
		return fmt.Errorf("begin store annotation tx: %w", err)
	}
	text := annotationtext.Build(annotation.Title, annotation.Summary, annotation.Description)
	if _, err := tx.ExecContext(ctx, `
UPDATE images
SET `+mediaops.AnnotatorTitleSQL+`, summary = ?, description = ?, annotation_updated_at = datetime('now')
WHERE id = ?
`, text.Title, text.Summary, text.FullDescription, imageID); err != nil {
		_ = tx.Rollback()
		return fmt.Errorf("update image annotations: %w", err)
	}
	if _, err := mediaops.ApplyAnnotatorTags(ctx, tx, mediaops.TableImages, imageID, annotation.Tags); err != nil {
		_ = tx.Rollback()
		return fmt.Errorf("update image tags: %w", err)
	}
	if err := q.commitTx(tx); err != nil {
		return fmt.Errorf("commit store annotation tx: %w", err)
	}
	return nil
}

// markJobDoneTx marks a leased index job as done inside the provided transaction.
// The WHERE clause pins state + lease_owner + leased_until so a worker whose
// lease expired and was reclaimed cannot overwrite the new owner's row; the
// zero-rows case is reported as ErrStaleClaim so the caller can roll back any
// metadata writes done earlier in the same transaction.
// Callers are responsible for rolling back tx if this returns an error.
func markJobDoneTx(ctx context.Context, tx *sql.Tx, jobID int64, owner string) error {
	res, err := tx.ExecContext(ctx, `
UPDATE index_jobs
SET state = 'done', leased_until = NULL, lease_owner = NULL, last_error = NULL, updated_at = datetime('now')
WHERE id = ?
  AND state = 'leased'
  AND lease_owner = ?
  AND leased_until > datetime('now')
`, jobID, owner)
	if err != nil {
		return err
	}
	rows, err := res.RowsAffected()
	if err != nil {
		return fmt.Errorf("rows affected mark done: %w", err)
	}
	if rows == 0 {
		return ErrStaleClaim
	}
	return nil
}

func (q *Queue) completeJob(ctx context.Context, job claimedJob, annotation *embedder.ImageAnnotation) error {
	tx, err := q.beginTx(ctx)
	if err != nil {
		return fmt.Errorf("begin complete tx: %w", err)
	}

	if annotation != nil {
		text := annotationtext.Build(annotation.Title, annotation.Summary, annotation.Description)
		clearRequest := ""
		if job.Kind == jobkind.AnnotateImage {
			clearRequest = ", reannotate_requested = 0"
		}
		if _, err := tx.ExecContext(ctx, `
UPDATE images
SET `+mediaops.AnnotatorTitleSQL+`, summary = ?, description = ?, annotation_updated_at = datetime('now')`+clearRequest+`
WHERE id = ?
`, text.Title, text.Summary, text.FullDescription, job.ImageID); err != nil {
			_ = tx.Rollback()
			return fmt.Errorf("update image annotations: %w", err)
		}
		if _, err := mediaops.ApplyAnnotatorTags(ctx, tx, mediaops.TableImages, job.ImageID, annotation.Tags); err != nil {
			_ = tx.Rollback()
			return fmt.Errorf("update image tags: %w", err)
		}
	}

	if annotation == nil && job.Kind == jobkind.AnnotateImage {
		if _, err := tx.ExecContext(ctx, `
UPDATE images
SET reannotate_requested = 0
WHERE id = ?
`, job.ImageID); err != nil {
			_ = tx.Rollback()
			return fmt.Errorf("clear image reannotate request: %w", err)
		}
	}

	if err := markJobDoneTx(ctx, tx, job.ID, job.LeaseOwner); err != nil {
		_ = tx.Rollback()
		return fmt.Errorf("mark job done: %w", err)
	}

	if err := q.commitTx(tx); err != nil {
		return fmt.Errorf("commit complete tx: %w", err)
	}

	return nil
}

func (q *Queue) completeVideoAnnotationJob(ctx context.Context, job claimedJob, annotation *embedder.VideoAnnotation) error {
	tx, err := q.beginTx(ctx)
	if err != nil {
		return fmt.Errorf("begin complete video annotation tx: %w", err)
	}

	if annotation != nil {
		text := annotationtext.Build(annotation.Title, annotation.Summary, annotation.Description)
		if _, err := tx.ExecContext(ctx, `
UPDATE videos
SET `+mediaops.AnnotatorTitleSQL+`,
    summary = ?,
    description = ?,
    annotation_updated_at = datetime('now'),
    reannotate_requested = 0
WHERE id = ?
`, text.Title, text.Summary, text.FullDescription, job.VideoID); err != nil {
			_ = tx.Rollback()
			return fmt.Errorf("update video annotations: %w", err)
		}
		if _, err := mediaops.ApplyAnnotatorTags(ctx, tx, mediaops.TableVideos, job.VideoID, annotation.Tags); err != nil {
			_ = tx.Rollback()
			return fmt.Errorf("update video tags: %w", err)
		}
	} else {
		if _, err := tx.ExecContext(ctx, `
UPDATE videos
SET reannotate_requested = 0
WHERE id = ?
`, job.VideoID); err != nil {
			_ = tx.Rollback()
			return fmt.Errorf("clear video reannotate request: %w", err)
		}
	}

	if err := markJobDoneTx(ctx, tx, job.ID, job.LeaseOwner); err != nil {
		_ = tx.Rollback()
		return fmt.Errorf("mark video annotation job done: %w", err)
	}

	if err := q.commitTx(tx); err != nil {
		return fmt.Errorf("commit complete video annotation tx: %w", err)
	}
	return nil
}

func (q *Queue) completeVideoTranscriptJob(ctx context.Context, job claimedJob, videoID int64, transcript transcribe.Transcript, vec []float32) error {
	tx, err := q.beginTx(ctx)
	if err != nil {
		return fmt.Errorf("begin complete video transcript tx: %w", err)
	}

	transcriptText := strings.TrimSpace(transcript.Text)

	if _, err := tx.ExecContext(ctx, `
UPDATE videos
SET transcript_text = ?, transcript_updated_at = datetime('now')
WHERE id = ?
`, transcriptText, videoID); err != nil {
		_ = tx.Rollback()
		return fmt.Errorf("update video transcript: %w", err)
	}
	if len(vec) == 0 {
		if _, err := tx.ExecContext(ctx, `
DELETE FROM video_transcript_embeddings
WHERE video_id = ?
  AND model_id = ?
`, videoID, job.ModelID); err != nil {
			_ = tx.Rollback()
			return fmt.Errorf("delete empty video transcript embedding: %w", err)
		}
	} else if _, err := tx.ExecContext(ctx, `
INSERT INTO video_transcript_embeddings(video_id, model_id, dim, vector_blob)
VALUES (?, ?, ?, ?)
ON CONFLICT(video_id, model_id)
DO UPDATE SET dim = excluded.dim, vector_blob = excluded.vector_blob, updated_at = datetime('now')
`, videoID, job.ModelID, len(vec), vectorindex.FloatsToBlob(vec)); err != nil {
		_ = tx.Rollback()
		return fmt.Errorf("upsert video transcript embedding: %w", err)
	}
	if err := markJobDoneTx(ctx, tx, job.ID, job.LeaseOwner); err != nil {
		_ = tx.Rollback()
		return fmt.Errorf("mark transcript job done: %w", err)
	}
	if err := q.commitTx(tx); err != nil {
		return fmt.Errorf("commit complete video transcript tx: %w", err)
	}
	return nil
}

func isNoAudioTranscriptError(err error) bool {
	if err == nil {
		return false
	}
	if errors.Is(err, transcribe.ErrNoAudio) {
		return true
	}
	msg := strings.ToLower(err.Error())
	return strings.Contains(msg, "no audio") ||
		strings.Contains(msg, "does not contain any stream") ||
		strings.Contains(msg, "matches no streams") ||
		strings.Contains(msg, "no audio samples")
}

func (q *Queue) failOrRetry(ctx context.Context, job claimedJob, procErr error) error {
	if job.Kind == jobkind.TranscribeVideo && errors.Is(procErr, transcribe.ErrUnavailable) {
		res, err := q.DB.ExecContext(ctx, `UPDATE index_jobs
SET state='pending', attempts=MAX(0, attempts-1), run_after=NULL,
    leased_until=NULL, lease_owner=NULL, updated_at=datetime('now')
WHERE id=? AND state='leased' AND lease_owner=? AND leased_until > datetime('now')`, job.ID, job.LeaseOwner)
		if err != nil {
			return fmt.Errorf("release unavailable job: %w", err)
		}
		rows, err := res.RowsAffected()
		if err != nil {
			return err
		}
		if rows == 0 {
			return ErrStaleClaim
		}
		return nil
	}

	nextState := "pending"
	if job.Attempts >= job.MaxAttempts {
		nextState = "failed"
	}

	runAfter := sql.NullString{}
	if nextState == "pending" && q.RetryBaseDelay > 0 {
		delay := q.RetryBaseDelay
		if job.Attempts > 1 {
			mul := 1 << (job.Attempts - 1)
			delay = delay * time.Duration(mul)
		}
		maxDelay := 5 * time.Minute
		if delay > maxDelay {
			delay = maxDelay
		}
		runAfter = sql.NullString{String: fmt.Sprintf("+%d seconds", int(delay.Seconds())), Valid: true}
	}

	res, err := q.DB.ExecContext(ctx, `
UPDATE index_jobs
SET state = ?,
    run_after = CASE WHEN ? <> '' THEN datetime('now', ?) ELSE NULL END,
    leased_until = NULL,
    lease_owner = NULL,
    last_error = ?,
    updated_at = datetime('now')
WHERE id = ?
  AND state = 'leased'
  AND lease_owner = ?
  AND leased_until > datetime('now')
`, nextState, runAfter.String, runAfter.String, procErr.Error(), job.ID, job.LeaseOwner)
	if err != nil {
		return fmt.Errorf("update failed job: %w", err)
	}
	rows, err := res.RowsAffected()
	if err != nil {
		return fmt.Errorf("rows affected fail job: %w", err)
	}
	if rows == 0 {
		// The lease was reclaimed by another owner; their retry/fail
		// will take effect, so do not double-process here.
		return ErrStaleClaim
	}
	log.Printf("worker job id=%d image_id=%d state=%s err=%v", job.ID, job.ImageID, nextState, procErr)
	return nil
}
func isSQLiteLockError(err error) bool {
	if err == nil {
		return false
	}
	msg := strings.ToLower(err.Error())
	return strings.Contains(msg, "database is locked") || strings.Contains(msg, "database is busy")
}

// RenewLease extends leased_until for a job that is still leased by owner.
// Long-running annotation / transcription work that risks exceeding the
// default lease can call this periodically (e.g. halfway through the lease)
// to keep the row claimed; if the lease was already reclaimed the call
// returns ErrStaleClaim so the worker can stop cleanly.
func (q *Queue) RenewLease(ctx context.Context, jobID int64, owner string, extension time.Duration) error {
	if extension <= 0 {
		extension = q.LeaseDuration
	}
	if extension <= 0 {
		extension = 30 * time.Second
	}
	seconds := int(extension.Seconds())
	if seconds <= 0 {
		seconds = 1
	}
	res, err := q.DB.ExecContext(ctx, `
UPDATE index_jobs
SET leased_until = datetime('now', ?),
    updated_at = datetime('now')
WHERE id = ?
  AND state = 'leased'
  AND lease_owner = ?
  AND leased_until > datetime('now')
`, fmt.Sprintf("+%d seconds", seconds), jobID, owner)
	if err != nil {
		return fmt.Errorf("renew lease: %w", err)
	}
	rows, err := res.RowsAffected()
	if err != nil {
		return fmt.Errorf("rows affected renew lease: %w", err)
	}
	if rows == 0 {
		return ErrStaleClaim
	}
	return nil
}

// startLeaseRenewer keeps the leases of the given jobs alive on a ticker
// until the returned stop function is called. If any renewal fails the
// returned context is cancelled so in-flight work for those jobs stops.
func (q *Queue) startLeaseRenewer(ctx context.Context, jobs ...claimedJob) (context.Context, func()) {
	renewable := jobs[:0:0]
	for _, job := range jobs {
		if job.ID > 0 && job.LeaseOwner != "" {
			renewable = append(renewable, job)
		}
	}
	if len(renewable) == 0 {
		return ctx, func() {}
	}
	extension := q.LeaseDuration
	if extension <= 0 {
		extension = 30 * time.Second
	}
	interval := extension / 3
	if interval <= 0 {
		interval = time.Second
	}
	if interval > 10*time.Second {
		interval = 10 * time.Second
	}

	jobCtx, cancel := context.WithCancel(ctx)
	done := make(chan struct{})
	stopped := make(chan struct{})
	go func() {
		defer close(stopped)
		ticker := time.NewTicker(interval)
		defer ticker.Stop()
		for {
			select {
			case <-done:
				return
			case <-jobCtx.Done():
				return
			case <-ticker.C:
				for _, job := range renewable {
					if err := q.RenewLease(jobCtx, job.ID, job.LeaseOwner, extension); err != nil {
						if jobCtx.Err() != nil {
							return
						}
						log.Printf("worker lease renewal failed job id=%d kind=%s owner=%s err=%v", job.ID, job.Kind, job.LeaseOwner, err)
						cancel()
						return
					}
				}
			}
		}
	}()
	return jobCtx, func() {
		close(done)
		cancel()
		<-stopped
	}
}

func (q *Queue) claimableKindSQL(transcriptionAvailable bool) (string, string) {
	embedImageKind := quoteJobKindSQL(jobkind.EmbedImage)
	kinds := []string{embedImageKind}
	orderParts := []string{fmt.Sprintf("WHEN %s THEN 0", embedImageKind)}
	priority := 1
	if transcriptionAvailable {
		transcribeVideoKind := quoteJobKindSQL(jobkind.TranscribeVideo)
		kinds = append(kinds, transcribeVideoKind)
		orderParts = append(orderParts, fmt.Sprintf("WHEN %s THEN %d", transcribeVideoKind, priority))
		priority++
	}
	if q.Annotator != nil {
		annotateImageKind := quoteJobKindSQL(jobkind.AnnotateImage)
		kinds = append(kinds, annotateImageKind)
		orderParts = append(orderParts, fmt.Sprintf("WHEN %s THEN %d", annotateImageKind, priority))
		priority++
		if _, ok := q.Annotator.(embedder.VideoAnnotator); ok {
			annotateVideoKind := quoteJobKindSQL(jobkind.AnnotateVideo)
			kinds = append(kinds, annotateVideoKind)
			orderParts = append(orderParts, fmt.Sprintf("WHEN %s THEN %d", annotateVideoKind, priority))
			priority++
		}
	}
	return fmt.Sprintf("kind IN (%s)", strings.Join(kinds, ", ")), fmt.Sprintf("CASE kind %s ELSE %d END ASC, created_at ASC", strings.Join(orderParts, " "), priority)
}

func quoteJobKindSQL(kind string) string {
	return "'" + strings.ReplaceAll(kind, "'", "''") + "'"
}

func (q *Queue) validate() error {
	if q == nil || q.DB == nil {
		return fmt.Errorf("queue db is nil")
	}
	if q.Embedder == nil {
		return fmt.Errorf("queue embedder is nil")
	}
	if q.Index == nil {
		return fmt.Errorf("queue index is nil")
	}
	if q.DataDir == "" {
		return fmt.Errorf("queue data dir is empty")
	}
	return nil
}

// transcriptionReady resolves outside claim transactions: a resolver can read
// settings through the same single-connection database. Reconcile on transitions
// and once per minute to cover uploads that commit after a transition.
func (q *Queue) transcriptionReady(ctx context.Context) (bool, error) {
	q.transcriptionMu.Lock()
	defer q.transcriptionMu.Unlock()
	available, err := transcribe.Available(ctx, q.Transcriber)
	if err != nil {
		log.Printf("worker: transcription availability lookup failed: %v", err)
		available = false
	}
	if available && q.ModelID > 0 && (!q.transcriptionAvailable || time.Since(q.transcriptionReconciledAt) >= time.Minute) {
		// Existing transcripts and jobs (including empty done jobs) are untouched.
		_, err := q.DB.ExecContext(ctx, `INSERT OR IGNORE INTO index_jobs(kind, video_id, model_id, state)
SELECT 'transcribe_video', id, ?, 'pending' FROM videos
WHERE trim(COALESCE(transcript_text, '')) = ''`, q.ModelID)
		if err != nil {
			return false, fmt.Errorf("reconcile transcript jobs: %w", err)
		}
		q.transcriptionReconciledAt = time.Now()
	}
	q.transcriptionAvailable = available
	return available, nil
}
