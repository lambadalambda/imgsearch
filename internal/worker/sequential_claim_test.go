package worker

import (
	"context"
	"testing"
	"time"

	"imgsearch/internal/transcribe"
)

type auditSlowFirstTranscriber struct{ calls int }

func (a *auditSlowFirstTranscriber) TranscribeVideo(ctx context.Context, path string) (transcribe.Transcript, error) {
	a.calls++
	if a.calls == 1 {
		select {
		case <-ctx.Done():
			return transcribe.Transcript{}, ctx.Err()
		case <-time.After(3200 * time.Millisecond):
		}
	}
	return transcribe.Transcript{}, transcribe.ErrNoAudio
}
func TestSequentialTranscriptionClaimsOnlyReadyWork(t *testing.T) {
	q, conn := setupQueueTest(t)
	q.LeaseDuration = 2 * time.Second
	q.Transcriber = &auditSlowFirstTranscriber{}
	model := seedVideoTranscribeJob(t, q, conn, 8, 18)
	if _, err := conn.Exec(`INSERT INTO videos(id,sha256,original_name,storage_path,mime_type,duration_ms,width,height,frame_count) SELECT 9,'vid9','clip9.mp4',storage_path,mime_type,duration_ms,width,height,0 FROM videos WHERE id=8; INSERT INTO index_jobs(id,kind,video_id,model_id,state) VALUES (19,'transcribe_video',9,?,'pending')`, model); err != nil {
		t.Fatal(err)
	}
	jobs, err := q.claimBatch(context.Background(), "audit", 2)
	if err != nil {
		t.Fatal(err)
	}
	if len(jobs) != 1 {
		t.Fatalf("claimed %d sequential jobs, want 1", len(jobs))
	}
	if _, err := q.processClaimedBatch(context.Background(), jobs); err != nil {
		t.Fatal(err)
	}
	if _, err := q.ProcessBatch(context.Background(), "audit", 2); err != nil {
		t.Fatal(err)
	}
	var done int
	if err := conn.QueryRow(`SELECT COUNT(*) FROM index_jobs WHERE kind='transcribe_video' AND state='done' AND attempts=1`).Scan(&done); err != nil {
		t.Fatal(err)
	}
	if done != 2 {
		t.Fatalf("completed on first attempt: %d", done)
	}
}

func TestSingleImageEmbedderClaimsOneJob(t *testing.T) {
	q, conn := setupMultiImageQueue(t, 3)
	count, err := q.ProcessBatch(context.Background(), "sequential", 3)
	if err != nil {
		t.Fatal(err)
	}
	if count != 1 {
		t.Fatalf("processed %d jobs, want 1", count)
	}
	var untouched int
	if err := conn.QueryRow(`SELECT COUNT(*) FROM index_jobs WHERE state='pending' AND attempts=0`).Scan(&untouched); err != nil {
		t.Fatal(err)
	}
	if untouched != 2 {
		t.Fatalf("unclaimed jobs: %d, want 2", untouched)
	}
}
