package worker

import (
	"context"
	"errors"
	"imgsearch/internal/transcribe"
	"testing"
	"time"
)

type selectableTranscriber struct {
	fakeVideoTranscriber
	available bool
	check     func(context.Context) error
}

func (s *selectableTranscriber) Available(ctx context.Context) (bool, error) {
	if s.check != nil {
		if err := s.check(ctx); err != nil {
			return false, err
		}
	}
	return s.available, nil
}

func TestClaimsUseCurrentTranscriptionAvailability(t *testing.T) {
	for _, batch := range []bool{false, true} {
		t.Run(map[bool]string{false: "single", true: "batch"}[batch], func(t *testing.T) {
			q, conn := setupQueueTest(t)
			seedVideoTranscribeJob(t, q, conn, 7, 77)
			s := &selectableTranscriber{check: func(ctx context.Context) error { var n int; return conn.QueryRowContext(ctx, "SELECT 1").Scan(&n) }}
			q.Transcriber = s
			ctx, cancel := context.WithTimeout(context.Background(), time.Second)
			defer cancel()
			claim := func() int {
				if batch {
					jobs, err := q.claimBatch(ctx, "worker", 1)
					if err != nil {
						t.Fatal(err)
					}
					return len(jobs)
				}
				_, ok, err := q.claimNext(ctx, "worker")
				if err != nil {
					t.Fatal(err)
				}
				if ok {
					return 1
				}
				return 0
			}
			if n := claim(); n != 0 {
				t.Fatalf("unavailable claimed %d jobs", n)
			}
			s.available = true
			if n := claim(); n != 1 {
				t.Fatalf("available claimed %d jobs", n)
			}
		})
	}
}

func TestUnavailableExecutionReturnsClaimWithoutRetry(t *testing.T) {
	q, conn := setupQueueTest(t)
	seedVideoTranscribeJob(t, q, conn, 7, 77)
	q.Transcriber = &selectableTranscriber{available: true, fakeVideoTranscriber: fakeVideoTranscriber{err: transcribe.ErrUnavailable}}
	job, ok, err := q.claimNext(context.Background(), "worker")
	if err != nil || !ok {
		t.Fatalf("claim: %v %v", ok, err)
	}
	_, _, _ = q.executeClaimedJob(context.Background(), job)
	var state string
	var attempts int
	if err := conn.QueryRow("SELECT state,attempts FROM index_jobs WHERE id=77").Scan(&state, &attempts); err != nil {
		t.Fatal(err)
	}
	if state != "pending" || attempts != 0 {
		t.Fatalf("got %s attempts=%d", state, attempts)
	}
}

func TestUnavailableReleaseKeepsNewOwnersClaim(t *testing.T) {
	q, conn := setupQueueTest(t)
	seedVideoTranscribeJob(t, q, conn, 7, 77)
	q.Transcriber = &selectableTranscriber{available: true}
	job, ok, err := q.claimNext(context.Background(), "old")
	if err != nil || !ok {
		t.Fatalf("claim: %v %v", ok, err)
	}
	if _, err := conn.Exec("UPDATE index_jobs SET lease_owner='new' WHERE id=77"); err != nil {
		t.Fatal(err)
	}
	if err := q.failOrRetry(context.Background(), job, transcribe.ErrUnavailable); !errors.Is(err, ErrStaleClaim) {
		t.Fatalf("got %v", err)
	}
	var state, owner string
	var attempts int
	if err := conn.QueryRow("SELECT state,lease_owner,attempts FROM index_jobs WHERE id=77").Scan(&state, &owner, &attempts); err != nil {
		t.Fatal(err)
	}
	if state != "leased" || owner != "new" || attempts != 1 {
		t.Fatalf("changed new claim: %s %s %d", state, owner, attempts)
	}
}

func TestAvailabilityTransitionReconcilesOnlyMissingTranscripts(t *testing.T) {
	q, conn := setupQueueTest(t)
	q.ModelID = seedVideoTranscribeJob(t, q, conn, 7, 77)
	if _, err := conn.Exec("DELETE FROM index_jobs WHERE id=77"); err != nil {
		t.Fatal(err)
	}
	s := &selectableTranscriber{}
	q.Transcriber = s
	ctx := context.Background()
	if _, ok, err := q.claimNext(ctx, "worker"); err != nil || ok {
		t.Fatalf("unavailable: %v %v", ok, err)
	}
	s.available = true
	job, ok, err := q.claimNext(ctx, "worker")
	if err != nil || !ok {
		t.Fatalf("missing job not recovered: %v %v", ok, err)
	}
	if _, err := conn.Exec("UPDATE index_jobs SET state='done',lease_owner=NULL,leased_until=NULL WHERE id=?", job.ID); err != nil {
		t.Fatal(err)
	}
	if _, err := conn.Exec(`INSERT INTO videos(id,sha256,original_name,storage_path,mime_type,duration_ms,width,height,frame_count,transcript_text)
 VALUES (8,'existing','existing.mp4','videos/existing','video/mp4',1000,640,480,0,'keep me'),
 (9,'missing','missing.mp4','videos/missing','video/mp4',1000,640,480,0,'')`); err != nil {
		t.Fatal(err)
	}
	if _, ok, err := q.claimNext(ctx, "worker"); err != nil || ok {
		t.Fatalf("stable availability must not scan: %v %v", ok, err)
	}
	s.available = false
	if _, _, err := q.claimNext(ctx, "worker"); err != nil {
		t.Fatal(err)
	}
	s.available = true
	job, ok, err = q.claimNext(ctx, "worker")
	if err != nil || !ok || job.VideoID != 9 {
		t.Fatalf("recovery: %+v %v %v", job, ok, err)
	}
	var n int
	if err := conn.QueryRow("SELECT count(*) FROM index_jobs WHERE video_id=8 OR (video_id=7 AND state!='done')").Scan(&n); err != nil {
		t.Fatal(err)
	}
	if n != 0 {
		t.Fatalf("changed completed work: %d", n)
	}
}

func TestAvailabilityHelperLegacyFallback(t *testing.T) {
	for _, tc := range []struct {
		transcriber transcribe.VideoTranscriber
		want        bool
	}{{nil, false}, {&fakeVideoTranscriber{}, true}} {
		got, err := transcribe.Available(context.Background(), tc.transcriber)
		if err != nil || got != tc.want {
			t.Fatalf("got %v %v want %v", got, err, tc.want)
		}
	}
}

func TestPeriodicReconciliationCoversLateUpload(t *testing.T) {
	q, conn := setupQueueTest(t)
	q.ModelID = seedVideoTranscribeJob(t, q, conn, 7, 77)
	if _, err := conn.Exec("DELETE FROM index_jobs WHERE id=77"); err != nil {
		t.Fatal(err)
	}
	q.Transcriber = &selectableTranscriber{available: true}
	// The upload has not committed when availability first becomes true.
	if _, err := conn.Exec("DELETE FROM video_frames WHERE video_id=7; DELETE FROM videos WHERE id=7"); err != nil {
		t.Fatal(err)
	}
	if _, ok, err := q.claimNext(context.Background(), "worker"); err != nil || ok {
		t.Fatalf("initial claim: %v %v", ok, err)
	}
	// The upload commits without a transcript job after the first reconciliation.
	if _, err := conn.Exec(`INSERT INTO videos(id,sha256,original_name,storage_path,mime_type,duration_ms,width,height,frame_count)
 VALUES(7,'late','late.mp4','videos/late','video/mp4',1000,640,480,0)`); err != nil {
		t.Fatal(err)
	}
	if _, ok, err := q.claimNext(context.Background(), "worker"); err != nil || ok {
		t.Fatalf("reconciled every poll: %v %v", ok, err)
	}
	q.transcriptionReconciledAt = time.Now().Add(-2 * time.Minute)
	job, ok, err := q.claimNext(context.Background(), "worker")
	if err != nil || !ok || job.VideoID != 7 {
		t.Fatalf("late upload not recovered: %+v %v %v", job, ok, err)
	}
}

func TestAvailabilityLookupErrorDoesNotBlockEmbedding(t *testing.T) {
	q, conn := setupQueueTest(t)
	q.Transcriber = &selectableTranscriber{check: func(context.Context) error { return errors.New("settings unavailable") }}
	processed, err := q.ProcessOne(context.Background(), "worker")
	if err != nil || !processed {
		t.Fatalf("embedding blocked: %v %v", processed, err)
	}
	var state string
	if err := conn.QueryRow("SELECT state FROM index_jobs WHERE id=1").Scan(&state); err != nil {
		t.Fatal(err)
	}
	if state != "done" {
		t.Fatalf("embedding state: %s", state)
	}
}
