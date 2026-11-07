package upload

import (
	"bytes"
	"context"
	"database/sql"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

// Recovery reconnects, so these tests must use a file instead of :memory:.
func setupFileService(t *testing.T) (*Service, *sql.DB) {
	t.Helper()
	database, err := sql.Open("sqlite3", "file:"+filepath.Join(t.TempDir(), "uploads.sqlite")+"?_foreign_keys=on&_journal_mode=WAL&_busy_timeout=2000")
	if err != nil {
		t.Fatal(err)
	}
	database.SetMaxOpenConns(1)
	database.SetMaxIdleConns(1)
	return setupServiceDB(t, database)
}

func TestStoreRecoversStuckTransaction(t *testing.T) {
	for _, mediaType := range []string{"image", "video"} {
		t.Run(mediaType, func(t *testing.T) {
			svc, database := setupFileService(t)
			ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
			defer cancel()
			original, err := svc.Store(ctx, "existing.png", bytes.NewReader(pngBytes(t)))
			if err != nil {
				t.Fatal(err)
			}
			if _, err := database.ExecContext(ctx, "CREATE TABLE transaction_probe(value TEXT)"); err != nil {
				t.Fatal(err)
			}
			// Leave SQLite inside a transaction that database/sql does not own.
			if _, err := database.ExecContext(ctx, "BEGIN"); err != nil {
				t.Fatal(err)
			}
			if _, err := database.ExecContext(ctx, "INSERT INTO transaction_probe VALUES('uncommitted')"); err != nil {
				t.Fatal(err)
			}

			name, content := "new.jpg", fixtureImageBytes(t, "cat_2.jpg")
			if mediaType == "video" {
				name, content = "new.mp4", mp4Bytes()
				svc.VideoSampler = &fakeVideoSampler{frames: 1, width: 4, height: 4, durationMS: 1000}
			}
			out, err := svc.Store(ctx, name, bytes.NewReader(content))
			if err != nil {
				t.Fatalf("store after a stuck transaction: %v", err)
			}
			if out.Duplicate || out.MediaType != mediaType || (out.ImageID == 0 && out.VideoID == 0) {
				t.Fatalf("unexpected upload result: %+v", out)
			}
			var count int
			if err := database.QueryRowContext(ctx, "SELECT COUNT(*) FROM transaction_probe").Scan(&count); err != nil || count != 0 {
				t.Fatalf("uncommitted transaction was not discarded: count=%d err=%v", count, err)
			}
			if err := database.QueryRowContext(ctx, "SELECT COUNT(*) FROM images WHERE id = ?", original.ImageID).Scan(&count); err != nil || count != 1 {
				t.Fatalf("committed image was not preserved: count=%d err=%v", count, err)
			}
			if err := database.QueryRowContext(ctx, "SELECT COUNT(*) FROM index_jobs").Scan(&count); err != nil || count != 4 {
				t.Fatalf("expected original and uploaded media jobs: count=%d err=%v", count, err)
			}
			if _, err := os.Stat(filepath.Join(svc.DataDir, out.StoragePath)); err != nil {
				t.Fatal(err)
			}
			duplicate, err := svc.Store(ctx, name, bytes.NewReader(content))
			if err != nil || !duplicate.Duplicate || duplicate.ImageID != out.ImageID || duplicate.VideoID != out.VideoID {
				t.Fatalf("duplicate after recovery: %+v err=%v", duplicate, err)
			}
		})
	}
}

func TestStoreDiscardsConnectionAfterCommitFailure(t *testing.T) {
	for _, table := range []string{"images", "videos"} {
		t.Run(table, func(t *testing.T) {
			svc, database := setupFileService(t)
			ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
			defer cancel()
			_, err := database.ExecContext(ctx, `
CREATE TABLE commit_parent(id INTEGER PRIMARY KEY);
CREATE TABLE commit_probe(parent_id INTEGER REFERENCES commit_parent(id) DEFERRABLE INITIALLY DEFERRED);
CREATE TRIGGER fail_upload_commit AFTER INSERT ON `+table+` BEGIN
 INSERT INTO commit_probe VALUES(999);
END;`)
			if err != nil {
				t.Fatal(err)
			}
			name, content := "new.png", pngBytes(t)
			if table == "videos" {
				name, content = "new.mp4", mp4Bytes()
				svc.VideoSampler = &fakeVideoSampler{frames: 1, width: 4, height: 4, durationMS: 1000}
			}
			closedBefore := database.Stats().MaxIdleClosed
			if _, err := svc.Store(ctx, name, bytes.NewReader(content)); err == nil ||
				!strings.Contains(err.Error(), "commit") || !strings.Contains(err.Error(), "FOREIGN KEY constraint failed") {
				t.Fatalf("expected original deferred commit error, got %v", err)
			}
			if database.Stats().MaxIdleClosed <= closedBefore {
				t.Fatal("failed commit left the idle connection reusable")
			}
			for _, table := range []string{"images", "videos", "index_jobs", "commit_probe"} {
				var count int
				if err := database.QueryRowContext(ctx, "SELECT COUNT(*) FROM "+table).Scan(&count); err != nil || count != 0 {
					t.Fatalf("failed upload was not rolled back in %s: count=%d err=%v", table, count, err)
				}
			}
			// Standalone image publications are retained; strict-import tests cover that rule.
			dirs := []string{"tmp"}
			if table == "videos" {
				dirs = append(dirs, "images", "videos")
			}
			for _, dir := range dirs {
				entries, err := os.ReadDir(filepath.Join(svc.DataDir, dir))
				if err != nil || len(entries) != 0 {
					t.Fatalf("failed upload left files in %s: entries=%v err=%v", dir, entries, err)
				}
			}
			if _, err := database.ExecContext(ctx, "DROP TRIGGER fail_upload_commit"); err != nil {
				t.Fatal(err)
			}
			out, err := svc.Store(ctx, name, bytes.NewReader(content))
			if err != nil {
				t.Fatalf("store after failed commit: %v", err)
			}
			if out.Duplicate {
				t.Fatal("retry incorrectly reported the rolled-back upload as a duplicate")
			}
			if _, err := os.Stat(filepath.Join(svc.DataDir, out.StoragePath)); err != nil {
				t.Fatalf("retried media file is missing: %v", err)
			}
			if table == "videos" {
				var framePath string
				err := database.QueryRowContext(ctx, `SELECT i.storage_path FROM images i
JOIN video_frames vf ON vf.image_id = i.id WHERE vf.video_id = ?`, out.VideoID).Scan(&framePath)
				if err != nil {
					t.Fatal(err)
				}
				if _, err := os.Stat(filepath.Join(svc.DataDir, framePath)); err != nil {
					t.Fatalf("retried frame file is missing: %v", err)
				}
			}
		})
	}
}

func TestRollbackDiscardsConnectionOnFailure(t *testing.T) {
	svc, database := setupFileService(t)
	tx, err := database.BeginTx(context.Background(), nil)
	if err != nil {
		t.Fatal(err)
	}
	// End SQLite's transaction without telling database/sql, so driver rollback fails.
	if _, err := tx.Exec("ROLLBACK"); err != nil {
		t.Fatal(err)
	}
	closedBefore := database.Stats().MaxIdleClosed
	svc.rollbackTx(tx)
	if database.Stats().MaxIdleClosed <= closedBefore {
		t.Fatal("failed rollback left the idle connection reusable")
	}
	if _, err := svc.Store(context.Background(), "new.png", bytes.NewReader(pngBytes(t))); err != nil {
		t.Fatalf("store after failed rollback: %v", err)
	}
}

func TestRollbackKeepsHealthyConnections(t *testing.T) {
	for _, committed := range []bool{false, true} {
		t.Run(map[bool]string{false: "rollback", true: "already_committed"}[committed], func(t *testing.T) {
			svc, database := setupFileService(t)
			tx, err := database.BeginTx(context.Background(), nil)
			if err != nil {
				t.Fatal(err)
			}
			if committed {
				if err := tx.Commit(); err != nil {
					t.Fatal(err)
				}
			}
			closedBefore := database.Stats().MaxIdleClosed
			svc.rollbackTx(tx)
			if database.Stats().MaxIdleClosed != closedBefore {
				t.Fatal("normal rollback or sql.ErrTxDone discarded a healthy connection")
			}
		})
	}
}
