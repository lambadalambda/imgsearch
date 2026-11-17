package images

import (
	"context"
	"database/sql"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"

	_ "github.com/mattn/go-sqlite3"

	"imgsearch/internal/db"
	"imgsearch/internal/vectorindex"
)

func setupImagesDB(t *testing.T) *sql.DB {
	t.Helper()

	dbConn, err := sql.Open("sqlite3", ":memory:")
	if err != nil {
		t.Fatalf("open sqlite: %v", err)
	}
	t.Cleanup(func() { _ = dbConn.Close() })

	if err := db.RunMigrations(context.Background(), dbConn); err != nil {
		t.Fatalf("run migrations: %v", err)
	}

	_, err = dbConn.Exec(`
INSERT INTO images(id, sha256, original_name, storage_path, mime_type, width, height)
VALUES
	(1, 'a', 'one.jpg', 'images/a', 'image/jpeg', 10, 10),
	(2, 'b', 'two.jpg', 'images/b', 'image/jpeg', 20, 20),
	(3, 'c', 'three.jpg', 'images/c', 'image/jpeg', 30, 30)
`)
	if err != nil {
		t.Fatalf("seed images: %v", err)
	}

	_, err = dbConn.Exec(`
INSERT INTO index_jobs(kind, image_id, model_id, state)
VALUES
	('embed_image', 1, 1, 'done'),
	('embed_image', 2, 1, 'pending'),
	('embed_image', 3, 1, 'failed')
`)
	if err != nil {
		t.Fatalf("seed jobs: %v", err)
	}

	return dbConn
}

func TestListImagesReturnsResults(t *testing.T) {
	dbConn := setupImagesDB(t)
	if _, err := dbConn.Exec(`
UPDATE images
SET description = 'A stored gallery description.', tags_json = '["gallery","sample"]'
WHERE id = 3
`); err != nil {
		t.Fatalf("seed annotations: %v", err)
	}
	h := NewHandler(&Handler{DB: dbConn, ModelID: 1})

	req := httptest.NewRequest(http.MethodGet, "/api/images?limit=2&offset=0", nil)
	rr := httptest.NewRecorder()
	h.ServeHTTP(rr, req)

	if rr.Code != http.StatusOK {
		t.Fatalf("status: got=%d body=%s", rr.Code, rr.Body.String())
	}

	var resp ListResponse
	if err := json.Unmarshal(rr.Body.Bytes(), &resp); err != nil {
		t.Fatalf("decode response: %v", err)
	}
	if len(resp.Images) != 2 {
		t.Fatalf("expected 2 images, got %d", len(resp.Images))
	}
	if resp.Total != 3 {
		t.Fatalf("expected total=3, got %d", resp.Total)
	}
	if resp.Images[0].ImageID != 3 || resp.Images[1].ImageID != 2 {
		t.Fatalf("unexpected order: %+v", resp.Images)
	}
	if resp.Images[0].IndexState != "failed" {
		t.Fatalf("expected failed state, got %s", resp.Images[0].IndexState)
	}
	if resp.Images[1].IndexState != "pending" {
		t.Fatalf("expected pending state, got %s", resp.Images[1].IndexState)
	}
	if resp.Images[0].Description != "A stored gallery description." {
		t.Fatalf("unexpected description: %q", resp.Images[0].Description)
	}
	if resp.Images[0].Title != "A stored gallery description." {
		t.Fatalf("unexpected fallback title: %q", resp.Images[0].Title)
	}
	if resp.Images[0].Summary != "A stored gallery description." {
		t.Fatalf("unexpected fallback summary: %q", resp.Images[0].Summary)
	}
	if resp.Images[0].FullDescription != "A stored gallery description." {
		t.Fatalf("unexpected full description: %q", resp.Images[0].FullDescription)
	}
	if len(resp.Images[0].Tags) != 2 || resp.Images[0].Tags[0] != "gallery" {
		t.Fatalf("unexpected tags: %v", resp.Images[0].Tags)
	}
}

func TestListImagesReturnsAnnotationTextLevels(t *testing.T) {
	dbConn := setupImagesDB(t)
	if _, err := dbConn.Exec(`
UPDATE images
SET title = 'Stored card title',
    summary = 'Stored overview summary',
    description = 'Stored full generated description with details.',
    tags_json = '["explicit","sample"]'
WHERE id = 1
`); err != nil {
		t.Fatalf("seed explicit annotation text: %v", err)
	}
	if _, err := dbConn.Exec(`
UPDATE images
SET description = 'A screenshot says hello. It includes a visible post with extra context.',
    tags_json = '["legacy","sample"]'
WHERE id = 2
`); err != nil {
		t.Fatalf("seed legacy annotation text: %v", err)
	}
	h := NewHandler(&Handler{DB: dbConn, ModelID: 1})

	req := httptest.NewRequest(http.MethodGet, "/api/images?limit=3&offset=0", nil)
	rr := httptest.NewRecorder()
	h.ServeHTTP(rr, req)

	if rr.Code != http.StatusOK {
		t.Fatalf("status: got=%d body=%s", rr.Code, rr.Body.String())
	}

	var resp ListResponse
	if err := json.Unmarshal(rr.Body.Bytes(), &resp); err != nil {
		t.Fatalf("decode response: %v", err)
	}
	byID := make(map[int64]ImageItem, len(resp.Images))
	for _, image := range resp.Images {
		byID[image.ImageID] = image
	}

	explicit := byID[1]
	if explicit.Title != "Stored card title" {
		t.Fatalf("explicit title: got=%q", explicit.Title)
	}
	if explicit.Summary != "Stored overview summary" {
		t.Fatalf("explicit summary: got=%q", explicit.Summary)
	}
	if explicit.Description != "Stored overview summary" {
		t.Fatalf("description should expose overview summary: got=%q", explicit.Description)
	}
	if explicit.FullDescription != "Stored full generated description with details." {
		t.Fatalf("full description: got=%q", explicit.FullDescription)
	}

	legacy := byID[2]
	if legacy.Title != "A screenshot says hello." {
		t.Fatalf("legacy title should use first sentence: got=%q", legacy.Title)
	}
	if legacy.Summary != "A screenshot says hello. It includes a visible post with extra context." {
		t.Fatalf("legacy summary should fall back to full description: got=%q", legacy.Summary)
	}
	if legacy.Description != legacy.Summary {
		t.Fatalf("legacy description should match fallback summary: description=%q summary=%q", legacy.Description, legacy.Summary)
	}
	if legacy.FullDescription != legacy.Summary {
		t.Fatalf("legacy full description should preserve stored description: full=%q summary=%q", legacy.FullDescription, legacy.Summary)
	}
}

func TestListImagesRandomOrderIsStableAcrossPages(t *testing.T) {
	dbConn := setupImagesDB(t)
	for id := int64(4); id <= 12; id++ {
		if _, err := dbConn.Exec(`
INSERT INTO images(id, sha256, original_name, storage_path, mime_type, width, height)
VALUES (?, ?, ?, ?, 'image/jpeg', 10, 10)
`, id, fmt.Sprintf("extra-%d", id), fmt.Sprintf("extra-%d.jpg", id), fmt.Sprintf("images/extra-%d", id)); err != nil {
			t.Fatalf("seed extra image %d: %v", id, err)
		}
	}
	h := NewHandler(&Handler{DB: dbConn, ModelID: 1})

	firstPage := imageIDsForRequest(t, h, "/api/images?limit=5&offset=0&order=random&seed=7")
	secondPage := imageIDsForRequest(t, h, "/api/images?limit=7&offset=5&order=random&seed=7")
	fullPage := imageIDsForRequest(t, h, "/api/images?limit=20&offset=0&order=random&seed=7")
	otherSeedPage := imageIDsForRequest(t, h, "/api/images?limit=20&offset=0&order=random&seed=1200000000")

	paged := append(append([]int64{}, firstPage...), secondPage...)
	if !reflect.DeepEqual(paged, fullPage) {
		t.Fatalf("expected seeded random pages to match full order: pages=%v full=%v", paged, fullPage)
	}
	if reflect.DeepEqual(fullPage, []int64{12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1}) {
		t.Fatalf("expected seeded random order, got newest-first order %v", fullPage)
	}
	if isInt64Rotation(fullPage, otherSeedPage) {
		t.Fatalf("expected different seeds to produce more than a rotated order: seed7=%v other=%v", fullPage, otherSeedPage)
	}
	if len(fullPage) != 12 {
		t.Fatalf("expected all 12 images, got %v", fullPage)
	}
	seen := map[int64]bool{}
	for _, id := range fullPage {
		if seen[id] {
			t.Fatalf("expected no duplicate images in seeded random order, got %v", fullPage)
		}
		seen[id] = true
	}
}

func isInt64Rotation(a, b []int64) bool {
	if len(a) != len(b) {
		return false
	}
	if len(a) == 0 {
		return true
	}
	for offset := range a {
		matched := true
		for i := range a {
			if a[(i+offset)%len(a)] != b[i] {
				matched = false
				break
			}
		}
		if matched {
			return true
		}
	}
	return false
}

func imageIDsForRequest(t *testing.T, h http.Handler, path string) []int64 {
	t.Helper()

	req := httptest.NewRequest(http.MethodGet, path, nil)
	rr := httptest.NewRecorder()
	h.ServeHTTP(rr, req)

	if rr.Code != http.StatusOK {
		t.Fatalf("status for %s: got=%d body=%s", path, rr.Code, rr.Body.String())
	}

	var resp ListResponse
	if err := json.Unmarshal(rr.Body.Bytes(), &resp); err != nil {
		t.Fatalf("decode response for %s: %v", path, err)
	}
	ids := make([]int64, 0, len(resp.Images))
	for _, item := range resp.Images {
		ids = append(ids, item.ImageID)
	}
	return ids
}

func TestListImagesRejectsInvalidMethod(t *testing.T) {
	dbConn := setupImagesDB(t)
	h := NewHandler(&Handler{DB: dbConn, ModelID: 1})

	req := httptest.NewRequest(http.MethodPost, "/api/images", nil)
	rr := httptest.NewRecorder()
	h.ServeHTTP(rr, req)

	if rr.Code != http.StatusMethodNotAllowed {
		t.Fatalf("status: got=%d want=%d", rr.Code, http.StatusMethodNotAllowed)
	}
	if rr.Header().Get("Allow") != http.MethodGet {
		t.Fatalf("allow: got=%q want=%q", rr.Header().Get("Allow"), http.MethodGet)
	}
}

func TestListImagesRequiresExactCollectionPath(t *testing.T) {
	dbConn := setupImagesDB(t)
	h := NewHandler(&Handler{DB: dbConn, ModelID: 1})

	for _, path := range []string{"/api/images/1/extra", "/api/imagesx", "/api/images/"} {
		req := httptest.NewRequest(http.MethodGet, path, nil)
		rr := httptest.NewRecorder()
		h.ServeHTTP(rr, req)
		if rr.Code != http.StatusNotFound {
			t.Fatalf("%s status: got=%d want=%d body=%s", path, rr.Code, http.StatusNotFound, rr.Body.String())
		}
	}
}

func TestImagesHandlerRejectsMissingDependencies(t *testing.T) {
	h := NewHandler(nil)

	req := httptest.NewRequest(http.MethodGet, "/api/images", nil)
	rr := httptest.NewRecorder()
	h.ServeHTTP(rr, req)

	if rr.Code != http.StatusServiceUnavailable {
		t.Fatalf("status: got=%d want=%d body=%s", rr.Code, http.StatusServiceUnavailable, rr.Body.String())
	}
}

func TestListImagesUsesFallbacksForBadPagination(t *testing.T) {
	dbConn := setupImagesDB(t)
	h := NewHandler(&Handler{DB: dbConn, ModelID: 1})

	req := httptest.NewRequest(http.MethodGet, "/api/images?limit=-1&offset=nope", nil)
	rr := httptest.NewRecorder()
	h.ServeHTTP(rr, req)

	if rr.Code != http.StatusOK {
		t.Fatalf("status: got=%d body=%s", rr.Code, rr.Body.String())
	}

	var resp ListResponse
	if err := json.Unmarshal(rr.Body.Bytes(), &resp); err != nil {
		t.Fatalf("decode response: %v", err)
	}
	if len(resp.Images) != 3 {
		t.Fatalf("expected 3 images with default limit, got %d", len(resp.Images))
	}
}

func TestListImagesDefaultsToPendingWhenNoJobExists(t *testing.T) {
	dbConn := setupImagesDB(t)

	_, err := dbConn.Exec(`
INSERT INTO images(id, sha256, original_name, storage_path, mime_type, width, height)
VALUES (99, 'z', 'nojob.jpg', 'images/z', 'image/jpeg', 9, 9)
`)
	if err != nil {
		t.Fatalf("insert image: %v", err)
	}

	h := NewHandler(&Handler{DB: dbConn, ModelID: 1})
	req := httptest.NewRequest(http.MethodGet, "/api/images?limit=1&offset=0", nil)
	rr := httptest.NewRecorder()
	h.ServeHTTP(rr, req)

	if rr.Code != http.StatusOK {
		t.Fatalf("status: got=%d body=%s", rr.Code, rr.Body.String())
	}

	var resp ListResponse
	if err := json.Unmarshal(rr.Body.Bytes(), &resp); err != nil {
		t.Fatalf("decode response: %v", err)
	}
	if len(resp.Images) != 1 {
		t.Fatalf("expected 1 image, got %d", len(resp.Images))
	}
	if resp.Images[0].ImageID != 99 {
		t.Fatalf("expected image 99 first, got %d", resp.Images[0].ImageID)
	}
	if resp.Images[0].IndexState != "pending" {
		t.Fatalf("expected pending state fallback, got %s", resp.Images[0].IndexState)
	}
}

func TestListImagesDoesNotRequeueDoneJobsMissingAnnotations(t *testing.T) {
	dbConn := setupImagesDB(t)

	if _, err := dbConn.Exec(`
UPDATE index_jobs
SET attempts = 2,
    max_attempts = 3,
    last_error = 'annotation timeout'
WHERE kind = 'embed_image' AND model_id = 1 AND image_id = 1
`); err != nil {
		t.Fatalf("seed job retry metadata: %v", err)
	}

	h := NewHandler(&Handler{DB: dbConn, ModelID: 1})
	req := httptest.NewRequest(http.MethodGet, "/api/images?limit=3&offset=0", nil)
	rr := httptest.NewRecorder()
	h.ServeHTTP(rr, req)

	if rr.Code != http.StatusOK {
		t.Fatalf("status: got=%d body=%s", rr.Code, rr.Body.String())
	}

	var resp ListResponse
	if err := json.Unmarshal(rr.Body.Bytes(), &resp); err != nil {
		t.Fatalf("decode response: %v", err)
	}
	if len(resp.Images) != 3 {
		t.Fatalf("expected 3 images, got %d", len(resp.Images))
	}
	if resp.Images[2].ImageID != 1 {
		t.Fatalf("expected image 1 in third slot, got id=%d", resp.Images[2].ImageID)
	}
	if resp.Images[2].IndexState != "done" {
		t.Fatalf("expected done state to remain visible, got %s", resp.Images[2].IndexState)
	}

	var state string
	var attempts int
	var lastError string
	if err := dbConn.QueryRow(`
SELECT state, attempts, COALESCE(last_error, '')
FROM index_jobs
WHERE kind = 'embed_image' AND model_id = 1 AND image_id = 1
`).Scan(&state, &attempts, &lastError); err != nil {
		t.Fatalf("load job after list: %v", err)
	}
	if state != "done" {
		t.Fatalf("expected job state to remain done, got %s", state)
	}
	if attempts != 2 {
		t.Fatalf("expected attempts to remain 2, got %d", attempts)
	}
	if lastError != "annotation timeout" {
		t.Fatalf("expected last_error to remain unchanged, got %q", lastError)
	}
}

func TestListImagesExcludesDerivedVideoFrames(t *testing.T) {
	dbConn := setupImagesDB(t)
	if _, err := dbConn.Exec(`
INSERT INTO videos(id, sha256, original_name, storage_path, mime_type, duration_ms, width, height, frame_count)
VALUES (9, 'vid', 'clip.mp4', 'videos/vid', 'video/mp4', 12000, 1920, 1080, 1)
`); err != nil {
		t.Fatalf("seed video: %v", err)
	}
	if _, err := dbConn.Exec(`
INSERT INTO video_frames(video_id, image_id, frame_index, timestamp_ms)
VALUES (9, 3, 0, 500)
`); err != nil {
		t.Fatalf("seed video frame: %v", err)
	}

	h := NewHandler(&Handler{DB: dbConn, ModelID: 1})
	req := httptest.NewRequest(http.MethodGet, "/api/images?limit=10&offset=0", nil)
	rr := httptest.NewRecorder()
	h.ServeHTTP(rr, req)

	if rr.Code != http.StatusOK {
		t.Fatalf("status: got=%d body=%s", rr.Code, rr.Body.String())
	}

	var resp ListResponse
	if err := json.Unmarshal(rr.Body.Bytes(), &resp); err != nil {
		t.Fatalf("decode response: %v", err)
	}
	if resp.Total != 2 {
		t.Fatalf("expected total=2 after excluding video frames, got %d", resp.Total)
	}
	for _, item := range resp.Images {
		if item.ImageID == 3 {
			t.Fatalf("expected derived frame image 3 to be excluded, got %+v", resp.Images)
		}
	}
}

func TestListImagesNSFWFiltering(t *testing.T) {
	dbConn := setupImagesDB(t)
	if _, err := dbConn.Exec(`
UPDATE images
SET tags_json = '["portrait","nsfw"]'
WHERE id = 2
`); err != nil {
		t.Fatalf("seed nsfw tags: %v", err)
	}

	h := NewHandler(&Handler{DB: dbConn, ModelID: 1})

	defaultReq := httptest.NewRequest(http.MethodGet, "/api/images?limit=10&offset=0&order=random&seed=7&recent_ids=1,2", nil)
	defaultRR := httptest.NewRecorder()
	h.ServeHTTP(defaultRR, defaultReq)

	if defaultRR.Code != http.StatusOK {
		t.Fatalf("status: got=%d body=%s", defaultRR.Code, defaultRR.Body.String())
	}

	var defaultResp ListResponse
	if err := json.Unmarshal(defaultRR.Body.Bytes(), &defaultResp); err != nil {
		t.Fatalf("decode default response: %v", err)
	}
	if defaultResp.Total != 2 {
		t.Fatalf("expected total=2 with nsfw hidden by default, got %d", defaultResp.Total)
	}
	for _, item := range defaultResp.Images {
		if item.ImageID == 2 {
			t.Fatalf("expected nsfw image 2 excluded by default, got %+v", defaultResp.Images)
		}
	}

	includeReq := httptest.NewRequest(http.MethodGet, "/api/images?limit=10&offset=0&order=random&seed=7&recent_ids=1,2&include_nsfw=1", nil)
	includeRR := httptest.NewRecorder()
	h.ServeHTTP(includeRR, includeReq)

	if includeRR.Code != http.StatusOK {
		t.Fatalf("status: got=%d body=%s", includeRR.Code, includeRR.Body.String())
	}

	var includeResp ListResponse
	if err := json.Unmarshal(includeRR.Body.Bytes(), &includeResp); err != nil {
		t.Fatalf("decode include response: %v", err)
	}
	if includeResp.Total != 3 {
		t.Fatalf("expected total=3 with include_nsfw=1, got %d", includeResp.Total)
	}
	foundNSFW := false
	for _, item := range includeResp.Images {
		if item.ImageID == 2 {
			foundNSFW = true
			break
		}
	}
	if !foundNSFW {
		t.Fatalf("expected nsfw image 2 returned with include_nsfw=1, got %+v", includeResp.Images)
	}
}

func TestReannotateImageCreatesAnnotationJob(t *testing.T) {
	dbConn := setupImagesDB(t)
	h := NewHandler(&Handler{DB: dbConn, ModelID: 1})

	req := httptest.NewRequest(http.MethodPost, "/api/images/2/reannotate", nil)
	rr := httptest.NewRecorder()
	h.ServeHTTP(rr, req)

	if rr.Code != http.StatusAccepted {
		t.Fatalf("status: got=%d body=%s", rr.Code, rr.Body.String())
	}

	var state string
	var attempts int
	var lastError sql.NullString
	var reannotateRequested int
	if err := dbConn.QueryRow(`
SELECT state, attempts, last_error, reannotate_requested
FROM index_jobs
JOIN images ON images.id = index_jobs.image_id
WHERE kind = 'annotate_image' AND image_id = 2 AND model_id = 1
`).Scan(&state, &attempts, &lastError, &reannotateRequested); err != nil {
		t.Fatalf("load annotate job: %v", err)
	}
	if state != "pending" {
		t.Fatalf("expected pending state, got %s", state)
	}
	if attempts != 0 {
		t.Fatalf("expected attempts reset to 0, got %d", attempts)
	}
	if lastError.Valid {
		t.Fatalf("expected last_error cleared, got %q", lastError.String)
	}
	if reannotateRequested != 1 {
		t.Fatalf("expected image reannotate_requested=1, got %d", reannotateRequested)
	}
}

func TestReannotateImageResetsCompletedJobToPending(t *testing.T) {
	dbConn := setupImagesDB(t)
	if _, err := dbConn.Exec(`
UPDATE images
SET description = 'old annotation', tags_json = '["old","tags"]'
WHERE id = 1
`); err != nil {
		t.Fatalf("seed image annotations: %v", err)
	}
	if _, err := dbConn.Exec(`
INSERT INTO index_jobs(kind, image_id, model_id, state, attempts, run_after, leased_until, lease_owner, last_error)
VALUES ('annotate_image', 1, 1, 'done', 2, datetime('now', '+2 minutes'), datetime('now', '+3 minutes'), 'worker-1', 'timeout')
`); err != nil {
		t.Fatalf("seed done annotate job: %v", err)
	}

	h := NewHandler(&Handler{DB: dbConn, ModelID: 1})
	req := httptest.NewRequest(http.MethodPost, "/api/images/1/reannotate", nil)
	rr := httptest.NewRecorder()
	h.ServeHTTP(rr, req)

	if rr.Code != http.StatusAccepted {
		t.Fatalf("status: got=%d body=%s", rr.Code, rr.Body.String())
	}

	var state string
	var attempts int
	var runAfter sql.NullString
	var leasedUntil sql.NullString
	var leaseOwner sql.NullString
	var lastError sql.NullString
	var reannotateRequested int
	if err := dbConn.QueryRow(`
SELECT state, attempts, run_after, leased_until, lease_owner, last_error, reannotate_requested
FROM index_jobs
JOIN images ON images.id = index_jobs.image_id
WHERE kind = 'annotate_image' AND image_id = 1 AND model_id = 1
`).Scan(&state, &attempts, &runAfter, &leasedUntil, &leaseOwner, &lastError, &reannotateRequested); err != nil {
		t.Fatalf("load annotate job: %v", err)
	}
	if state != "pending" {
		t.Fatalf("expected pending state, got %s", state)
	}
	if attempts != 0 {
		t.Fatalf("expected attempts reset to 0, got %d", attempts)
	}
	if runAfter.Valid {
		t.Fatalf("expected run_after cleared, got %q", runAfter.String)
	}
	if leasedUntil.Valid {
		t.Fatalf("expected leased_until cleared, got %q", leasedUntil.String)
	}
	if leaseOwner.Valid {
		t.Fatalf("expected lease_owner cleared, got %q", leaseOwner.String)
	}
	if lastError.Valid {
		t.Fatalf("expected last_error cleared, got %q", lastError.String)
	}
	if reannotateRequested != 1 {
		t.Fatalf("expected image reannotate_requested=1, got %d", reannotateRequested)
	}

	var description string
	var tagsJSON string
	if err := dbConn.QueryRow(`
SELECT description, tags_json
FROM images
WHERE id = 1
`).Scan(&description, &tagsJSON); err != nil {
		t.Fatalf("load image annotations: %v", err)
	}
	if description != "" {
		t.Fatalf("expected image description cleared, got %q", description)
	}
	if tagsJSON != "[]" {
		t.Fatalf("expected image tags_json reset to [], got %q", tagsJSON)
	}
}

func TestToggleImageNSFWTag(t *testing.T) {
	dbConn := setupImagesDB(t)
	if _, err := dbConn.Exec(`
UPDATE images
SET tags_json = '["portrait"]'
WHERE id = 1
`); err != nil {
		t.Fatalf("seed image tags: %v", err)
	}
	h := NewHandler(&Handler{DB: dbConn, ModelID: 1})

	firstReq := httptest.NewRequest(http.MethodPost, "/api/images/1/toggle-nsfw", nil)
	firstRR := httptest.NewRecorder()
	h.ServeHTTP(firstRR, firstReq)

	if firstRR.Code != http.StatusOK {
		t.Fatalf("first toggle status: got=%d body=%s", firstRR.Code, firstRR.Body.String())
	}

	var firstPayload struct {
		IsNSFW bool `json:"is_nsfw"`
	}
	if err := json.Unmarshal(firstRR.Body.Bytes(), &firstPayload); err != nil {
		t.Fatalf("decode first toggle response: %v", err)
	}
	if !firstPayload.IsNSFW {
		t.Fatalf("expected first toggle to enable nsfw, got %+v", firstPayload)
	}

	var firstTagsJSON string
	if err := dbConn.QueryRow(`
SELECT COALESCE(tags_json, '[]')
FROM images
WHERE id = 1
`).Scan(&firstTagsJSON); err != nil {
		t.Fatalf("load first tags_json: %v", err)
	}
	firstTags, err := decodeTags(firstTagsJSON)
	if err != nil {
		t.Fatalf("decode first tags_json: %v", err)
	}
	if !hasTag(firstTags, "nsfw") {
		t.Fatalf("expected nsfw tag after first toggle, got %v", firstTags)
	}

	secondReq := httptest.NewRequest(http.MethodPost, "/api/images/1/toggle-nsfw", nil)
	secondRR := httptest.NewRecorder()
	h.ServeHTTP(secondRR, secondReq)

	if secondRR.Code != http.StatusOK {
		t.Fatalf("second toggle status: got=%d body=%s", secondRR.Code, secondRR.Body.String())
	}

	var secondPayload struct {
		IsNSFW bool `json:"is_nsfw"`
	}
	if err := json.Unmarshal(secondRR.Body.Bytes(), &secondPayload); err != nil {
		t.Fatalf("decode second toggle response: %v", err)
	}
	if secondPayload.IsNSFW {
		t.Fatalf("expected second toggle to disable nsfw, got %+v", secondPayload)
	}

	var secondTagsJSON string
	if err := dbConn.QueryRow(`
SELECT COALESCE(tags_json, '[]')
FROM images
WHERE id = 1
`).Scan(&secondTagsJSON); err != nil {
		t.Fatalf("load second tags_json: %v", err)
	}
	secondTags, err := decodeTags(secondTagsJSON)
	if err != nil {
		t.Fatalf("decode second tags_json: %v", err)
	}
	if hasTag(secondTags, "nsfw") {
		t.Fatalf("expected nsfw tag removed after second toggle, got %v", secondTags)
	}
}

func TestDeleteImageRemovesRowsButRetainsFiles(t *testing.T) {
	dbConn := setupImagesDB(t)
	dataDir := t.TempDir()
	if err := os.MkdirAll(filepath.Join(dataDir, "images"), 0o755); err != nil {
		t.Fatalf("mkdir images dir: %v", err)
	}
	if _, err := dbConn.Exec(`UPDATE images SET thumbnail_path='images/a-thumb' WHERE id=1`); err != nil {
		t.Fatal(err)
	}
	imagePath := filepath.Join(dataDir, "images", "a")
	thumbPath := filepath.Join(dataDir, "images", "a-thumb")
	if err := os.WriteFile(thumbPath, []byte("thumbnail"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(imagePath, []byte("image"), 0o644); err != nil {
		t.Fatalf("write image file: %v", err)
	}
	if _, err := dbConn.Exec(`
INSERT INTO image_embeddings(image_id, model_id, dim, vector_blob)
VALUES (1, 1, 2, ?)
`, vectorindex.FloatsToBlob([]float32{1, 2})); err != nil {
		t.Fatalf("seed image embedding: %v", err)
	}

	h := NewHandler(&Handler{DB: dbConn, ModelID: 1, DataDir: dataDir})
	req := httptest.NewRequest(http.MethodDelete, "/api/images/1", nil)
	rr := httptest.NewRecorder()
	h.ServeHTTP(rr, req)

	if rr.Code != http.StatusNoContent {
		t.Fatalf("status: got=%d body=%s", rr.Code, rr.Body.String())
	}

	assertMissingRow(t, dbConn, `SELECT COUNT(*) FROM images WHERE id = 1`)
	assertMissingRow(t, dbConn, `SELECT COUNT(*) FROM image_embeddings WHERE image_id = 1`)
	assertMissingRow(t, dbConn, `SELECT COUNT(*) FROM index_jobs WHERE image_id = 1`)
	if _, err := os.Stat(imagePath); err != nil {
		t.Fatalf("expected image file retained for concurrent re-upload, stat err=%v", err)
	}
	if got, err := os.ReadFile(thumbPath); err != nil || string(got) != "thumbnail" {
		t.Fatalf("thumbnail not retained: %q err=%v", got, err)
	}
}

func TestDeleteImageRejectsDerivedVideoFrame(t *testing.T) {
	dbConn := setupImagesDB(t)
	if _, err := dbConn.Exec(`
INSERT INTO videos(id, sha256, original_name, storage_path, mime_type, duration_ms, width, height, frame_count)
VALUES (9, 'vid', 'clip.mp4', 'videos/vid', 'video/mp4', 12000, 1920, 1080, 1)
`); err != nil {
		t.Fatalf("seed video: %v", err)
	}
	if _, err := dbConn.Exec(`
INSERT INTO video_frames(video_id, image_id, frame_index, timestamp_ms)
VALUES (9, 3, 0, 500)
`); err != nil {
		t.Fatalf("seed video frame: %v", err)
	}

	h := NewHandler(&Handler{DB: dbConn, ModelID: 1, DataDir: t.TempDir()})
	req := httptest.NewRequest(http.MethodDelete, "/api/images/3", nil)
	rr := httptest.NewRecorder()
	h.ServeHTTP(rr, req)

	if rr.Code != http.StatusConflict {
		t.Fatalf("status: got=%d body=%s", rr.Code, rr.Body.String())
	}
}

func assertMissingRow(t *testing.T, dbConn *sql.DB, query string, args ...any) {
	t.Helper()
	var count int
	if err := dbConn.QueryRow(query, args...).Scan(&count); err != nil {
		t.Fatalf("count rows with %q: %v", query, err)
	}
	if count != 0 {
		t.Fatalf("expected 0 rows for %s, got %d", fmt.Sprintf(query, args...), count)
	}
}

func decodeTags(raw string) ([]string, error) {
	if raw == "" {
		return nil, nil
	}
	var tags []string
	if err := json.Unmarshal([]byte(raw), &tags); err != nil {
		return nil, err
	}
	return tags, nil
}

func hasTag(tags []string, target string) bool {
	for _, tag := range tags {
		if tag == target {
			return true
		}
	}
	return false
}

func TestListImagesCapturedOrderUsesExifTimeThenUploadTime(t *testing.T) {
	dbConn := setupImagesDB(t)
	if _, err := dbConn.Exec(`
UPDATE images SET captured_at = CASE id WHEN 1 THEN '2030-01-01 00:00:00' WHEN 2 THEN '' ELSE NULL END,
                  created_at = CASE id WHEN 1 THEN '2020-01-01 00:00:00' WHEN 2 THEN '2021-01-01 00:00:00' ELSE '2022-01-01 00:00:00' END
`); err != nil {
		t.Fatalf("seed captured_at: %v", err)
	}
	h := NewHandler(&Handler{DB: dbConn, ModelID: 1})

	req := httptest.NewRequest(http.MethodGet, "/api/images?order=captured&limit=10", nil)
	rr := httptest.NewRecorder()
	h.ServeHTTP(rr, req)
	if rr.Code != http.StatusOK {
		t.Fatalf("status: got=%d body=%s", rr.Code, rr.Body.String())
	}
	var resp ListResponse
	if err := json.Unmarshal(rr.Body.Bytes(), &resp); err != nil {
		t.Fatalf("decode: %v", err)
	}
	var ids []int64
	var captured []string
	for _, item := range resp.Images {
		ids = append(ids, item.ImageID)
		captured = append(captured, item.CapturedAt)
	}
	// 1 has a real capture time in 2030, 3 and 2 fall back to their upload times.
	if !reflect.DeepEqual(ids, []int64{1, 3, 2}) {
		t.Fatalf("captured order: got=%v want=[1 3 2]", ids)
	}
	if !reflect.DeepEqual(captured, []string{"2030-01-01 00:00:00", "2022-01-01 00:00:00", "2021-01-01 00:00:00"}) {
		t.Fatalf("captured_at values: %v", captured)
	}
}

func TestGetImageItemAndPatchMetadata(t *testing.T) {
	dbConn := setupImagesDB(t)
	if _, err := dbConn.Exec(`UPDATE images SET title = 'Annotated', tags_json = '["cat","blurry"]', annotator_tags_json = '["cat","blurry"]' WHERE id = 1`); err != nil {
		t.Fatalf("seed: %v", err)
	}
	h := NewHandler(&Handler{DB: dbConn, ModelID: 1})

	get := func(path string) (*httptest.ResponseRecorder, ImageItem) {
		req := httptest.NewRequest(http.MethodGet, path, nil)
		rr := httptest.NewRecorder()
		h.ServeHTTP(rr, req)
		var item ImageItem
		_ = json.Unmarshal(rr.Body.Bytes(), &item)
		return rr, item
	}
	rr, item := get("/api/images/1")
	if rr.Code != http.StatusOK || item.ImageID != 1 || item.Title != "Annotated" || item.IndexState != "done" {
		t.Fatalf("get item: code=%d item=%+v", rr.Code, item)
	}
	if rr, _ := get("/api/images/999"); rr.Code != http.StatusNotFound {
		t.Fatalf("missing item: code=%d", rr.Code)
	}
	if rr, _ := get("/api/images/abc"); rr.Code != http.StatusNotFound {
		t.Fatalf("bad id: code=%d", rr.Code)
	}

	patch := func(path string, body string) (*httptest.ResponseRecorder, ImageItem) {
		req := httptest.NewRequest(http.MethodPatch, path, strings.NewReader(body))
		rr := httptest.NewRecorder()
		h.ServeHTTP(rr, req)
		var item ImageItem
		_ = json.Unmarshal(rr.Body.Bytes(), &item)
		return rr, item
	}
	rr, item = patch("/api/images/1", `{"title":"Mine","tags":["cat","holiday"]}`)
	if rr.Code != http.StatusOK || item.Title != "Mine" || !reflect.DeepEqual(item.Tags, []string{"cat", "holiday"}) {
		t.Fatalf("patch: code=%d body=%s", rr.Code, rr.Body.String())
	}
	if rr, _ := patch("/api/images/1", `{"tags":"cat"}`); rr.Code != http.StatusBadRequest {
		t.Fatalf("invalid patch: code=%d", rr.Code)
	}
	if rr, _ := patch("/api/images/999", `{"title":"x"}`); rr.Code != http.StatusNotFound {
		t.Fatalf("patch missing: code=%d", rr.Code)
	}
	// Persisted, and the annotator list stays separate.
	var served, user, removed string
	if err := dbConn.QueryRow(`SELECT tags_json, user_tags_json, removed_tags_json FROM images WHERE id = 1`).Scan(&served, &user, &removed); err != nil {
		t.Fatal(err)
	}
	if served != `["cat","holiday"]` || user != `["holiday"]` || removed != `["blurry"]` {
		t.Fatalf("stored tags: served=%s user=%s removed=%s", served, user, removed)
	}
}

func TestToggleNSFWCountsAsManualEdit(t *testing.T) {
	dbConn := setupImagesDB(t)
	if _, err := dbConn.Exec(`UPDATE images SET tags_json = '["cat"]', annotator_tags_json = '["cat"]' WHERE id = 1`); err != nil {
		t.Fatalf("seed: %v", err)
	}
	isNSFW, err := ToggleNSFW(context.Background(), dbConn, 1)
	if err != nil || !isNSFW {
		t.Fatalf("toggle on: nsfw=%v err=%v", isNSFW, err)
	}
	var served, user string
	if err := dbConn.QueryRow(`SELECT tags_json, user_tags_json FROM images WHERE id = 1`).Scan(&served, &user); err != nil {
		t.Fatal(err)
	}
	if served != `["cat","nsfw"]` || user != `["nsfw"]` {
		t.Fatalf("after toggle on: served=%s user=%s", served, user)
	}
	if isNSFW, err := ToggleNSFW(context.Background(), dbConn, 1); err != nil || isNSFW {
		t.Fatalf("toggle off: nsfw=%v err=%v", isNSFW, err)
	}
	if err := dbConn.QueryRow(`SELECT tags_json, user_tags_json FROM images WHERE id = 1`).Scan(&served, &user); err != nil {
		t.Fatal(err)
	}
	if served != `["cat"]` || user != `[]` {
		t.Fatalf("after toggle off: served=%s user=%s", served, user)
	}
}

// Re-annotating must not drop manual edits from the served columns while
// the job is pending: a user NSFW flag has to keep filtering meanwhile.
func TestReannotateKeepsManualEditsServed(t *testing.T) {
	dbConn := setupImagesDB(t)
	if _, err := dbConn.Exec(`
UPDATE images SET title = 'Mine', user_title = 'Mine', annotator_title = 'Theirs',
  tags_json = '["cat","nsfw"]', annotator_tags_json = '["cat"]', user_tags_json = '["nsfw"]'
WHERE id = 1`); err != nil {
		t.Fatalf("seed: %v", err)
	}
	h := NewHandler(&Handler{DB: dbConn, ModelID: 1})
	req := httptest.NewRequest(http.MethodPost, "/api/images/1/reannotate", nil)
	rr := httptest.NewRecorder()
	h.ServeHTTP(rr, req)
	if rr.Code != http.StatusAccepted {
		t.Fatalf("status: got=%d body=%s", rr.Code, rr.Body.String())
	}
	var title, tags string
	if err := dbConn.QueryRow(`SELECT title, tags_json FROM images WHERE id = 1`).Scan(&title, &tags); err != nil {
		t.Fatal(err)
	}
	if title != "Mine" || tags != `["nsfw"]` {
		t.Fatalf("served during re-annotation: title=%q tags=%s", title, tags)
	}
}

func TestListImagesReportsAnnotationState(t *testing.T) {
	dbConn := setupImagesDB(t)
	if _, err := dbConn.Exec(`
INSERT INTO index_jobs(kind, image_id, model_id, state) VALUES ('annotate_image', 1, 1, 'leased'), ('annotate_image', 2, 1, 'pending');
UPDATE images SET description = 'Text.', annotation_updated_at = '2026-09-22 09:00:00' WHERE id = 3;
`); err != nil {
		t.Fatalf("seed: %v", err)
	}
	h := NewHandler(&Handler{DB: dbConn, ModelID: 1})
	req := httptest.NewRequest(http.MethodGet, "/api/images?limit=10", nil)
	rr := httptest.NewRecorder()
	h.ServeHTTP(rr, req)
	var resp ListResponse
	if err := json.Unmarshal(rr.Body.Bytes(), &resp); err != nil {
		t.Fatalf("decode: %v (%d %s)", err, rr.Code, rr.Body.String())
	}
	states := map[int64]string{}
	updated := map[int64]string{}
	for _, item := range resp.Images {
		states[item.ImageID] = item.AnnotationState
		updated[item.ImageID] = item.AnnotationUpdatedAt
	}
	if states[1] != "annotating" || states[2] != "queued" || states[3] != "done" || updated[3] != "2026-09-22 09:00:00" {
		t.Fatalf("annotation states: %v updated: %v", states, updated)
	}
}

func TestRandomRecentOrderAndRanks(t *testing.T) {
	dbConn := setupImagesDB(t)
	h := NewHandler(&Handler{DB: dbConn, ModelID: 1})
	for _, recent := range []string{"1", "1,2", "1,2,3"} {
		t.Run(recent, func(t *testing.T) {
			request := func(extra string) []ImageItem {
				t.Helper()
				rr := httptest.NewRecorder()
				h.ServeHTTP(rr, httptest.NewRequest(http.MethodGet, "/api/images?order=random&seed=7&recent_ids="+recent+"&"+extra, nil))
				if rr.Code != 200 {
					t.Fatalf("status %d: %s", rr.Code, rr.Body.String())
				}
				var response ListResponse
				if err := json.Unmarshal(rr.Body.Bytes(), &response); err != nil {
					t.Fatal(err)
				}
				if response.Total != 3 {
					t.Fatalf("total = %d", response.Total)
				}
				return response.Images
			}
			full := request("limit=20")
			if len(full) != 3 {
				t.Fatalf("missing seen fallback: %v", full)
			}
			for i, item := range full {
				if item.RandomRank == nil {
					t.Fatal("random rank missing")
				}
				if item.Recent != strings.Contains(recent, fmt.Sprint(item.ImageID)) {
					t.Fatalf("wrong recent status: %+v", item)
				}
				if i > 0 {
					prev := full[i-1]
					if prev.Recent && !item.Recent || prev.Recent == item.Recent && *prev.RandomRank > *item.RandomRank {
						t.Fatalf("wrong order: %v", full)
					}
				}
			}
			first, rest := request("limit=1"), request("limit=20&offset=1")
			if !reflect.DeepEqual(append(first, rest...), full) {
				t.Fatal("pagination changed order")
			}
		})
	}
}

func TestItemRoutesRejectNonpositiveIDs(t *testing.T) {
	conn := setupImagesDB(t)
	h := NewHandler(&Handler{DB: conn, ModelID: 1})
	for _, id := range []string{"0", "-1"} {
		for _, route := range []struct{ method, suffix string }{{http.MethodGet, ""}, {http.MethodDelete, ""}, {http.MethodPatch, ""}, {http.MethodPost, "/reannotate"}, {http.MethodPost, "/toggle-nsfw"}} {
			rr := httptest.NewRecorder()
			h.ServeHTTP(rr, httptest.NewRequest(route.method, "/api/images/"+id+route.suffix, nil))
			want := http.StatusBadRequest
			if route.method == http.MethodGet {
				want = http.StatusNotFound
			}
			if rr.Code != want {
				t.Errorf("%s %s%s: status=%d body=%s", route.method, id, route.suffix, rr.Code, rr.Body.String())
			}
		}
	}
}

func TestListImagesTimestampOrderAcrossPages(t *testing.T) {
	dbConn := setupImagesDB(t)
	if _, err := dbConn.Exec(`
INSERT INTO images(id, sha256, original_name, storage_path, mime_type, width, height) VALUES (10, 'extra', 'ten.jpg', 'images/ten', 'image/jpeg', 10, 10);
UPDATE images SET created_at = CASE id
 WHEN 1 THEN '2030-01-01 00:00:00' ELSE '2020-01-01 00:00:00' END;
`); err != nil {
		t.Fatalf("seed timestamps: %v", err)
	}
	h := NewHandler(&Handler{DB: dbConn, ModelID: 1})
	for _, order := range []string{"", "newest"} {
		t.Run("order="+order, func(t *testing.T) {
			first := imageIDsForRequest(t, h, "/api/images?limit=2&offset=0&order="+order)
			second := imageIDsForRequest(t, h, "/api/images?limit=2&offset=2&order="+order)
			// Older IDs can have newer upload times; equal times use numeric IDs.
			if got, want := append(first, second...), []int64{1, 10, 3, 2}; !reflect.DeepEqual(got, want) {
				t.Fatalf("paged timestamp order: got=%v want=%v", got, want)
			}
		})
	}
}
