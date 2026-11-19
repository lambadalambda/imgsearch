package search

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"mime/multipart"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"testing"

	"imgsearch/internal/vectorindex"
)

func negativeBlendRequest(t *testing.T, positive, negative int, fields map[string][]string) *http.Request {
	t.Helper()
	body := &bytes.Buffer{}
	mw := multipart.NewWriter(body)
	for role, count := range map[string]int{"file": positive, "negative_file": negative} {
		for i := 0; i < count; i++ {
			part, err := mw.CreateFormFile(role, "query.png")
			if err != nil {
				t.Fatal(err)
			}
			if _, err := part.Write([]byte("\x89PNG\r\n\x1a\n")); err != nil {
				t.Fatal(err)
			}
		}
	}
	for key, values := range fields {
		for _, value := range values {
			if err := mw.WriteField(key, value); err != nil {
				t.Fatal(err)
			}
		}
	}
	if err := mw.Close(); err != nil {
		t.Fatal(err)
	}
	r := httptest.NewRequest(http.MethodPost, "/api/search/by-image", body)
	r.Header.Set("Content-Type", mw.FormDataContentType())
	return r
}

func TestSearchByImageNegativeDirection(t *testing.T) {
	for _, tc := range []struct {
		name               string
		positive, negative int
		fields             map[string][]string
		images             [][]float32
		want               []float32
	}{
		{"direction", 1, 1, nil, [][]float32{{9, 0}, {0, 4}}, []float32{0.8944272, -0.4472136}},
		{"unequal group sizes", 2, 1, nil, [][]float32{{3, 0}, {7, 0}, {0, 4}}, []float32{0.8944272, -0.4472136}},
		{"aligned negative remains nonzero", 1, 1, nil, [][]float32{{3, 0}, {8, 0}}, []float32{1, 0}},
		{"equal negative group", 1, 2, nil, [][]float32{{9, 0}, {0, 4}, {8, 0}}, []float32{0.8773552, -0.4798415}},
		{"text with negative ID", 0, 0, map[string][]string{"text": {"blue"}, "negative_image_id": {"1"}}, nil, []float32{-0.4472136, 0.8944272}},
		{"text only positive", 0, 1, map[string][]string{"text": {"blue"}, "text_weight": {"0"}}, [][]float32{{9, 0}}, []float32{-0.4472136, 0.8944272}},
		{"mixed IDs and uploads", 1, 1, map[string][]string{"image_id": {"1"}, "negative_image_id": {"2"}}, [][]float32{{3, 0}, {0, 7}}, []float32{0.8944272, -0.4472136}},
		{"text and image group", 1, 1, map[string][]string{"text": {"blue"}}, [][]float32{{9, 0}, {0, 4}}, []float32{0.959683, 0.2810846}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			db := setupSearchDB(t)
			if _, err := db.Exec(`INSERT INTO image_embeddings(image_id,model_id,dim,vector_blob) VALUES (1,1,2,?),(2,1,2,?)`, vectorindex.FloatsToBlob([]float32{10, 0}), vectorindex.FloatsToBlob([]float32{0, 2})); err != nil {
				t.Fatal(err)
			}
			e := &blendEmbedder{images: tc.images, fakeEmbedder: fakeEmbedder{textVec: []float32{0, 5}}}
			idx := &fakeIndex{}
			dir := t.TempDir()
			h := NewHandler(&Handler{DB: db, ModelID: 1, DataDir: dir, Embedder: e, Index: idx})
			rr := httptest.NewRecorder()
			h.ServeHTTP(rr, negativeBlendRequest(t, tc.positive, tc.negative, tc.fields))
			if rr.Code != 200 {
				t.Fatalf("status=%d body=%s", rr.Code, rr.Body)
			}
			if len(idx.searchVec) != len(tc.want) {
				t.Fatalf("vector=%v", idx.searchVec)
			}
			for i, v := range tc.want {
				if math.Abs(float64(idx.searchVec[i]-v)) > 1e-6 {
					t.Fatalf("vector=%v want=%v", idx.searchVec, tc.want)
				}
			}
			assertQueryCleanup(t, dir, e.paths)
		})
	}
}

func TestSearchByImageNegativeValidation(t *testing.T) {
	for _, tc := range []struct {
		name               string
		positive, negative int
		fields             map[string][]string
		sql                string
		status             int
	}{
		{name: "negative only", negative: 1, status: 400},
		{name: "blank text", negative: 1, fields: map[string][]string{"text": {"  "}}, status: 400},
		{name: "combined limit", positive: 4, negative: 5, status: 400},
		{name: "combined ID limit", positive: 7, negative: 1, fields: map[string][]string{"negative_image_id": {"2"}}, status: 400},
		{name: "duplicate negatives", positive: 1, fields: map[string][]string{"negative_image_id": {"2", "2"}}, status: 400},
		{name: "cross role", fields: map[string][]string{"image_id": {"2"}, "negative_image_id": {"2"}}, status: 400},
		{name: "bad ID", positive: 1, fields: map[string][]string{"negative_image_id": {"0"}}, status: 400},
		{name: "missing", positive: 1, fields: map[string][]string{"negative_image_id": {"99"}}, status: 404},
		{name: "hidden", positive: 1, fields: map[string][]string{"negative_image_id": {"2"}}, sql: `UPDATE images SET tags_json='["nsfw"]' WHERE id=2`, status: 404},
		{name: "hidden video sibling", positive: 1, fields: map[string][]string{"negative_image_id": {"2"}}, sql: `INSERT INTO videos(id,sha256,original_name,storage_path,mime_type,duration_ms,width,height,frame_count) VALUES (7,'v','v.mp4','v','video/mp4',1000,100,100,2); INSERT INTO video_frames(video_id,image_id,frame_index,timestamp_ms) VALUES (7,1,0,0),(7,2,1,1000); UPDATE images SET tags_json='["nsfw"]' WHERE id=1`, status: 404},
		{name: "active model missing", positive: 1, fields: map[string][]string{"negative_image_id": {"1"}}, status: 409},
	} {
		t.Run(tc.name, func(t *testing.T) {
			db := setupSearchDB(t)
			if _, err := db.Exec(`INSERT INTO image_embeddings(image_id,model_id,dim,vector_blob) VALUES (2,1,2,?)`, vectorindex.FloatsToBlob([]float32{0, 1})); err != nil {
				t.Fatal(err)
			}
			if tc.sql != "" {
				if _, err := db.Exec(tc.sql); err != nil {
					t.Fatal(err)
				}
			}
			idx := &fakeIndex{}
			e := &fakeEmbedder{imgVec: []float32{1, 0}}
			h := NewHandler(&Handler{DB: db, ModelID: 1, DataDir: t.TempDir(), Embedder: e, Index: idx})
			rr := httptest.NewRecorder()
			h.ServeHTTP(rr, negativeBlendRequest(t, tc.positive, tc.negative, tc.fields))
			if rr.Code != tc.status || idx.searchCalls != 0 {
				t.Fatalf("status=%d want=%d calls=%d body=%s", rr.Code, tc.status, idx.searchCalls, rr.Body)
			}
		})
	}
}

func TestSearchByImageNegativeInvalidVectors(t *testing.T) {
	for _, tc := range []struct {
		name   string
		images [][]float32
		cancel bool
	}{
		{"zero positive", [][]float32{{0, 0}, {0, 1}}, false},
		{"zero negative", [][]float32{{1, 0}, {0, 0}}, false},
		{"cancelled negative group", [][]float32{{1, 0}, {0, 1}, {0, -1}}, false},
		{"dimensions", [][]float32{{1, 0}, {1}}, false},
		{"cancel request", [][]float32{{1, 0}, {0, 1}}, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			e := &blendEmbedder{images: tc.images}
			idx := &fakeIndex{}
			dir := t.TempDir()
			r := negativeBlendRequest(t, 1, len(tc.images)-1, nil)
			if tc.cancel {
				ctx, cancel := context.WithCancel(r.Context())
				defer cancel()
				r = r.WithContext(ctx)
				e.afterImage = func() {
					if len(e.paths) == 2 {
						cancel()
					}
				}
			}
			h := NewHandler(&Handler{DB: setupSearchDB(t), ModelID: 1, DataDir: dir, Embedder: e, Index: idx})
			rr := httptest.NewRecorder()
			h.ServeHTTP(rr, r)
			if rr.Code != 500 || idx.searchCalls != 0 {
				t.Fatalf("status=%d calls=%d body=%s", rr.Code, idx.searchCalls, rr.Body)
			}
			assertQueryCleanup(t, dir, e.paths)
		})
	}
}

func TestSearchByImageNegativeMediaExclusion(t *testing.T) {
	for _, video := range []bool{false, true} {
		t.Run(fmt.Sprint(video), func(t *testing.T) {
			db := setupSearchDB(t)
			if video {
				if _, err := db.Exec(`INSERT INTO videos(id,sha256,original_name,storage_path,mime_type,duration_ms,width,height,frame_count) VALUES (7,'v','v.mp4','v','video/mp4',1000,100,100,2); INSERT INTO video_frames(video_id,image_id,frame_index,timestamp_ms) VALUES (7,1,0,0),(7,2,1,1000); INSERT INTO images(id,sha256,original_name,storage_path,mime_type,width,height) VALUES (3,'c','c.jpg','c','image/jpeg',100,100); INSERT INTO videos(id,sha256,original_name,storage_path,mime_type,duration_ms,width,height,frame_count) VALUES (8,'other','other.mp4','other','video/mp4',1000,100,100,1); INSERT INTO video_frames(video_id,image_id,frame_index,timestamp_ms) VALUES (8,3,0,0)`); err != nil {
					t.Fatal(err)
				}
			}
			if _, err := db.Exec(`INSERT INTO image_embeddings(image_id,model_id,dim,vector_blob) VALUES (1,1,2,?)`, vectorindex.FloatsToBlob([]float32{0, 1})); err != nil {
				t.Fatal(err)
			}
			want := int64(2)
			if video {
				want = 3
			}
			idx := &fakeIndex{hits: []vectorindex.SearchHit{{ImageID: 2, ModelID: 1}, {ImageID: 1, ModelID: 1}, {ImageID: want, ModelID: 1}}}
			if !video {
				idx.hits = idx.hits[1:]
			}
			h := NewHandler(&Handler{DB: db, ModelID: 1, DataDir: t.TempDir(), Embedder: &fakeEmbedder{imgVec: []float32{1, 0}}, Index: idx})
			r := negativeBlendRequest(t, 1, 0, map[string][]string{"negative_image_id": {"1"}})
			r.URL.RawQuery = "limit=1&include_nsfw=true"
			rr := httptest.NewRecorder()
			h.ServeHTTP(rr, r)
			if rr.Code != 200 {
				t.Fatalf("status=%d body=%s", rr.Code, rr.Body)
			}
			var resp SearchResponse
			if err := json.Unmarshal(rr.Body.Bytes(), &resp); err != nil {
				t.Fatal(err)
			}
			if len(resp.Results) != 1 || resp.Results[0].ImageID != want {
				t.Fatalf("results=%+v", resp.Results)
			}
			if video && (resp.Results[0].MediaType != "video" || resp.Results[0].VideoID != 8) {
				t.Fatalf("unrelated video missing: %+v", resp.Results)
			}
		})
	}
}

func TestSearchByImageNegativeUploadByteLimit(t *testing.T) {
	for _, extra := range []int{0, 1} {
		t.Run(fmt.Sprint(extra), func(t *testing.T) {
			multipartDir := t.TempDir()
			t.Setenv("TMPDIR", multipartDir)
			body := &bytes.Buffer{}
			mw := multipart.NewWriter(body)
			for i, role := range []string{"file", "negative_file"} {
				part, err := mw.CreateFormFile(role, "query.png")
				if err != nil {
					t.Fatal(err)
				}
				image := make([]byte, int(MaxQueryImageBytes)/2+i*extra)
				copy(image, []byte("\x89PNG\r\n\x1a\n"))
				if _, err := part.Write(image); err != nil {
					t.Fatal(err)
				}
			}
			if err := mw.Close(); err != nil {
				t.Fatal(err)
			}
			r := httptest.NewRequest(http.MethodPost, "/api/search/by-image", body)
			r.Header.Set("Content-Type", mw.FormDataContentType())
			idx := &fakeIndex{}
			dir := t.TempDir()
			h := NewHandler(&Handler{DB: setupSearchDB(t), ModelID: 1, DataDir: dir, Embedder: &fakeEmbedder{imgVec: []float32{1, 0}}, Index: idx})
			rr := httptest.NewRecorder()
			h.ServeHTTP(rr, r)
			want := 200
			if extra > 0 {
				want = 413
			}
			if rr.Code != want {
				t.Fatalf("status=%d want=%d body=%s", rr.Code, want, rr.Body)
			}
			if extra > 0 && idx.searchCalls != 0 {
				t.Fatal("oversized upload reached search")
			}
			assertQueryCleanup(t, dir, nil)
			assertNegativeMultipartCleanup(t, multipartDir)
		})
	}
}

func assertNegativeMultipartCleanup(t *testing.T, dir string) {
	t.Helper()
	files, err := filepath.Glob(filepath.Join(dir, "multipart-*"))
	if err != nil || len(files) != 0 {
		t.Errorf("multipart leftovers=%v err=%v", files, err)
	}
}

func TestSearchByImageNegativeUploadFailureCleanup(t *testing.T) {
	for _, unsupported := range []bool{true, false} {
		t.Run(fmt.Sprint(unsupported), func(t *testing.T) {
			multipartDir := t.TempDir()
			t.Setenv("TMPDIR", multipartDir)
			body := &bytes.Buffer{}
			mw := multipart.NewWriter(body)
			positive := make([]byte, 9<<20) // Force multipart disk spill before the negative fails.
			copy(positive, []byte("\x89PNG\r\n\x1a\n"))
			negative := []byte("\x89PNG\r\n\x1a\n")
			if unsupported {
				negative = []byte("not an image")
			}
			for i, role := range []string{"file", "negative_file"} {
				part, err := mw.CreateFormFile(role, "query.png")
				if err != nil {
					t.Fatal(err)
				}
				content := positive
				if i == 1 {
					content = negative
				}
				if _, err := part.Write(content); err != nil {
					t.Fatal(err)
				}
			}
			if err := mw.Close(); err != nil {
				t.Fatal(err)
			}
			r := httptest.NewRequest(http.MethodPost, "/api/search/by-image", body)
			r.Header.Set("Content-Type", mw.FormDataContentType())
			e := &blendEmbedder{images: [][]float32{{1, 0}, {0, 1}}}
			e.afterImage = func() {
				if len(e.paths) == 2 {
					e.imageErr = errors.New("negative embedding failed")
				}
			}
			idx := &fakeIndex{}
			dir := t.TempDir()
			h := NewHandler(&Handler{DB: setupSearchDB(t), ModelID: 1, DataDir: dir, Embedder: e, Index: idx})
			rr := httptest.NewRecorder()
			h.ServeHTTP(rr, r)
			want, calls := 500, 2
			if unsupported {
				want, calls = 400, 1
			}
			if rr.Code != want || idx.searchCalls != 0 || len(e.paths) != calls {
				t.Fatalf("status=%d want=%d search calls=%d image calls=%d body=%s", rr.Code, want, idx.searchCalls, len(e.paths), rr.Body)
			}
			assertQueryCleanup(t, dir, e.paths)
			assertNegativeMultipartCleanup(t, multipartDir)
		})
	}
}
