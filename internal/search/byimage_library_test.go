package search

import (
	"database/sql"
	"fmt"
	"net/http/httptest"
	"strings"
	"testing"

	"imgsearch/internal/vectorindex"
)

func TestSearchByImageLibraryBlend(t *testing.T) {
	png := []byte("\x89PNG\r\n\x1a\n")
	for _, tc := range []struct {
		name   string
		ids    []string
		files  int
		fields map[string]string
		want   []float32
	}{
		{name: "single stored vector", ids: []string{"1"}, want: []float32{3, 0}},
		{name: "stored group", ids: []string{"1", "2"}, want: []float32{0.70710678, 0.70710678}},
		{name: "mixed equal weight", ids: []string{"1"}, files: 1, want: []float32{0.70710678, 0.70710678}},
		{name: "stored text controls", ids: []string{"1"}, fields: map[string]string{"text": "blue", "text_weight": "0.25"}, want: []float32{0.9486833, 0.31622777}},
		{name: "combined eight", ids: []string{"1"}, files: 7, want: []float32{0.14142136, 0.98994949}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			db := setupSearchDB(t)
			if _, err := db.Exec(`INSERT INTO image_embeddings(image_id, model_id, dim, vector_blob) VALUES (1,1,2,?), (2,1,2,?)`, vectorindex.FloatsToBlob([]float32{3, 0}), vectorindex.FloatsToBlob([]float32{0, 9})); err != nil {
				t.Fatal(err)
			}
			e := &blendEmbedder{fakeEmbedder: fakeEmbedder{textVec: []float32{0, 5}}}
			images := make([][]byte, tc.files)
			for i := range images {
				images[i] = png
				e.images = append(e.images, []float32{0, 9})
			}
			idx := &fakeIndex{}
			dir := t.TempDir()
			h := NewHandler(&Handler{DB: db, ModelID: 1, DataDir: dir, Embedder: e, Index: idx})
			rr := httptest.NewRecorder()
			h.ServeHTTP(rr, blendRequest(t, images, tc.fields, tc.ids...))
			if rr.Code != 200 {
				t.Fatalf("status=%d body=%s", rr.Code, rr.Body)
			}
			assertVectorClose(t, idx.searchVec, tc.want, 1e-6)
			if len(e.paths) != tc.files {
				t.Fatalf("image inference calls=%d want=%d", len(e.paths), tc.files)
			}
			assertQueryCleanup(t, dir, e.paths)
		})
	}
}

// seedVideoFrameHits adds video 7 with 20 frames and returns index hits that
// rank all its frames above images 1 and 2.
func seedVideoFrameHits(t *testing.T, db *sql.DB) []vectorindex.SearchHit {
	t.Helper()
	if _, err := db.Exec(`INSERT INTO videos(id,sha256,original_name,storage_path,mime_type,duration_ms,width,height,frame_count) VALUES (7,'v','v.mp4','v','video/mp4',1000,100,100,20)`); err != nil {
		t.Fatal(err)
	}
	var hits []vectorindex.SearchHit
	for i := int64(0); i < 20; i++ {
		id := 100 + i
		if _, err := db.Exec(`INSERT INTO images(id,sha256,original_name,storage_path,mime_type,width,height) VALUES (?,?,'f.jpg','f','image/jpeg',100,100);
INSERT INTO video_frames(video_id,image_id,frame_index,timestamp_ms) VALUES (7,?,?,?)`, id, fmt.Sprint("f", id), id, i, i*50); err != nil {
			t.Fatal(err)
		}
		hits = append(hits, vectorindex.SearchHit{ImageID: id, ModelID: 1, Distance: 0.01 * float64(i)})
	}
	return append(hits, vectorindex.SearchHit{ImageID: 1, ModelID: 1, Distance: 0.5}, vectorindex.SearchHit{ImageID: 2, ModelID: 1, Distance: 0.6})
}

// Frames of one video collapse into one result, so a fixed candidate window
// can return a short page although the index has more matches.
func TestSearchByImageWidensPastVideoFrames(t *testing.T) {
	db := setupSearchDB(t)
	if _, err := db.Exec(`INSERT INTO image_embeddings(image_id, model_id, dim, vector_blob) VALUES (2,1,2,?)`, vectorindex.FloatsToBlob([]float32{0, 9})); err != nil {
		t.Fatal(err)
	}
	h := NewHandler(&Handler{DB: db, ModelID: 1, DataDir: t.TempDir(), Embedder: &blendEmbedder{}, Index: &fakeIndex{hits: seedVideoFrameHits(t, db)}})
	for _, include := range []bool{true, false} {
		r := blendRequest(t, nil, nil, "2")
		r.URL.RawQuery = fmt.Sprintf("limit=3&include_nsfw=%t", include)
		rr := httptest.NewRecorder()
		h.ServeHTTP(rr, r)
		if rr.Code != 200 || !strings.Contains(rr.Body.String(), `"total":3`) {
			t.Fatalf("include_nsfw=%t: want 3 results, status=%d body=%s", include, rr.Code, rr.Body)
		}
	}
}

func TestSimilarSearchWidensPastVideoFrames(t *testing.T) {
	db := setupSearchDB(t)
	h := NewHandler(&Handler{DB: db, ModelID: 1, Index: &fakeIndex{similarHits: seedVideoFrameHits(t, db)}})
	for _, include := range []bool{true, false} {
		rr := httptest.NewRecorder()
		h.ServeHTTP(rr, httptest.NewRequest("GET", fmt.Sprintf("/api/search/similar?image_id=1&limit=3&include_nsfw=%t", include), nil))
		// The anchor (image 1), the video and image 2.
		if rr.Code != 200 || !strings.Contains(rr.Body.String(), `"total":3`) {
			t.Fatalf("include_nsfw=%t: want 3 results, status=%d body=%s", include, rr.Code, rr.Body)
		}
	}
}

func TestSearchByImageLibraryReferences(t *testing.T) {
	for _, tc := range []struct {
		name    string
		ids     []string
		sql     string
		include bool
		files   int
		status  int
		message string
	}{
		{name: "empty", ids: []string{""}, status: 400},
		{name: "zero", ids: []string{"0"}, status: 400},
		{name: "negative", ids: []string{"-1"}, status: 400},
		{name: "fraction", ids: []string{"1.5"}, status: 400},
		{name: "overflow", ids: []string{"9223372036854775808"}, status: 400},
		{name: "duplicate", ids: []string{"1", "01"}, status: 400},
		{name: "missing", ids: []string{"999"}, status: 404},
		{name: "no embedding", ids: []string{"1"}, status: 409, message: "active model"},
		{name: "other model only", ids: []string{"2"}, sql: `UPDATE image_embeddings SET model_id=2`, status: 409, message: "active model"},
		{name: "hidden", ids: []string{"2"}, sql: `UPDATE images SET tags_json='["nsfw"]' WHERE id=2`, status: 404},
		{name: "hidden without embedding", ids: []string{"1"}, sql: `UPDATE images SET tags_json='["nsfw"]' WHERE id=1`, status: 404},
		{name: "include hidden", ids: []string{"2"}, sql: `UPDATE images SET tags_json='["nsfw"]' WHERE id=2`, include: true, status: 200},
		{name: "hidden video", ids: []string{"2"}, sql: `INSERT INTO videos(id,sha256,original_name,storage_path,mime_type,duration_ms,width,height,frame_count,tags_json) VALUES (1,'v','v.mp4','v','video/mp4',1000,100,100,1,'["nsfw"]'); INSERT INTO video_frames(video_id,image_id,frame_index,timestamp_ms) VALUES (1,2,0,0)`, status: 404},
		{name: "hidden sibling frame", ids: []string{"2"}, sql: `INSERT INTO videos(id,sha256,original_name,storage_path,mime_type,duration_ms,width,height,frame_count) VALUES (1,'v','v.mp4','v','video/mp4',1000,100,100,2); INSERT INTO video_frames(video_id,image_id,frame_index,timestamp_ms) VALUES (1,2,0,0),(1,1,1,1000); UPDATE images SET tags_json='["nsfw"]' WHERE id=1`, status: 404},
		{name: "combined nine", ids: []string{"2"}, files: 8, status: 400},
		{name: "nine ids", ids: []string{"1", "2", "3", "4", "5", "6", "7", "8", "9"}, status: 400},
	} {
		t.Run(tc.name, func(t *testing.T) {
			db := setupSearchDB(t)
			if _, err := db.Exec(`INSERT INTO image_embeddings(image_id, model_id, dim, vector_blob) VALUES (2,1,2,?)`, vectorindex.FloatsToBlob([]float32{0, 9})); err != nil {
				t.Fatal(err)
			}
			if tc.sql != "" {
				if _, err := db.Exec(tc.sql); err != nil {
					t.Fatal(err)
				}
			}
			e := &blendEmbedder{imageErr: fmt.Errorf("unexpected inference")}
			idx := &fakeIndex{}
			h := NewHandler(&Handler{DB: db, ModelID: 1, DataDir: t.TempDir(), Embedder: e, Index: idx})
			images := make([][]byte, tc.files)
			for i := range images {
				images[i] = []byte("\x89PNG\r\n\x1a\n")
			}
			r := blendRequest(t, images, nil, tc.ids...)
			r.URL.RawQuery = fmt.Sprintf("include_nsfw=%t", tc.include)
			rr := httptest.NewRecorder()
			h.ServeHTTP(rr, r)
			if rr.Code != tc.status || !strings.Contains(rr.Body.String(), tc.message) {
				t.Fatalf("status=%d want=%d body=%s", rr.Code, tc.status, rr.Body)
			}
			if len(e.paths) != 0 || (tc.status != 200 && idx.searchCalls != 0) {
				t.Fatal("invalid reference reached inference/search")
			}
		})
	}
}
