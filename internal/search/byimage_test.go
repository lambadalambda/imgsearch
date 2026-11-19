package search

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"mime/multipart"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"runtime"
	"testing"

	"imgsearch/internal/vectorindex"
)

func queryImageRequest(t *testing.T, path string, content []byte) *http.Request {
	t.Helper()
	body := &bytes.Buffer{}
	mw := multipart.NewWriter(body)
	fw, err := mw.CreateFormFile("file", "query.jpg")
	if err != nil {
		t.Fatal(err)
	}
	if _, err := fw.Write(content); err != nil {
		t.Fatal(err)
	}
	_ = mw.Close()
	req := httptest.NewRequest(http.MethodPost, path, body)
	req.Header.Set("Content-Type", mw.FormDataContentType())
	return req
}

func TestSearchByImageEmbedsUploadWithoutStoringIt(t *testing.T) {
	dbConn := setupSearchDB(t)
	dataDir := t.TempDir()
	index := &fakeIndex{hits: []vectorindex.SearchHit{
		{ImageID: 2, ModelID: 1, Distance: 0.2},
		{ImageID: 1, ModelID: 1, Distance: 0.4},
	}}
	h := NewHandler(&Handler{DB: dbConn, ModelID: 1, DataDir: dataDir, Embedder: &fakeEmbedder{imgVec: []float32{0.5, 0.5}}, Index: index})

	_, thisFile, _, _ := runtime.Caller(0)
	jpeg, err := os.ReadFile(filepath.Join(filepath.Dir(thisFile), "..", "..", "fixtures", "images", "cat_1.jpg"))
	if err != nil {
		t.Fatal(err)
	}
	var before int
	if err := dbConn.QueryRow(`SELECT COUNT(*) FROM images`).Scan(&before); err != nil {
		t.Fatal(err)
	}
	rr := httptest.NewRecorder()
	h.ServeHTTP(rr, queryImageRequest(t, "/api/search/by-image?limit=1", jpeg))
	if rr.Code != http.StatusOK {
		t.Fatalf("status: got=%d body=%s", rr.Code, rr.Body.String())
	}
	var resp SearchResponse
	if err := json.Unmarshal(rr.Body.Bytes(), &resp); err != nil {
		t.Fatal(err)
	}
	if len(resp.Results) != 1 || resp.Results[0].ImageID != 2 || resp.Results[0].Distance != 0.2 {
		t.Fatalf("results: %+v", resp.Results)
	}
	if index.searchCalls != 1 || len(index.searchVec) != 2 || index.searchVec[0] != 0.5 {
		t.Fatalf("expected the image embedding to drive the search, got calls=%d vec=%v", index.searchCalls, index.searchVec)
	}
	// Nothing persisted, and the spooled query file is gone.
	var count int
	if err := dbConn.QueryRow(`SELECT COUNT(*) FROM images`).Scan(&count); err != nil {
		t.Fatal(err)
	}
	if count != before {
		t.Fatalf("expected the library untouched (%d rows), got %d", before, count)
	}
	leftovers, _ := filepath.Glob(filepath.Join(dataDir, "tmp", "query-*"))
	if len(leftovers) != 0 {
		t.Fatalf("query temp files left behind: %v", leftovers)
	}
}

func TestSearchByImageRejectsBadInput(t *testing.T) {
	dbConn := setupSearchDB(t)
	h := NewHandler(&Handler{DB: dbConn, ModelID: 1, DataDir: t.TempDir(), Embedder: &fakeEmbedder{imgVec: []float32{1}}, Index: &fakeIndex{}})

	rr := httptest.NewRecorder()
	h.ServeHTTP(rr, queryImageRequest(t, "/api/search/by-image", []byte("this is not an image")))
	if rr.Code != http.StatusBadRequest {
		t.Fatalf("text payload: got=%d body=%s", rr.Code, rr.Body.String())
	}
	rr = httptest.NewRecorder()
	h.ServeHTTP(rr, httptest.NewRequest(http.MethodGet, "/api/search/by-image", nil))
	if rr.Code != http.StatusMethodNotAllowed {
		t.Fatalf("get: got=%d", rr.Code)
	}
	req := httptest.NewRequest(http.MethodPost, "/api/search/by-image", bytes.NewReader([]byte("nope")))
	req.Header.Set("Content-Type", "multipart/form-data; boundary=x")
	rr = httptest.NewRecorder()
	h.ServeHTTP(rr, req)
	if rr.Code != http.StatusBadRequest {
		t.Fatalf("broken multipart: got=%d", rr.Code)
	}
}

type blendEmbedder struct {
	fakeEmbedder
	images     [][]float32
	paths      []string
	imageErr   error
	afterImage func()
	afterText  func()
}

func (e *blendEmbedder) EmbedImage(_ context.Context, path string) ([]float32, error) {
	e.paths = append(e.paths, path)
	if e.afterImage != nil {
		e.afterImage()
	}
	if e.imageErr != nil {
		return nil, e.imageErr
	}
	return e.images[len(e.paths)-1], nil
}

func (e *blendEmbedder) EmbedText(ctx context.Context, text string) ([]float32, error) {
	if e.afterText != nil {
		e.afterText()
	}
	return e.fakeEmbedder.EmbedText(ctx, text)
}

func blendRequest(t *testing.T, images [][]byte, fields map[string]string, ids ...string) *http.Request {
	t.Helper()
	body := &bytes.Buffer{}
	mw := multipart.NewWriter(body)
	for _, image := range images {
		part, err := mw.CreateFormFile("file", "query.png")
		if err != nil {
			t.Fatal(err)
		}
		if _, err := part.Write(image); err != nil {
			t.Fatal(err)
		}
	}
	for _, id := range ids {
		if err := mw.WriteField("image_id", id); err != nil {
			t.Fatal(err)
		}
	}
	for key, value := range fields {
		if err := mw.WriteField(key, value); err != nil {
			t.Fatal(err)
		}
	}
	if err := mw.Close(); err != nil {
		t.Fatal(err)
	}
	r := httptest.NewRequest(http.MethodPost, "/api/search/by-image", body)
	r.Header.Set("Content-Type", mw.FormDataContentType())
	return r
}

func TestSearchByImageBlendVector(t *testing.T) {
	png := []byte("\x89PNG\r\n\x1a\n")
	for _, tc := range []struct {
		name      string
		images    [][]float32
		fields    map[string]string
		want      []float32
		textCalls int
	}{
		{"mean normalizes inputs", [][]float32{{3, 0}, {0, 9}}, nil, []float32{0.70710678, 0.70710678}, 0},
		{"default blend", [][]float32{{3, 0}, {0, 9}}, map[string]string{"text": "blue"}, []float32{0.38268343, 0.92387953}, 1},
		{"zero weight", [][]float32{{3, 0}}, map[string]string{"text": "blue", "text_weight": "0"}, []float32{1, 0}, 1},
		{"one weight", [][]float32{{3, 0}}, map[string]string{"text": "blue", "text_weight": "1"}, []float32{0, 1}, 1},
		{"quarter weight", [][]float32{{3, 0}}, map[string]string{"text": "blue", "text_weight": "0.25"}, []float32{0.9486833, 0.31622777}, 1},
		{"no text preserves single vector", [][]float32{{3, 0}}, map[string]string{"text_weight": "1"}, []float32{3, 0}, 0},
		{"blank text", [][]float32{{3, 0}}, map[string]string{"text": "  "}, []float32{3, 0}, 0},
		{"eight images", [][]float32{{1, 0}, {1, 0}, {1, 0}, {1, 0}, {1, 0}, {1, 0}, {1, 0}, {1, 0}}, nil, []float32{1, 0}, 0},
	} {
		t.Run(tc.name, func(t *testing.T) {
			e := &blendEmbedder{images: tc.images, fakeEmbedder: fakeEmbedder{textVec: []float32{0, 5}}}
			idx := &fakeIndex{}
			dir := t.TempDir()
			db := setupSearchDB(t)
			h := NewHandler(&Handler{DB: db, ModelID: 1, DataDir: dir, Embedder: e, Index: idx})
			images := make([][]byte, len(tc.images))
			for i := range images {
				images[i] = png
			}
			rr := httptest.NewRecorder()
			h.ServeHTTP(rr, blendRequest(t, images, tc.fields))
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
			if len(e.prompts()) != tc.textCalls {
				t.Fatalf("text calls=%v", e.prompts())
			}
			assertQueryCleanup(t, dir, e.paths)
			var count int
			if err := db.QueryRow(`SELECT COUNT(*) FROM images`).Scan(&count); err != nil || count != 2 {
				t.Fatalf("library changed: count=%d err=%v", count, err)
			}
		})
	}
}

func assertQueryCleanup(t *testing.T, dir string, paths []string) {
	t.Helper()
	for _, path := range paths {
		if _, err := os.Stat(path); !os.IsNotExist(err) {
			t.Errorf("query file remains: %s (%v)", path, err)
		}
	}
	files, _ := filepath.Glob(filepath.Join(dir, "tmp", "query-*"))
	if len(files) > 0 {
		t.Errorf("query files remain: %v", files)
	}
}

func TestSearchByImageBlendFailures(t *testing.T) {
	png := []byte("\x89PNG\r\n\x1a\n")
	for _, tc := range []struct {
		name     string
		images   [][]byte
		vectors  [][]float32
		text     []float32
		fields   map[string]string
		status   int
		cancel   bool
		embedErr bool
	}{
		{name: "no images", status: 400},
		{name: "too many", images: [][]byte{png, png, png, png, png, png, png, png, png}, status: 400},
		{name: "bad second file", images: [][]byte{png, []byte("bad")}, vectors: [][]float32{{1, 0}}, status: 400},
		{name: "empty", images: [][]byte{png}, vectors: [][]float32{nil}, status: 500},
		{name: "zero", images: [][]byte{png}, vectors: [][]float32{{0, 0}}, status: 500},
		{name: "nan", images: [][]byte{png}, vectors: [][]float32{{float32(math.NaN())}}, status: 500},
		{name: "infinite", images: [][]byte{png}, vectors: [][]float32{{float32(math.Inf(1))}}, status: 500},
		{name: "dimensions", images: [][]byte{png, png}, vectors: [][]float32{{1, 0}, {1}}, status: 500},
		{name: "opposite images", images: [][]byte{png, png}, vectors: [][]float32{{1, 0}, {-1, 0}}, status: 500},
		{name: "text dimensions", images: [][]byte{png}, vectors: [][]float32{{1, 0}}, text: []float32{1}, fields: map[string]string{"text": "blue"}, status: 500},
		{name: "zero text", images: [][]byte{png}, vectors: [][]float32{{1, 0}}, text: []float32{0, 0}, fields: map[string]string{"text": "blue"}, status: 500},
		{name: "nonfinite text", images: [][]byte{png}, vectors: [][]float32{{1, 0}}, text: []float32{0, float32(math.Inf(1))}, fields: map[string]string{"text": "blue"}, status: 500},
		{name: "opposite text", images: [][]byte{png}, vectors: [][]float32{{1, 0}}, text: []float32{-1, 0}, fields: map[string]string{"text": "blue"}, status: 500},
		{name: "text error", images: [][]byte{png}, vectors: [][]float32{{1, 0}}, fields: map[string]string{"text": "fail"}, status: 500},
		{name: "image error", images: [][]byte{png}, embedErr: true, status: 500},
		{name: "cancelled", images: [][]byte{png, png}, vectors: [][]float32{{1, 0}, {0, 1}}, cancel: true, status: 500},
	} {
		t.Run(tc.name, func(t *testing.T) {
			dir := t.TempDir()
			idx := &fakeIndex{}
			e := &blendEmbedder{images: tc.vectors, fakeEmbedder: fakeEmbedder{textVec: tc.text, textErrByPrompt: map[string]error{"fail": errors.New("failed")}}}
			if tc.embedErr {
				e.imageErr = errors.New("failed")
			}
			r := blendRequest(t, tc.images, tc.fields)
			if tc.cancel {
				ctx, cancel := context.WithCancel(r.Context())
				defer cancel()
				r = r.WithContext(ctx)
				e.afterImage = cancel
			}
			db := setupSearchDB(t)
			h := NewHandler(&Handler{DB: db, ModelID: 1, DataDir: dir, Embedder: e, Index: idx})
			rr := httptest.NewRecorder()
			h.ServeHTTP(rr, r)
			if rr.Code != tc.status {
				t.Errorf("status=%d want=%d body=%s", rr.Code, tc.status, rr.Body)
			}
			if idx.searchCalls != 0 {
				t.Errorf("index called on failure")
			}
			assertQueryCleanup(t, dir, e.paths)
		})
	}
	for _, weight := range []string{"", "bad", "NaN", "+Inf", "-Inf", "-0.1", "1.1"} {
		t.Run("weight "+weight, func(t *testing.T) {
			dir := t.TempDir()
			e := &blendEmbedder{images: [][]float32{{1}}}
			idx := &fakeIndex{}
			h := NewHandler(&Handler{DB: setupSearchDB(t), DataDir: dir, Embedder: e, Index: idx})
			rr := httptest.NewRecorder()
			h.ServeHTTP(rr, blendRequest(t, [][]byte{png}, map[string]string{"text_weight": weight}))
			if rr.Code != 400 {
				t.Errorf("status=%d", rr.Code)
			}
			if len(e.paths) != 0 || idx.searchCalls != 0 {
				t.Error("invalid weight reached embedding/search")
			}
			assertQueryCleanup(t, dir, e.paths)
		})
	}
}

func TestSearchByImageUploadLimitsAndCleanup(t *testing.T) {
	for _, size := range []int{int(MaxQueryImageBytes), int(MaxQueryImageBytes) + 1, int(MaxQueryImageBytes) + (2 << 20)} {
		t.Run(fmt.Sprint(size), func(t *testing.T) {
			multipartDir := t.TempDir()
			t.Setenv("TMPDIR", multipartDir)
			image := make([]byte, size/2)
			copy(image, []byte("\x89PNG\r\n\x1a\n"))
			other := make([]byte, size-len(image))
			copy(other, image)
			dir := t.TempDir()
			idx := &fakeIndex{}
			e := &blendEmbedder{images: [][]float32{{1}, {1}}}
			h := NewHandler(&Handler{DB: setupSearchDB(t), DataDir: dir, Embedder: e, Index: idx})
			rr := httptest.NewRecorder()
			h.ServeHTTP(rr, blendRequest(t, [][]byte{image, other}, nil))
			want := 413
			if size == int(MaxQueryImageBytes) {
				want = 200
			}
			if rr.Code != want {
				t.Errorf("status=%d want=%d body=%s", rr.Code, want, rr.Body)
			}
			if want != 200 && (len(e.paths) > 0 || idx.searchCalls > 0) {
				t.Error("oversize upload reached embedding/search")
			}
			assertQueryCleanup(t, dir, e.paths)
			files, err := os.ReadDir(multipartDir)
			if err != nil || len(files) > 0 {
				t.Errorf("multipart leftovers=%v err=%v", files, err)
			}
		})
	}
}

func TestSearchByImageBlendNSFW(t *testing.T) {
	db := setupSearchDB(t)
	if _, err := db.Exec(`UPDATE images SET tags_json='["nsfw"]' WHERE id=2`); err != nil {
		t.Fatal(err)
	}
	idx := &fakeIndex{hits: []vectorindex.SearchHit{{ImageID: 2, ModelID: 1, Distance: 0.1}, {ImageID: 1, ModelID: 1, Distance: 0.2}}}
	h := NewHandler(&Handler{DB: db, DataDir: t.TempDir(), ModelID: 1, Embedder: &fakeEmbedder{imgVec: []float32{1, 0}, textVec: []float32{0, 1}}, Index: idx})
	for _, include := range []bool{false, true} {
		r := blendRequest(t, [][]byte{[]byte("\x89PNG\r\n\x1a\n")}, map[string]string{"text": "blue"})
		r.URL.RawQuery = fmt.Sprintf("limit=1&include_nsfw=%t", include)
		rr := httptest.NewRecorder()
		h.ServeHTTP(rr, r)
		var resp SearchResponse
		if rr.Code != 200 {
			t.Fatalf("status=%d body=%s", rr.Code, rr.Body)
		}
		if err := json.Unmarshal(rr.Body.Bytes(), &resp); err != nil {
			t.Fatal(err)
		}
		want := int64(1)
		if include {
			want = 2
		}
		if len(resp.Results) != 1 || resp.Total != 1 || resp.Results[0].ImageID != want || resp.Debug == nil {
			t.Fatalf("response=%+v", resp)
		}
	}
}

func TestSearchByImageCancellationCleanup(t *testing.T) {
	for _, stage := range []string{"before embedding", "after text"} {
		t.Run(stage, func(t *testing.T) {
			e := &blendEmbedder{images: [][]float32{{1, 0}}, fakeEmbedder: fakeEmbedder{textVec: []float32{0, 1}}}
			idx := &fakeIndex{}
			dir := t.TempDir()
			r := blendRequest(t, [][]byte{[]byte("\x89PNG\r\n\x1a\n")}, map[string]string{"text": "blue"})
			ctx, cancel := context.WithCancel(r.Context())
			defer cancel()
			r = r.WithContext(ctx)
			if stage == "before embedding" {
				cancel()
			} else {
				e.afterText = cancel
			}
			h := NewHandler(&Handler{DB: setupSearchDB(t), DataDir: dir, Embedder: e, Index: idx})
			rr := httptest.NewRecorder()
			h.ServeHTTP(rr, r)
			if rr.Code != 500 || idx.searchCalls != 0 {
				t.Fatalf("status=%d search calls=%d", rr.Code, idx.searchCalls)
			}
			if stage == "before embedding" && len(e.paths) > 0 {
				t.Error("cancelled request reached embedder")
			}
			assertQueryCleanup(t, dir, e.paths)
		})
	}
}

func TestSearchByImageSpilledFailureCleanup(t *testing.T) {
	image := make([]byte, 9<<20)
	copy(image, []byte("\x89PNG\r\n\x1a\n"))
	for _, failure := range []string{"bad second image", "invalid weight", "broken multipart"} {
		t.Run(failure, func(t *testing.T) {
			multipartDir := t.TempDir()
			t.Setenv("TMPDIR", multipartDir)
			fields := map[string]string{}
			if failure == "invalid weight" {
				fields["text_weight"] = "NaN"
			}
			r := blendRequest(t, [][]byte{image, []byte("bad")}, fields)
			if failure == "broken multipart" {
				body, err := io.ReadAll(r.Body)
				if err != nil {
					t.Fatal(err)
				}
				r.Body = io.NopCloser(bytes.NewReader(body[:len(body)-20]))
			}
			dir := t.TempDir()
			e := &blendEmbedder{images: [][]float32{{1}}}
			idx := &fakeIndex{}
			h := NewHandler(&Handler{DB: setupSearchDB(t), DataDir: dir, Embedder: e, Index: idx})
			rr := httptest.NewRecorder()
			h.ServeHTTP(rr, r)
			if rr.Code != 400 || idx.searchCalls != 0 {
				t.Fatalf("status=%d calls=%d body=%s", rr.Code, idx.searchCalls, rr.Body)
			}
			assertQueryCleanup(t, dir, e.paths)
			files, err := os.ReadDir(multipartDir)
			if err != nil || len(files) > 0 {
				t.Errorf("multipart leftovers=%v err=%v", files, err)
			}
		})
	}
}
