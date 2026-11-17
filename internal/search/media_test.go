package search

import (
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"imgsearch/internal/vectorindex"
)

func TestTextSearchMediaFilter(t *testing.T) {
	conn := setupSearchDB(t)
	if _, err := conn.Exec(`
INSERT INTO videos(id, sha256, original_name, storage_path, mime_type, duration_ms, width, height, frame_count)
VALUES (7, 'frames', 'frames.mp4', 'videos/frames', 'video/mp4', 8000, 720, 1280, 2),
       (8, 'speech', 'speech.mp4', 'videos/speech', 'video/mp4', 8000, 720, 1280, 0);
INSERT INTO video_frames(video_id, image_id, frame_index, timestamp_ms)
VALUES (7, 1, 0, 1000), (7, 2, 1, 5000);
INSERT INTO images(id, sha256, original_name, storage_path, mime_type, width, height)
VALUES (3, 'coffee', 'coffee.jpg', 'images/coffee', 'image/jpeg', 100, 100);
INSERT INTO video_transcript_embeddings(video_id, model_id, dim, vector_blob)
VALUES (8, 1, 2, ?);
`, vectorindex.FloatsToBlob([]float32{0.6, 0.8})); err != nil {
		t.Fatal(err)
	}
	h := NewHandler(&Handler{
		DB: conn, ModelID: 1, Embedder: &fakeEmbedder{textVec: []float32{1, 0}},
		Index: &fakeIndex{hits: []vectorindex.SearchHit{
			{ImageID: 1, ModelID: 1, Distance: 0.1},
			{ImageID: 2, ModelID: 1, Distance: 0.2},
			{ImageID: 3, ModelID: 1, Distance: 0.3},
		}},
	})
	for _, tc := range []struct{ media, want string }{
		{"", "video:7,image:3"}, {"all", "video:7,image:3"},
		{"images", "image:3"}, {"videos", "video:7,video:8"},
	} {
		t.Run("media="+tc.media, func(t *testing.T) {
			rr := httptest.NewRecorder()
			h.ServeHTTP(rr, httptest.NewRequest(http.MethodGet, "/api/search/text?q=coffee&limit=2&media="+tc.media, nil))
			if rr.Code != http.StatusOK {
				t.Fatalf("status=%d body=%s", rr.Code, rr.Body.String())
			}
			var resp SearchResponse
			if err := json.Unmarshal(rr.Body.Bytes(), &resp); err != nil {
				t.Fatal(err)
			}
			var keys []string
			for _, result := range resp.Results {
				id := result.ImageID
				if result.MediaType == "video" {
					id = result.VideoID
				}
				keys = append(keys, fmt.Sprintf("%s:%d", result.MediaType, id))
			}
			if got := strings.Join(keys, ","); got != tc.want {
				t.Fatalf("got %q, want %q", got, tc.want)
			}
		})
	}
	rr := httptest.NewRecorder()
	h.ServeHTTP(rr, httptest.NewRequest(http.MethodGet, "/api/search/text?q=coffee&media=invalid", nil))
	if rr.Code != http.StatusBadRequest {
		t.Fatalf("invalid media: status=%d, want 400", rr.Code)
	}
}
