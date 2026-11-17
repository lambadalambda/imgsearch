package search

import (
	"encoding/json"
	"fmt"
	"imgsearch/internal/vectorindex"
	"net/http"
	"net/http/httptest"
	"testing"
)

func TestTextSearchFindsEligibleMediaBeyondInitialCandidates(t *testing.T) {
	for _, filter := range []string{"media=images", "tags=needle"} {
		t.Run(filter, func(t *testing.T) {
			db := setupSearchDB(t)
			_, err := db.Exec(`WITH RECURSIVE n(id) AS (VALUES(3) UNION ALL SELECT id+1 FROM n WHERE id<204)
INSERT INTO images(id,sha256,original_name,storage_path,mime_type,width,height,tags_json)
SELECT id,'recall-'||id,'image.jpg','images/'||id,'image/jpeg',10,10,CASE WHEN id=204 THEN '["needle"]' ELSE '[]' END FROM n`)
			if err != nil {
				t.Fatal(err)
			}
			if filter == "media=images" {
				_, err = db.Exec(`INSERT INTO videos(id,sha256,original_name,storage_path,mime_type,duration_ms,width,height,frame_count) VALUES(7,'recall-video','video.mp4','videos/recall','video/mp4',1000,10,10,201);
INSERT INTO video_frames(video_id,image_id,frame_index,timestamp_ms) SELECT 7,id,id,1000 FROM images WHERE id BETWEEN 3 AND 203`)
				if err != nil {
					t.Fatal(err)
				}
			}
			hits := make([]vectorindex.SearchHit, 0, 202)
			for id := int64(3); id <= 204; id++ {
				hits = append(hits, vectorindex.SearchHit{ImageID: id, ModelID: 1, Distance: float64(id) / 1000})
			}
			h := NewHandler(&Handler{DB: db, ModelID: 1, Embedder: &fakeEmbedder{textVec: []float32{1, 0}}, Index: &fakeIndex{hits: hits}})
			rr := httptest.NewRecorder()
			h.ServeHTTP(rr, httptest.NewRequest(http.MethodGet, fmt.Sprintf("/api/search/text?q=needle&limit=1&%s", filter), nil))
			var out SearchResponse
			if err := json.Unmarshal(rr.Body.Bytes(), &out); err != nil {
				t.Fatal(err)
			}
			if rr.Code != http.StatusOK || len(out.Results) != 1 || out.Results[0].ImageID != 204 {
				t.Fatalf("status=%d results=%+v body=%s", rr.Code, out.Results, rr.Body.String())
			}
		})
	}
}

func TestTextSearchMissingTagBeyondSQLiteVariableLimit(t *testing.T) {
	db := setupSearchDB(t)
	_, err := db.Exec(`WITH RECURSIVE n(id) AS (VALUES(3) UNION ALL SELECT id+1 FROM n WHERE id<33003)
INSERT INTO images(id,sha256,original_name,storage_path,mime_type,width,height)
SELECT id,'wide-'||id,'image.jpg','images/'||id,'image/jpeg',10,10 FROM n`)
	if err != nil {
		t.Fatal(err)
	}
	hits := make([]vectorindex.SearchHit, 0, 33001)
	for id := int64(3); id <= 33003; id++ {
		hits = append(hits, vectorindex.SearchHit{ImageID: id, ModelID: 1, Distance: float64(id) / 100000})
	}
	h := NewHandler(&Handler{DB: db, ModelID: 1, Embedder: &fakeEmbedder{textVec: []float32{1, 0}}, Index: &fakeIndex{hits: hits}})
	rr := httptest.NewRecorder()
	h.ServeHTTP(rr, httptest.NewRequest(http.MethodGet, "/api/search/text?q=missing&tags=absent&limit=1", nil))
	if rr.Code != http.StatusOK {
		t.Fatalf("status=%d body=%s", rr.Code, rr.Body.String())
	}
	var out SearchResponse
	if err := json.Unmarshal(rr.Body.Bytes(), &out); err != nil {
		t.Fatal(err)
	}
	if len(out.Results) != 0 {
		t.Fatalf("results=%+v", out.Results)
	}
}
