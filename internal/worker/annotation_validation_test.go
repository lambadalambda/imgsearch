package worker

import (
	"context"
	"fmt"
	"strings"
	"testing"
	"time"

	"imgsearch/internal/annotation"
	"imgsearch/internal/embedder"
)

// Parse at the provider boundary, as the real annotators do.
type jsonResponseAnnotator struct {
	*fakeAnnotator
	raw string
}

func (*jsonResponseAnnotator) VideoMode() string { return "direct_frames" }
func (a *jsonResponseAnnotator) AnnotateImageWithOptions(context.Context, string, embedder.ImageAnnotationOptions) (embedder.ImageAnnotation, error) {
	r, err := annotation.Parse(a.raw)
	return r.ImageAnnotation(), err
}
func (a *jsonResponseAnnotator) AnnotateVideo(context.Context, embedder.VideoAnnotationInput) (embedder.VideoAnnotation, error) {
	r, err := annotation.Parse(a.raw)
	return r.VideoAnnotation(), err
}

func TestRejectedReannotationPreservesMetadataAndRetries(t *testing.T) {
	for _, media := range []string{"image", "video"} {
		for _, raw := range []string{`{}`, `null`, `{"error":"model unavailable"}`} {
			t.Run(media+"/"+raw, func(t *testing.T) {
				q, conn := setupQueueTest(t)
				q.RetryBaseDelay = time.Second
				if _, err := conn.Exec(`DELETE FROM index_jobs;
INSERT INTO videos(id,sha256,original_name,storage_path,mime_type,duration_ms,width,height,frame_count)
VALUES(1,'video','clip.mp4','videos/video','video/mp4',1000,10,10,1);
`); err != nil {
					t.Fatal(err)
				}
				if media == "video" {
					if _, err := conn.Exec(`INSERT INTO video_frames(video_id,image_id,frame_index,timestamp_ms) VALUES(1,1,0,0)`); err != nil {
						t.Fatal(err)
					}
				}
				table := media + "s"
				if _, err := conn.Exec(`UPDATE ` + table + ` SET title='Old title',summary='Old summary',description='Old description',tags_json='["nsfw","old"]',user_title='Manual title',user_tags_json='["manual"]',removed_tags_json='["removed"]',annotation_updated_at='2025-01-01',reannotate_requested=1 WHERE id=1`); err != nil {
					t.Fatal(err)
				}
				if _, err := conn.Exec(fmt.Sprintf(`INSERT INTO index_jobs(id,kind,%s_id,model_id,state) VALUES(2,?,1,1,'pending')`, media), "annotate_"+media); err != nil {
					t.Fatal(err)
				}
				q.Annotator = &jsonResponseAnnotator{fakeAnnotator: &fakeAnnotator{}, raw: raw}
				processed, err := q.ProcessOne(context.Background(), "worker")
				if err != nil || !processed {
					t.Fatalf("processed=%v err=%v", processed, err)
				}
				var title, summary, description, tags, userTitle, userTags, removed, updated string
				var requested int
				if err := conn.QueryRow(`SELECT title,summary,description,tags_json,user_title,user_tags_json,removed_tags_json,annotation_updated_at,reannotate_requested FROM `+table+` WHERE id=1`).Scan(&title, &summary, &description, &tags, &userTitle, &userTags, &removed, &updated, &requested); err != nil {
					t.Fatal(err)
				}
				if title != "Old title" || summary != "Old summary" || description != "Old description" || tags != `["nsfw","old"]` || userTitle != "Manual title" || userTags != `["manual"]` || removed != `["removed"]` || updated != "2025-01-01" || requested != 1 {
					t.Errorf("metadata changed: %q %q %q %q %q %q %q %q requested=%d", title, summary, description, tags, userTitle, userTags, removed, updated, requested)
				}
				var state, lastError string
				var attempts int
				var scheduled bool
				if err := conn.QueryRow(`SELECT state,attempts,COALESCE(last_error,''),run_after IS NOT NULL FROM index_jobs WHERE id=2`).Scan(&state, &attempts, &lastError, &scheduled); err != nil {
					t.Fatal(err)
				}
				if state != "pending" || attempts != 1 || !scheduled || !strings.Contains(lastError, "annotation") {
					t.Errorf("retry state=%s attempts=%d scheduled=%v error=%q", state, attempts, scheduled, lastError)
				}
			})
		}
	}
}
