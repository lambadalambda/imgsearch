package settings

import (
	"context"
	"fmt"
	"net/http"
	"testing"
)

func TestTranscriptionModelValidation(t *testing.T) {
	for _, model := range []string{"", "parakeet-onnx", "whisper-tiny", "whisper-small", "parakeet-tdt-0.6b-v3", "qwen3-asr-0.6b", " WHISPER-SMALL ", "disabled", "whisper-large"} {
		t.Run(model, func(t *testing.T) {
			s := DefaultAnnotation()
			s.TranscriptionModel = model
			s = s.Normalized()
			invalid := model == "disabled" || model == "whisper-large"
			if err := s.Validate(); (err != nil) != invalid {
				t.Fatalf("Validate(%q) = %v", model, err)
			}
			if model == "" && s.TranscriptionModel != "parakeet-onnx" {
				t.Fatalf("missing model = %q", s.TranscriptionModel)
			}
		})
	}
	if got := DefaultAnnotation().TranscriptionModel; got != "parakeet-onnx" {
		t.Fatalf("default = %q", got)
	}
}

func TestTranscriptionModelPersistenceAndPartialPUT(t *testing.T) {
	db := openTestDB(t)
	h := newTestHandler(t, &Handler{DB: db})
	for _, body := range []string{
		`{"annotation":{"backend":"native","transcription_model":"whisper-small"}}`,
		`{"annotation":{"backend":"native","video_frame_count":8}}`,
	} {
		rec, out := do(t, h, http.MethodPut, "/api/settings", body)
		if rec.Code != http.StatusOK {
			t.Fatalf("PUT: %d %s", rec.Code, rec.Body.String())
		}
		if got := out["annotation"].(map[string]any)["transcription_model"]; got != "whisper-small" {
			t.Fatalf("view model = %v", got)
		}
	}
	stored, err := LoadAnnotation(context.Background(), db)
	if err != nil || stored.TranscriptionModel != "whisper-small" {
		t.Fatalf("stored = %+v, %v", stored, err)
	}
	for _, model := range []string{"disabled", "unknown"} {
		rec, _ := do(t, h, http.MethodPut, "/api/settings", fmt.Sprintf(`{"annotation":{"backend":"native","transcription_model":%q}}`, model))
		if rec.Code != http.StatusBadRequest {
			t.Fatalf("invalid model: %d %s", rec.Code, rec.Body.String())
		}
	}
}

func TestLegacyTranscriptionModel(t *testing.T) {
	db := openTestDB(t)
	_, err := db.Exec(`INSERT INTO settings(key, value_json, updated_at) VALUES('annotation', '{"backend":"native","native_variant":"e4b"}', datetime('now'))`)
	if err != nil {
		t.Fatal(err)
	}
	stored, err := LoadAnnotation(context.Background(), db)
	if err != nil || stored.TranscriptionModel != "parakeet-onnx" {
		t.Fatalf("legacy = %+v, %v", stored, err)
	}
	if got := (AnnotationSettings{}).View().TranscriptionModel; got != "parakeet-onnx" {
		t.Fatalf("legacy view = %q", got)
	}
}
