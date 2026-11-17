package settings

import (
	"context"
	"fmt"
	"net/http"
	"testing"

	"imgsearch/internal/transcribe/catalog"
)

func TestTranscriptionModelValidation(t *testing.T) {
	for _, model := range []string{"", "parakeet-onnx", "whisper-tiny", "whisper-small", "parakeet-tdt-0.6b-v3", "qwen3-asr-0.6b", " WHISPER-SMALL ", "disabled", "whisper-large"} {
		t.Run(model, func(t *testing.T) {
			s := DefaultAnnotation()
			s.TranscriptionModel = model
			s = s.Normalized()
			invalid := model == "disabled"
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

func TestTranscriptionCatalogAcceptancePersistenceAndAPI(t *testing.T) {
	db := openTestDB(t)
	h := newTestHandler(t, &Handler{DB: db})
	models := append([]catalog.Model{{ID: "parakeet-onnx", Name: "Parakeet ONNX"}}, catalog.Models()...)
	for _, m := range models {
		rec, out := do(t, h, http.MethodPut, "/api/settings", fmt.Sprintf(`{"annotation":{"backend":"native","transcription_model":%q}}`, m.ID))
		if rec.Code != http.StatusOK {
			t.Fatalf("PUT %s: %d %s", m.ID, rec.Code, rec.Body.String())
		}
		stored, err := LoadAnnotation(context.Background(), db)
		if err != nil || stored.TranscriptionModel != m.ID {
			t.Fatalf("stored %s = %+v, %v", m.ID, stored, err)
		}
		entries, ok := out["transcription_models"].([]any)
		if !ok || len(entries) != len(models) {
			t.Fatalf("catalog response = %v", out["transcription_models"])
		}
	}
	rec, out := do(t, h, http.MethodGet, "/api/settings", "")
	if rec.Code != http.StatusOK {
		t.Fatalf("GET: %d", rec.Code)
	}
	entries := out["transcription_models"].([]any)
	for i, entry := range entries {
		got := entry.(map[string]any)
		want := models[i]
		if got["id"] != want.ID || got["name"] != want.Name || got["size_bytes"] != float64(want.SizeBytes) {
			t.Fatalf("entry = %v, want %+v", got, want)
		}
	}
	for _, id := range []string{"silero-vad-v6.2", "lang-id-voxlingua107-ecapa", "diar_streaming_sortformer_4spk-v2.1"} {
		rec, _ := do(t, h, http.MethodPut, "/api/settings", fmt.Sprintf(`{"annotation":{"backend":"native","transcription_model":%q}}`, id))
		if rec.Code != http.StatusBadRequest {
			t.Fatalf("non-ASR %s: %d", id, rec.Code)
		}
	}
}
