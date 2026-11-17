package transcribecpp

import (
	"testing"

	"imgsearch/internal/transcribe/catalog"
)

func TestModelByIDUsesCatalog(t *testing.T) {
	for _, want := range catalog.Models() {
		got, ok := ModelByID(want.ID)
		if !ok || got.ID != want.ID || got.FileName != want.FileName || got.URL != want.URL {
			t.Fatalf("ModelByID(%q) = %+v, %v", want.ID, got, ok)
		}
	}
	if _, ok := ModelByID("silero-vad-v6.2"); ok {
		t.Fatal("VAD accepted as transcription model")
	}
}
