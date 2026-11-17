package transcribecpp

import (
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func TestRealTranscribeCPPVideo(t *testing.T) {
	if os.Getenv("RUN_TRANSCRIBE_CPP_INTEGRATION") != "1" {
		t.Skip("set RUN_TRANSCRIBE_CPP_INTEGRATION=1 after building CLI and downloading whisper-tiny")
	}
	root, err := filepath.Abs("../../..")
	if err != nil {
		t.Fatal(err)
	}
	r := Recognizer{CLIPath: filepath.Join(root, "deps/transcribe.cpp/build/bin/transcribe-cli"), ModelPath: filepath.Join(root, "models/transcribe.cpp/whisper-tiny-Q8_0.gguf"), Backend: "cpu"}
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Minute)
	defer cancel()
	got, err := r.TranscribeVideo(ctx, filepath.Join(root, "deps/transcribe.cpp/samples/jfk.wav"))
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(strings.ToLower(got.Text), "country") {
		t.Fatalf("unexpected JFK transcript: %q", got.Text)
	}
}
