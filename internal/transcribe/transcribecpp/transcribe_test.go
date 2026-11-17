package transcribecpp

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func TestRecognizerUsesTextOutputAndPrivateWAV(t *testing.T) {
	dir := t.TempDir()
	cli := filepath.Join(dir, "fake cli")
	if err := os.WriteFile(cli, []byte(`#!/bin/sh
while [ "$#" -gt 0 ]; do
  case "$1" in
    -o) out=$2; shift 2;;
    -m) test "$2" = 'model with spaces.gguf' || exit 2; shift 2;;
    *) last=$1; shift;;
  esac
done
test "$(dd if="$last" bs=1 count=4 2>/dev/null)" = RIFF || exit 3
printf 'diagnostic log, not a transcript\n'
printf ' Hello coffee. \n' > "$out"
printf '%s' "$last" > "`+dir+`/wav-path"
`), 0700); err != nil {
		t.Fatal(err)
	}
	r := Recognizer{CLIPath: cli, ModelPath: "model with spaces.gguf", extractAudio: func(context.Context, string) ([]float32, error) { return []float32{0, 0.5, -0.5}, nil }}
	got, err := r.TranscribeVideo(context.Background(), "input.mp4")
	if err != nil || got.Text != "Hello coffee." {
		t.Fatalf("transcript=%+v error=%v", got, err)
	}
	wav, err := os.ReadFile(filepath.Join(dir, "wav-path"))
	if err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(string(wav)); !os.IsNotExist(err) {
		t.Fatalf("temporary audio was not removed: %v", err)
	}
}

func TestRecognizerPreservesAudioError(t *testing.T) {
	want := errors.New("audio extraction failed")
	r := Recognizer{extractAudio: func(context.Context, string) ([]float32, error) { return nil, want }}
	_, err := r.TranscribeVideo(context.Background(), "input")
	if !errors.Is(err, want) {
		t.Fatalf("got %v, want %v", err, want)
	}
}

func TestRecognizerCancelsCLI(t *testing.T) {
	cli := filepath.Join(t.TempDir(), "cli")
	if err := os.WriteFile(cli, []byte("#!/bin/sh\nexec sleep 30\n"), 0700); err != nil {
		t.Fatal(err)
	}
	r := Recognizer{CLIPath: cli, extractAudio: func(context.Context, string) ([]float32, error) { return []float32{0}, nil }}
	ctx, cancel := context.WithTimeout(context.Background(), 50*time.Millisecond)
	defer cancel()
	_, err := r.TranscribeVideo(ctx, "input")
	if !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("got %v, want deadline", err)
	}
}

func TestRecognizerReportsCLIError(t *testing.T) {
	cli := filepath.Join(t.TempDir(), "cli")
	if err := os.WriteFile(cli, []byte("#!/bin/sh\nprintf 'unsupported model' >&2\nexit 1\n"), 0700); err != nil {
		t.Fatal(err)
	}
	r := Recognizer{CLIPath: cli, extractAudio: func(context.Context, string) ([]float32, error) { return []float32{0}, nil }}
	_, err := r.TranscribeVideo(context.Background(), "input")
	if err == nil || !strings.Contains(err.Error(), "unsupported model") {
		t.Fatalf("got %v", err)
	}
}
