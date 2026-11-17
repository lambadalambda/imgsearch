package main

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"testing"

	"imgsearch/internal/transcribe"
)

type testTranscriberFunc func(context.Context, string) (transcribe.Transcript, error)

func (f testTranscriberFunc) TranscribeVideo(ctx context.Context, path string) (transcribe.Transcript, error) {
	return f(ctx, path)
}

func TestTranscriptionSelectionIsCapturedForEachJob(t *testing.T) {
	selected := "whisper-tiny"
	var used []string
	r := &transcriptionResolver{
		loadModel: func(context.Context) (string, error) { return selected, nil },
		cliPath:   "/bin/sh",
		buildCPP: func(_ context.Context, model string) (transcribe.VideoTranscriber, error) {
			used = append(used, model)
			selected = "whisper-small" // A concurrent settings save cannot change this job.
			return testTranscriberFunc(func(context.Context, string) (transcribe.Transcript, error) {
				return transcribe.Transcript{Text: model}, nil
			}), nil
		},
	}
	for _, want := range []string{"whisper-tiny", "whisper-small"} {
		got, err := r.TranscribeVideo(context.Background(), "video")
		if err != nil || got.Text != want {
			t.Fatalf("got %+v, %v; want %s", got, err, want)
		}
	}
	if len(used) != 2 {
		t.Fatalf("models=%v", used)
	}
}

func TestTranscriptionAvailabilityDoesNotLoadModels(t *testing.T) {
	selected := "whisper-tiny"
	r := &transcriptionResolver{loadModel: func(context.Context) (string, error) { return selected, nil }, cliPath: filepath.Join(t.TempDir(), "not-installed")}
	if ok, err := r.Available(context.Background()); ok || err != nil {
		t.Fatalf("missing CLI: %v %v", ok, err)
	}
	r.cliPath = "/bin/sh"
	if ok, err := r.Available(context.Background()); !ok || err != nil {
		t.Fatalf("installed CLI: %v %v", ok, err)
	}
	selected = "parakeet-onnx"
	if ok, err := r.Available(context.Background()); ok || err != nil {
		t.Fatalf("unconfigured ONNX: %v %v", ok, err)
	}
	if _, err := r.TranscribeVideo(context.Background(), "video"); !errors.Is(err, transcribe.ErrUnavailable) {
		t.Fatalf("got %v", err)
	}
	calls := 0
	r.buildLegacy = func(context.Context) (transcribe.VideoTranscriber, error) {
		calls++
		return testTranscriberFunc(func(context.Context, string) (transcribe.Transcript, error) {
			return transcribe.Transcript{Text: "legacy"}, nil
		}), nil
	}
	if ok, err := r.Available(context.Background()); !ok || err != nil || calls != 0 {
		t.Fatalf("legacy readiness: %v %v calls=%d", ok, err, calls)
	}
	for range 2 {
		got, err := r.TranscribeVideo(context.Background(), "video")
		if err != nil || got.Text != "legacy" {
			t.Fatalf("got %+v %v", got, err)
		}
	}
	if calls != 1 {
		t.Fatalf("legacy loads=%d", calls)
	}
}

func TestTranscribeCPPConfiguration(t *testing.T) {
	cfg, err := parseRuntimeConfig([]string{"-transcribe-cpp-cli", "/custom/cli", "-transcribe-cpp-model-dir", "/models/asr", "-transcribe-cpp-backend", "cpu"}, func(string) string { return "" })
	if err != nil || cfg.TranscribeCPPCLI != "/custom/cli" || cfg.TranscribeCPPModelDir != "/models/asr" || cfg.TranscribeCPPBackend != "cpu" {
		t.Fatalf("config=%+v error=%v", cfg, err)
	}
	if _, err := parseRuntimeConfig([]string{"-transcribe-cpp-backend", "invalid"}, os.Getenv); err == nil {
		t.Fatal("invalid backend accepted")
	}
}
