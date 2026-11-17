// Package transcribecpp runs the pinned transcribe.cpp CLI in a separate process.
// Its ggml runtime must not be linked into the llama.cpp process.
package transcribecpp

import (
	"bytes"
	"context"
	"encoding/binary"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"

	"imgsearch/internal/transcribe"
	"imgsearch/internal/transcribe/parakeetonnx"
)

type Recognizer struct {
	CLIPath   string
	ModelPath string
	Backend   string
	// The existing bounded extractor preserves the Parakeet no-audio and duration semantics.
	extractAudio func(context.Context, string) ([]float32, error)
}

func (r *Recognizer) TranscribeVideo(ctx context.Context, videoPath string) (transcribe.Transcript, error) {
	extract := r.extractAudio
	if extract == nil {
		extract = parakeetonnx.ExtractPCM16kMono
	}
	samples, err := extract(ctx, videoPath)
	if err != nil {
		return transcribe.Transcript{}, err
	}
	dir, err := os.MkdirTemp("", "imgsearch-transcribe-")
	if err != nil {
		return transcribe.Transcript{}, err
	}
	defer os.RemoveAll(dir)
	wavPath := filepath.Join(dir, "audio.wav")
	if err := writeWAV(wavPath, samples); err != nil {
		return transcribe.Transcript{}, fmt.Errorf("write transcription audio: %w", err)
	}
	output := filepath.Join(dir, "transcript.txt")
	backend := r.Backend
	if backend == "" {
		backend = "auto"
	}
	cmd := exec.CommandContext(ctx, r.CLIPath, "-m", r.ModelPath, "--backend", backend, "--timestamps", "none", "-q", "-o", output, wavPath)
	// The server can have llama.cpp loader paths. Do not give those to a second ggml runtime.
	for _, value := range os.Environ() {
		if !strings.HasPrefix(value, "LD_LIBRARY_PATH=") && !strings.HasPrefix(value, "DYLD_LIBRARY_PATH=") {
			cmd.Env = append(cmd.Env, value)
		}
	}
	var stderr bytes.Buffer
	cmd.Stderr = &stderr
	if err := cmd.Run(); err != nil {
		if ctx.Err() != nil {
			return transcribe.Transcript{}, ctx.Err()
		}
		return transcribe.Transcript{}, fmt.Errorf("transcribe.cpp: %w: %s", err, strings.TrimSpace(stderr.String()))
	}
	text, err := os.ReadFile(output)
	if err != nil {
		return transcribe.Transcript{}, fmt.Errorf("read transcribe.cpp output: %w", err)
	}
	return transcribe.Transcript{Text: strings.TrimSpace(string(text))}, nil
}

func writeWAV(path string, samples []float32) error {
	f, err := os.OpenFile(path, os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0600)
	if err != nil {
		return err
	}
	defer f.Close()
	// IEEE float32 PCM, mono, 16 kHz. The extractor caps audio at ten minutes.
	dataSize := uint32(len(samples) * 4)
	header := []byte("RIFF\x00\x00\x00\x00WAVEfmt \x10\x00\x00\x00\x03\x00\x01\x00\x80\x3e\x00\x00\x00\xfa\x00\x00\x04\x00\x20\x00data\x00\x00\x00\x00")
	binary.LittleEndian.PutUint32(header[4:8], 36+dataSize)
	binary.LittleEndian.PutUint32(header[40:44], dataSize)
	if _, err := f.Write(header); err != nil {
		return err
	}
	return binary.Write(f, binary.LittleEndian, samples)
}
