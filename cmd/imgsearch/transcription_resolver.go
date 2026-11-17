package main

import (
	"context"
	"database/sql"
	"fmt"
	"os/exec"
	"path/filepath"
	"sync"

	"imgsearch/internal/settings"
	"imgsearch/internal/transcribe"
	"imgsearch/internal/transcribe/parakeetonnx"
	"imgsearch/internal/transcribe/transcribecpp"
)

// transcriptionResolver snapshots the selection at each job, not during a save.
// The legacy recognizer is lazy; transcribe.cpp releases its model on process exit.
type transcriptionResolver struct {
	loadModel   func(context.Context) (string, error)
	cliPath     string
	buildLegacy func(context.Context) (transcribe.VideoTranscriber, error)
	buildCPP    func(context.Context, string) (transcribe.VideoTranscriber, error)
	mu          sync.Mutex
	legacy      transcribe.VideoTranscriber
}

func newTranscriptionResolver(db *sql.DB, defaults settings.AnnotationSettings, cfg runtimeConfig) *transcriptionResolver {
	r := &transcriptionResolver{
		cliPath: cfg.TranscribeCPPCLI,
		loadModel: func(ctx context.Context) (string, error) {
			s, err := settings.LoadAnnotationOrDefault(ctx, db, defaults)
			return s.TranscriptionModel, err
		},
	}
	if cfg.ParakeetONNXRuntimeLib != "" {
		r.buildLegacy = func(ctx context.Context) (transcribe.VideoTranscriber, error) {
			dir, err := ensureDefaultParakeetOnnxAssets(ctx, cfg.ParakeetONNXBundleDir)
			if err != nil {
				return nil, err
			}
			return &parakeetonnx.Recognizer{Config: parakeetonnx.RecognizerConfig{ONNXRuntimeLib: cfg.ParakeetONNXRuntimeLib, BundleDir: dir, UseCoreML: cfg.ParakeetONNXCoreML}}, nil
		}
	}
	r.buildCPP = func(ctx context.Context, id string) (transcribe.VideoTranscriber, error) {
		model, ok := transcribecpp.ModelByID(id)
		if !ok {
			return nil, fmt.Errorf("unknown transcription model %q", id)
		}
		path := filepath.Join(cfg.TranscribeCPPModelDir, model.FileName)
		if _, err := ensureDefaultModelAsset(ctx, nil, path, path, model.URL); err != nil {
			return nil, err
		}
		return &transcribecpp.Recognizer{CLIPath: cfg.TranscribeCPPCLI, ModelPath: path, Backend: cfg.TranscribeCPPBackend}, nil
	}
	return r
}

func (r *transcriptionResolver) Available(ctx context.Context) (bool, error) {
	model, err := r.loadModel(ctx)
	if err != nil {
		return false, err
	}
	return r.modelAvailable(model), nil
}

func (r *transcriptionResolver) modelAvailable(model string) bool {
	if model == settings.DefaultTranscriptionModel {
		return r.buildLegacy != nil
	}
	if _, ok := transcribecpp.ModelByID(model); !ok {
		return false
	}
	_, err := exec.LookPath(r.cliPath)
	return err == nil
}

func (r *transcriptionResolver) TranscribeVideo(ctx context.Context, path string) (transcribe.Transcript, error) {
	model, err := r.loadModel(ctx)
	if err != nil {
		return transcribe.Transcript{}, err
	}
	if !r.modelAvailable(model) {
		return transcribe.Transcript{}, fmt.Errorf("%w: model %s needs its configured runtime (transcribe.cpp: -transcribe-cpp-cli)", transcribe.ErrUnavailable, model)
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	if model == settings.DefaultTranscriptionModel {
		if r.legacy == nil {
			r.legacy, err = r.buildLegacy(ctx)
			if err != nil {
				return transcribe.Transcript{}, err
			}
		}
		return r.legacy.TranscribeVideo(ctx, path)
	}
	// Release ONNX resources when switching to a GGUF model.
	if err := r.closeLegacy(); err != nil {
		return transcribe.Transcript{}, err
	}
	backend, err := r.buildCPP(ctx, model)
	if err != nil {
		return transcribe.Transcript{}, err
	}
	return backend.TranscribeVideo(ctx, path)
}

func (r *transcriptionResolver) closeLegacy() error {
	var err error
	if closer, ok := r.legacy.(interface{ Close() error }); ok {
		err = closer.Close()
	}
	r.legacy = nil
	return err
}

func (r *transcriptionResolver) Close() error {
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.closeLegacy()
}
