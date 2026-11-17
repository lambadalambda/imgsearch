// Package settings stores user-editable runtime settings in SQLite so the
// API and worker processes share them, and serves them over /api/settings.
package settings

import (
	"fmt"
	"net/url"
	"strings"

	"imgsearch/internal/annotation"
)

const (
	BackendNative = "native"
	BackendOpenAI = "openai"

	NativeVariantE4B = "e4b"
	NativeVariant26B = "26b"

	DefaultTranscriptionModel = "parakeet-onnx"

	DefaultVideoFrameCount     = 5
	MaxVideoFrameCount         = 32
	VideoModeFrameDescriptions = "frame_descriptions"
	VideoModeDirectFrames      = "direct_frames"

	DefaultOpenAITimeoutSeconds = 120
	DefaultOpenAIConcurrency    = 2
	MaxOpenAITimeoutSeconds     = 3600
	MaxOpenAIConcurrency        = 64
)

// OpenAISettings configures a remote OpenAI-compatible chat-completions
// server used for annotations.
type OpenAISettings struct {
	BaseURL        string `json:"base_url"`
	APIKey         string `json:"api_key,omitempty"`
	Model          string `json:"model"`
	TimeoutSeconds int    `json:"timeout_seconds"`
	Concurrency    int    `json:"concurrency"`
}

// AnnotationSettings selects where descriptions, titles, and tags are produced.
type AnnotationSettings struct {
	TranscriptionModel string                  `json:"transcription_model"`
	VideoMode          string                  `json:"video_mode"`
	VideoFrameCount    int                     `json:"video_frame_count"`
	OutputTokens       annotation.OutputTokens `json:"output_tokens"`
	Backend            string                  `json:"backend"`
	NativeVariant      string                  `json:"native_variant"`
	OpenAI             OpenAISettings          `json:"openai"`
}

// OpenAIView is OpenAISettings with the key replaced by a presence flag.
type OpenAIView struct {
	BaseURL        string `json:"base_url"`
	APIKeySet      bool   `json:"api_key_set"`
	Model          string `json:"model"`
	TimeoutSeconds int    `json:"timeout_seconds"`
	Concurrency    int    `json:"concurrency"`
}

// AnnotationView is the API-safe shape of AnnotationSettings.
type AnnotationView struct {
	TranscriptionModel string                  `json:"transcription_model"`
	VideoMode          string                  `json:"video_mode"`
	VideoFrameCount    int                     `json:"video_frame_count"`
	OutputTokens       annotation.OutputTokens `json:"output_tokens"`
	Backend            string                  `json:"backend"`
	NativeVariant      string                  `json:"native_variant"`
	OpenAI             OpenAIView              `json:"openai"`
}

// DefaultAnnotation is the built-in native e4b configuration.
func DefaultAnnotation() AnnotationSettings {
	return AnnotationSettings{
		TranscriptionModel: DefaultTranscriptionModel,
		OutputTokens:       annotation.DefaultOutputTokens(),
		VideoMode:          VideoModeFrameDescriptions,
		VideoFrameCount:    DefaultVideoFrameCount,
		Backend:            BackendNative,
		NativeVariant:      NativeVariantE4B,
		OpenAI: OpenAISettings{
			TimeoutSeconds: DefaultOpenAITimeoutSeconds,
			Concurrency:    DefaultOpenAIConcurrency,
		},
	}
}

// Normalized trims and lowercases enum fields, strips a trailing slash from
// the base URL, and fills zero-valued numeric fields with defaults.
func (s AnnotationSettings) Normalized() AnnotationSettings {
	s.TranscriptionModel = strings.ToLower(strings.TrimSpace(s.TranscriptionModel))
	if s.TranscriptionModel == "" {
		s.TranscriptionModel = DefaultTranscriptionModel
	}
	s.OutputTokens = s.OutputTokens.Normalized()
	s.VideoMode = strings.ToLower(strings.TrimSpace(s.VideoMode))
	if s.VideoMode == "" {
		s.VideoMode = VideoModeFrameDescriptions
	}
	if s.VideoFrameCount == 0 {
		s.VideoFrameCount = DefaultVideoFrameCount
	}
	s.Backend = strings.ToLower(strings.TrimSpace(s.Backend))
	s.NativeVariant = strings.ToLower(strings.TrimSpace(s.NativeVariant))
	if s.NativeVariant == "" {
		s.NativeVariant = NativeVariantE4B
	}
	s.OpenAI.BaseURL = strings.TrimRight(strings.TrimSpace(s.OpenAI.BaseURL), "/")
	s.OpenAI.APIKey = strings.TrimSpace(s.OpenAI.APIKey)
	s.OpenAI.Model = strings.TrimSpace(s.OpenAI.Model)
	if s.OpenAI.TimeoutSeconds == 0 {
		s.OpenAI.TimeoutSeconds = DefaultOpenAITimeoutSeconds
	}
	if s.OpenAI.Concurrency == 0 {
		s.OpenAI.Concurrency = DefaultOpenAIConcurrency
	}
	return s
}

// Validate reports the first problem with s. Call on Normalized values.
func (s AnnotationSettings) Validate() error {
	// Internal callers and old persisted settings may leave budgets at zero.
	// The API validates explicit values strictly before normalization.
	if err := s.OutputTokens.Normalized().Validate(); err != nil {
		return err
	}
	if err := s.Normalized().validateVideo(); err != nil {
		return err
	}
	switch s.Normalized().TranscriptionModel {
	case DefaultTranscriptionModel, "whisper-tiny", "whisper-small", "parakeet-tdt-0.6b-v3", "qwen3-asr-0.6b":
	default:
		return fmt.Errorf("transcription_model must be one of parakeet-onnx, whisper-tiny, whisper-small, parakeet-tdt-0.6b-v3, qwen3-asr-0.6b")
	}
	switch s.Backend {
	case BackendNative:
		switch s.NativeVariant {
		case NativeVariantE4B, NativeVariant26B:
			return nil
		default:
			return fmt.Errorf("native_variant must be %q or %q", NativeVariantE4B, NativeVariant26B)
		}
	case BackendOpenAI:
		return s.OpenAI.validate()
	default:
		return fmt.Errorf("backend must be %q or %q", BackendNative, BackendOpenAI)
	}
}

func (s AnnotationSettings) validateVideo() error {
	if s.VideoFrameCount < 1 || s.VideoFrameCount > MaxVideoFrameCount {
		return fmt.Errorf("video_frame_count must be between 1 and %d", MaxVideoFrameCount)
	}
	switch s.VideoMode {
	case VideoModeFrameDescriptions, VideoModeDirectFrames:
		return nil
	default:
		return fmt.Errorf("video_mode must be %q or %q", VideoModeFrameDescriptions, VideoModeDirectFrames)
	}
}

func (o OpenAISettings) validate() error {
	if o.BaseURL == "" {
		return fmt.Errorf("openai.base_url is required")
	}
	u, err := url.Parse(o.BaseURL)
	if err != nil || (u.Scheme != "http" && u.Scheme != "https") || u.Host == "" {
		return fmt.Errorf("openai.base_url must be an http(s) URL")
	}
	if o.Model == "" {
		return fmt.Errorf("openai.model is required")
	}
	if o.TimeoutSeconds < 0 || o.TimeoutSeconds > MaxOpenAITimeoutSeconds {
		return fmt.Errorf("openai.timeout_seconds must be between 0 and %d", MaxOpenAITimeoutSeconds)
	}
	if o.Concurrency < 1 || o.Concurrency > MaxOpenAIConcurrency {
		return fmt.Errorf("openai.concurrency must be between 1 and %d", MaxOpenAIConcurrency)
	}
	return nil
}

// View masks the API key for responses.
func (s AnnotationSettings) View() AnnotationView {
	return AnnotationView{
		TranscriptionModel: s.Normalized().TranscriptionModel,
		OutputTokens:       s.OutputTokens.Normalized(),
		VideoMode:          s.Normalized().VideoMode,
		VideoFrameCount:    s.Normalized().VideoFrameCount,
		Backend:            s.Backend,
		NativeVariant:      s.NativeVariant,
		OpenAI: OpenAIView{
			BaseURL:        s.OpenAI.BaseURL,
			APIKeySet:      s.OpenAI.APIKey != "",
			Model:          s.OpenAI.Model,
			TimeoutSeconds: s.OpenAI.TimeoutSeconds,
			Concurrency:    s.OpenAI.Concurrency,
		},
	}
}

// ActiveAnnotation describes the backend in use, for display next to the
// editable settings.
type ActiveAnnotation struct {
	Backend string `json:"backend"`
	Model   string `json:"model"`
	Detail  string `json:"detail,omitempty"`
	// SettingsVersion is the version the backend was built from.
	SettingsVersion int64 `json:"settings_version"`
	// Source is "worker" when reported by the process running annotation
	// jobs, or "settings" when derived from the saved settings by an
	// API-only process that cannot observe the worker.
	Source string `json:"source"`
}

const (
	ActiveSourceWorker   = "worker"
	ActiveSourceSettings = "settings"
)
