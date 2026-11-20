package main

import (
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func TestParseRuntimeConfigResolvesModeAndAPIKey(t *testing.T) {
	cfg, err := parseRuntimeConfig([]string{"-mode", "api", "-api-key", "secret-token"}, func(string) string { return "" })
	if err != nil {
		t.Fatalf("parse config: %v", err)
	}
	if cfg.Mode != runtimeModeAPI {
		t.Fatalf("mode: got=%q want=%q", cfg.Mode, runtimeModeAPI)
	}
	if cfg.ResolvedAPIKey != "secret-token" {
		t.Fatalf("unexpected api key resolution: key=%q", cfg.ResolvedAPIKey)
	}
}

// The API is open by default, also on a non-loopback address. Startup logs
// a warning (see TestAPIExposureWarnings) instead of refusing to start.
func TestParseRuntimeConfigAllowsExposedAddressWithoutAPIKey(t *testing.T) {
	cfg, err := parseRuntimeConfig([]string{"-addr", "0.0.0.0:8080"}, func(string) string { return "" })
	if err != nil {
		t.Fatalf("an exposed address without an api key must start: %v", err)
	}
	if cfg.ResolvedAPIKey != "" {
		t.Fatalf("no api key must be invented: got=%q", cfg.ResolvedAPIKey)
	}
}

func TestParseRuntimeConfigAllowsWorkerModeWithoutAPIKey(t *testing.T) {
	cfg, err := parseRuntimeConfig([]string{"-mode", "worker", "-addr", "0.0.0.0:8080"}, func(string) string { return "" })
	if err != nil {
		t.Fatalf("worker config should not validate http exposure: %v", err)
	}
	if cfg.Mode != runtimeModeWorker || cfg.Mode.startsHTTP() {
		t.Fatalf("unexpected worker mode: %+v", cfg.Mode)
	}
}

func TestParseRuntimeConfigRejectsInvalidNativeImageLimits(t *testing.T) {
	_, err := parseRuntimeConfig([]string{"-llama-native-image-max-side", "-1"}, func(string) string { return "" })
	if err == nil || !strings.Contains(err.Error(), "configure llama-cpp-native options") {
		t.Fatalf("expected native image limits error, got %v", err)
	}
}

func TestParseRuntimeConfigAcceptsVideoFrameCount(t *testing.T) {
	cfg, err := parseRuntimeConfig([]string{"-video-frame-count", "7"}, func(string) string { return "" })
	if err != nil {
		t.Fatalf("parse config: %v", err)
	}
	if cfg.VideoFrameCount != 7 {
		t.Fatalf("video frame count: got=%d want=7", cfg.VideoFrameCount)
	}
}

func TestParseRuntimeConfigAcceptsExperimentalNGramSpeculation(t *testing.T) {
	cfg, err := parseRuntimeConfig([]string{"-llama-native-annotation-ngram-speculation"}, func(string) string { return "" })
	if err != nil {
		t.Fatalf("parse config: %v", err)
	}
	if !cfg.LlamaNativeAnnotationNGramSpeculation {
		t.Fatalf("expected experimental n-gram speculation to be enabled")
	}
}

func TestParseRuntimeConfigAcceptsVersionFlag(t *testing.T) {
	cfg, err := parseRuntimeConfig([]string{"-version"}, func(string) string { return "" })
	if err != nil {
		t.Fatalf("parse config: %v", err)
	}
	if !cfg.ShowVersion {
		t.Fatal("expected -version to set ShowVersion")
	}
}

func TestParseRuntimeConfigAcceptsUploadLimits(t *testing.T) {
	cfg, err := parseRuntimeConfig([]string{"-max-image-upload-mb", "16", "-max-video-upload-mb", "512", "-upload-timeout", "5m"}, func(string) string { return "" })
	if err != nil {
		t.Fatalf("parse config: %v", err)
	}
	if cfg.MaxImageUploadMB != 16 || cfg.MaxVideoUploadMB != 512 || cfg.UploadTimeout != 5*time.Minute {
		t.Fatalf("upload limits: got image=%d video=%d timeout=%s", cfg.MaxImageUploadMB, cfg.MaxVideoUploadMB, cfg.UploadTimeout)
	}
}

func TestParseRuntimeConfigRejectsInvalidUploadLimits(t *testing.T) {
	_, err := parseRuntimeConfig([]string{"-max-video-upload-mb", "0"}, func(string) string { return "" })
	if err == nil || !strings.Contains(err.Error(), "configure uploads") {
		t.Fatalf("expected upload limits error, got %v", err)
	}
}

func TestParseRuntimeConfigRejectsInvalidVideoFrameCount(t *testing.T) {
	_, err := parseRuntimeConfig([]string{"-video-frame-count", "0"}, func(string) string { return "" })
	if err == nil || !strings.Contains(err.Error(), "configure video sampling") {
		t.Fatalf("expected video sampling error, got %v", err)
	}
}

func TestDefaultRuntimeConfigUsesEnvironment(t *testing.T) {
	cfg := defaultRuntimeConfig(func(key string) string {
		switch key {
		case "IMGSEARCH_API_KEY":
			return "env-key"
		case "PARAKEET_ONNX_BUNDLE_DIR":
			return "/bundle"
		case "PARAKEET_ONNXRUNTIME_LIB":
			return "/libonnxruntime.so"
		case "PARAKEET_ONNX_COREML":
			return "1"
		default:
			return ""
		}
	})
	if cfg.APIKey != "env-key" || cfg.ParakeetONNXBundleDir != "/bundle" || cfg.ParakeetONNXRuntimeLib != "/libonnxruntime.so" || !cfg.ParakeetONNXCoreML {
		t.Fatalf("unexpected env defaults: %+v", cfg)
	}
}

func TestParseRuntimeConfigKeepsFlagDefaults(t *testing.T) {
	cfg, err := parseRuntimeConfig(nil, func(string) string { return "" })
	if err != nil {
		t.Fatalf("parse config: %v", err)
	}
	if cfg.DataDir != "./data" || cfg.Addr != "127.0.0.1:8080" || cfg.Mode != runtimeModeAll {
		t.Fatalf("unexpected basic defaults: %+v", cfg)
	}
	if cfg.LlamaNativeModelPath != llamaNativeSearchWeMMModelPath || cfg.LlamaNativeMMProjPath != llamaNativeSearchWeMMMMProjPath || cfg.LlamaNativePromptFormat != "wemm" {
		t.Fatalf("unexpected native model defaults: %+v", cfg)
	}
	if cfg.AnnotatorVariant != defaultLlamaNativeAnnotatorVariant {
		t.Fatalf("unexpected annotator default: %+v", cfg)
	}
	if cfg.LlamaNativeDimensions != 2048 || defaultLlamaNativeDimensions != 2048 || cfg.LlamaNativeImageMaxSide != 384 || cfg.ResolvedLlamaNativeImageMaxSide != 384 {
		t.Fatalf("unexpected native defaults: %+v", cfg)
	}
	if cfg.VectorBackend != vectorBackendAuto || !cfg.EnableAnnotations {
		t.Fatalf("unexpected backend/annotation defaults: %+v", cfg)
	}
	if cfg.VideoFrameCount != 5 {
		t.Fatalf("unexpected video frame count default: %+v", cfg)
	}
	if cfg.LlamaNativeAnnotationNGramSpeculation {
		t.Fatalf("experimental n-gram speculation should default off: %+v", cfg)
	}
}

func TestStrictImportDeduplicationIsOptIn(t *testing.T) {
	for _, enabled := range []bool{false, true} {
		args := []string{}
		if enabled {
			args = append(args, "-dedup-strict-images")
		}
		cfg, err := parseRuntimeConfig(args, func(string) string { return "" })
		if err != nil {
			t.Fatal(err)
		}
		if cfg.DeduplicateStrict != enabled {
			t.Fatalf("enabled=%v got=%v", enabled, cfg.DeduplicateStrict)
		}
	}
}

func TestParseRuntimeConfigRejectsExcessiveVideoSamples(t *testing.T) {
	if _, err := parseRuntimeConfig([]string{"-video-frame-count", "33"}, func(string) string { return "" }); err == nil {
		t.Fatal("accepted more than32 frames")
	}
}

func TestParseRuntimeConfigCanonicalizesPromptFormat(t *testing.T) {
	cfg, err := parseRuntimeConfig([]string{"-llama-native-prompt-format", " WeMM "}, func(string) string { return "" })
	if err != nil {
		t.Fatalf("parse config: %v", err)
	}
	if cfg.LlamaNativePromptFormat != "wemm" {
		t.Fatalf("prompt format: got=%q want=wemm", cfg.LlamaNativePromptFormat)
	}
}

func TestParseRuntimeConfigRejectsUnknownPromptFormat(t *testing.T) {
	// Must fail before the model version is derived, or a typo purges stored embeddings.
	_, err := parseRuntimeConfig([]string{"-llama-native-prompt-format", "wem"}, func(string) string { return "" })
	if err == nil || !strings.Contains(err.Error(), "prompt format") {
		t.Fatalf("expected prompt format error, got %v", err)
	}
}

func TestParseRuntimeConfigInfersPromptFormatFromKnownModel(t *testing.T) {
	cfg, err := parseRuntimeConfig([]string{"-llama-native-model-path", llamaNativeSearchWeMMModelPath}, func(string) string { return "" })
	if err != nil {
		t.Fatalf("parse config: %v", err)
	}
	if cfg.LlamaNativePromptFormat != "wemm" {
		t.Fatalf("prompt format: got=%q want=wemm", cfg.LlamaNativePromptFormat)
	}

	cfg, err = parseRuntimeConfig([]string{"-llama-native-model-path", llamaNativeSearchWeMMModelPath, "-llama-native-prompt-format", "qwen3vl"}, func(string) string { return "" })
	if err != nil {
		t.Fatalf("parse config: %v", err)
	}
	if cfg.LlamaNativePromptFormat != "qwen3vl" {
		t.Fatalf("explicit prompt format must win: got=%q", cfg.LlamaNativePromptFormat)
	}
}

func TestParseRuntimeConfigInfersPromptFormatAfterPairSelection(t *testing.T) {
	cases := map[string][]string{
		"explicit Qwen 2B model":    {"-llama-native-model-path", llamaNativeSearch2BModelPath},
		"only Qwen 2B mmproj":       {"-llama-native-mmproj-path", llamaNativeSearch2BMMProjPath},
		"Qwen 2B model outside dir": {"-llama-native-model-path", "/data/" + filepath.Base(llamaNativeSearch2BModelPath)},
	}
	for name, args := range cases {
		cfg, err := parseRuntimeConfig(args, func(string) string { return "" })
		if err != nil {
			t.Fatalf("%s: parse config: %v", name, err)
		}
		if cfg.LlamaNativePromptFormat != "qwen3vl" {
			t.Fatalf("%s: prompt format got=%q want=qwen3vl", name, cfg.LlamaNativePromptFormat)
		}
		if filepath.Base(cfg.LlamaNativeMMProjPath) != filepath.Base(llamaNativeSearch2BMMProjPath) {
			t.Fatalf("%s: mmproj got=%q want Qwen 2B mmproj", name, cfg.LlamaNativeMMProjPath)
		}
	}
}

func TestParseRuntimeConfigRejectsMixedKnownModelFiles(t *testing.T) {
	_, err := parseRuntimeConfig([]string{"-llama-native-model-path", llamaNativeSearch8BModelPath, "-llama-native-mmproj-path", llamaNativeSearch2BMMProjPath, "-llama-native-dimensions", "4096"}, func(string) string { return "" })
	if err == nil || !strings.Contains(err.Error(), "mmproj") {
		t.Fatalf("expected mixed model/mmproj error, got %v", err)
	}
}
