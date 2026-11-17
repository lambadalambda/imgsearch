package main

import (
	"flag"
	"fmt"
	"io"
	"strings"
	"time"

	"imgsearch/internal/embedder/llamacppnative"
	"imgsearch/internal/settings"
	"imgsearch/internal/upload"
)

type runtimeConfig struct {
	ShowVersion bool

	DataDir string
	Addr    string
	APIKey  string

	ModeFlag              string
	Mode                  runtimeMode
	ResolvedAPIKey        string
	UsingDefaultAPIKey    bool
	AnnotationModeWarning string
	EmbedderAssetWarning  string
	LoadAnnotator         bool

	WorkerBatchSize int
	VideoFrameCount int

	DeduplicateStrict bool
	MaxImageUploadMB  int
	MaxVideoUploadMB  int
	UploadTimeout     time.Duration

	LlamaNativeModelPath                  string
	LlamaNativeMMProjPath                 string
	LlamaNativeDimensions                 int
	LlamaNativeGPULayers                  int
	LlamaNativeUseGPU                     bool
	LlamaNativeContextSize                int
	LlamaNativeBatchSize                  int
	LlamaNativeMaxSequences               int
	LlamaNativeThreads                    int
	LlamaNativeFlashAttnType              int
	LlamaNativeCacheTypeK                 int
	LlamaNativeCacheTypeV                 int
	LlamaNativeImageMaxSide               int
	LlamaNativeImageMaxTokens             int
	ResolvedLlamaNativeImageMaxSide       int
	ResolvedLlamaNativeImageMaxTokens     int
	LlamaNativeAnnotationTemperature      float64
	LlamaNativeAnnotationSeed             int64
	LlamaNativeAnnotationNGramSpeculation bool
	LlamaNativeQueryInstruction           string
	LlamaNativePassageInstruction         string
	LlamaNativePromptFormat               string

	TranscribeCPPCLI        string
	TranscribeCPPModelDir   string
	TranscribeCPPBackend    string
	ParakeetONNXBundleDir   string
	ParakeetONNXRuntimeLib  string
	ParakeetONNXCoreML      bool
	EnableAnnotations       bool
	AnnotatorModelPath      string
	AnnotatorMMProjPath     string
	AnnotatorVariant        string
	AnnotatorGPULayers      int
	AnnotatorUseGPU         bool
	AnnotatorContextSize    int
	AnnotatorBatchSize      int
	AnnotatorThreads        int
	AnnotatorFlashAttnType  int
	AnnotatorCacheTypeK     int
	AnnotatorCacheTypeV     int
	AnnotatorImageMaxSide   int
	AnnotatorImageMaxTokens int

	VectorBackend    string
	SQLiteVectorPath string
}

const defaultVideoFrameCount = settings.DefaultVideoFrameCount

func defaultRuntimeConfig(getenv func(string) string) runtimeConfig {
	parakeetBundleDefault := strings.TrimSpace(getenv("PARAKEET_ONNX_BUNDLE_DIR"))
	if parakeetBundleDefault == "" {
		parakeetBundleDefault = defaultParakeetOnnxBundleDir
	}

	cppCLI := strings.TrimSpace(getenv("IMGSEARCH_TRANSCRIBE_CPP_CLI"))
	if cppCLI == "" {
		cppCLI = "./deps/transcribe.cpp/build/bin/transcribe-cli"
	}
	cppModels := strings.TrimSpace(getenv("IMGSEARCH_TRANSCRIBE_CPP_MODEL_DIR"))
	if cppModels == "" {
		cppModels = "./models/transcribe.cpp"
	}
	cppBackend := strings.TrimSpace(getenv("IMGSEARCH_TRANSCRIBE_CPP_BACKEND"))
	if cppBackend == "" {
		cppBackend = "auto"
	}
	return runtimeConfig{
		DataDir: "./data",
		Addr:    "127.0.0.1:8080",
		APIKey:  strings.TrimSpace(getenv("IMGSEARCH_API_KEY")),

		ModeFlag:        string(runtimeModeAll),
		WorkerBatchSize: 1,
		VideoFrameCount: defaultVideoFrameCount,

		MaxImageUploadMB: int(upload.DefaultMaxImageBytes >> 20),
		MaxVideoUploadMB: int(upload.DefaultMaxVideoBytes >> 20),
		UploadTimeout:    upload.DefaultRequestTimeout,

		LlamaNativeModelPath:             defaultLlamaNativeModelPath,
		LlamaNativeMMProjPath:            defaultLlamaNativeMMProjPath,
		LlamaNativeDimensions:            defaultLlamaNativeDimensions,
		LlamaNativeGPULayers:             99,
		LlamaNativeUseGPU:                true,
		LlamaNativeContextSize:           defaultLlamaNativeEmbedderContextSize,
		LlamaNativeBatchSize:             512,
		LlamaNativeMaxSequences:          1,
		LlamaNativeThreads:               0,
		LlamaNativeFlashAttnType:         defaultLlamaNativeFlashAttnType,
		LlamaNativeCacheTypeK:            defaultLlamaNativeCacheTypeK,
		LlamaNativeCacheTypeV:            defaultLlamaNativeCacheTypeV,
		LlamaNativeImageMaxSide:          384,
		LlamaNativeImageMaxTokens:        0,
		LlamaNativeAnnotationTemperature: defaultLlamaNativeAnnotationTemperature,
		LlamaNativeAnnotationSeed:        defaultLlamaNativeAnnotationSeed,
		LlamaNativeQueryInstruction:      "Retrieve images or text relevant to the user's query.",
		LlamaNativePassageInstruction:    "Represent this image or text for retrieval.",

		TranscribeCPPCLI:        cppCLI,
		TranscribeCPPModelDir:   cppModels,
		TranscribeCPPBackend:    cppBackend,
		ParakeetONNXBundleDir:   parakeetBundleDefault,
		ParakeetONNXRuntimeLib:  strings.TrimSpace(getenv("PARAKEET_ONNXRUNTIME_LIB")),
		ParakeetONNXCoreML:      getenv("PARAKEET_ONNX_COREML") == "1",
		EnableAnnotations:       true,
		AnnotatorVariant:        defaultLlamaNativeAnnotatorVariant,
		AnnotatorGPULayers:      99,
		AnnotatorUseGPU:         true,
		AnnotatorContextSize:    8192,
		AnnotatorBatchSize:      512,
		AnnotatorThreads:        0,
		AnnotatorFlashAttnType:  defaultLlamaNativeFlashAttnType,
		AnnotatorCacheTypeK:     defaultLlamaNativeCacheTypeK,
		AnnotatorCacheTypeV:     defaultLlamaNativeCacheTypeV,
		AnnotatorImageMaxSide:   1024,
		AnnotatorImageMaxTokens: 0,

		VectorBackend: vectorBackendAuto,
	}
}

func registerRuntimeFlags(fs *flag.FlagSet, cfg *runtimeConfig) {
	fs.BoolVar(&cfg.ShowVersion, "version", false, "print version, commit, and build date, then exit")
	fs.StringVar(&cfg.DataDir, "data-dir", cfg.DataDir, "data directory")
	fs.StringVar(&cfg.Addr, "addr", cfg.Addr, "http listen address")
	fs.StringVar(&cfg.APIKey, "api-key", cfg.APIKey, "API key required for /api/* requests (falls back to built-in development default when unset)")
	fs.StringVar(&cfg.ModeFlag, "mode", cfg.ModeFlag, "process mode: all, api, or worker")
	fs.IntVar(&cfg.WorkerBatchSize, "worker-batch-size", cfg.WorkerBatchSize, "number of jobs to claim per batch (1 disables batching)")
	fs.IntVar(&cfg.VideoFrameCount, "video-frame-count", cfg.VideoFrameCount, "number of uniformly sampled frames to extract per uploaded video")
	fs.BoolVar(&cfg.DeduplicateStrict, "dedup-strict-images", cfg.DeduplicateStrict, "automatically consolidate incoming standalone strict near-duplicates (lossy dHash distance <=2), keeping largest and retaining superseded files")
	fs.IntVar(&cfg.MaxImageUploadMB, "max-image-upload-mb", cfg.MaxImageUploadMB, "per-file upload limit for images in MiB")
	fs.IntVar(&cfg.MaxVideoUploadMB, "max-video-upload-mb", cfg.MaxVideoUploadMB, "per-file upload limit for videos in MiB")
	fs.DurationVar(&cfg.UploadTimeout, "upload-timeout", cfg.UploadTimeout, "deadline for one multipart upload request (body transfer and response), overriding the server-wide read/write timeouts")
	fs.StringVar(&cfg.LlamaNativeModelPath, "llama-native-model-path", cfg.LlamaNativeModelPath, "path to the llama.cpp GGUF embedding model")
	fs.StringVar(&cfg.LlamaNativeMMProjPath, "llama-native-mmproj-path", cfg.LlamaNativeMMProjPath, "path to the llama.cpp GGUF mmproj model")
	fs.IntVar(&cfg.LlamaNativeDimensions, "llama-native-dimensions", cfg.LlamaNativeDimensions, "embedding dimensions for llama-cpp-native model metadata")
	fs.IntVar(&cfg.LlamaNativeGPULayers, "llama-native-gpu-layers", cfg.LlamaNativeGPULayers, "number of layers to offload for llama-cpp-native")
	fs.BoolVar(&cfg.LlamaNativeUseGPU, "llama-native-use-gpu", cfg.LlamaNativeUseGPU, "whether llama-cpp-native should use GPU for mtmd/mmproj")
	fs.IntVar(&cfg.LlamaNativeContextSize, "llama-native-context-size", cfg.LlamaNativeContextSize, "context size for llama-cpp-native runtime")
	fs.IntVar(&cfg.LlamaNativeBatchSize, "llama-native-batch-size", cfg.LlamaNativeBatchSize, "batch size for llama-cpp-native runtime")
	fs.IntVar(&cfg.LlamaNativeMaxSequences, "llama-native-max-sequences", cfg.LlamaNativeMaxSequences, "maximum independent sequences for llama-cpp-native embedding batches")
	fs.IntVar(&cfg.LlamaNativeThreads, "llama-native-threads", cfg.LlamaNativeThreads, "thread count for llama-cpp-native runtime (0 uses backend default)")
	fs.IntVar(&cfg.LlamaNativeFlashAttnType, "llama-native-flash-attn", cfg.LlamaNativeFlashAttnType, "flash attention type for llama-cpp-native (-1=auto, 0=off, 1=on)")
	fs.IntVar(&cfg.LlamaNativeCacheTypeK, "llama-native-cache-type-k", cfg.LlamaNativeCacheTypeK, "K cache type for llama-cpp-native (-1=default, 0=f32, 1=f16, 8=q8_0)")
	fs.IntVar(&cfg.LlamaNativeCacheTypeV, "llama-native-cache-type-v", cfg.LlamaNativeCacheTypeV, "V cache type for llama-cpp-native (-1=default, 0=f32, 1=f16, 8=q8_0)")
	fs.IntVar(&cfg.LlamaNativeImageMaxSide, "llama-native-image-max-side", cfg.LlamaNativeImageMaxSide, "maximum image side length used before llama-cpp-native embedding")
	fs.IntVar(&cfg.LlamaNativeImageMaxTokens, "llama-native-image-max-tokens", cfg.LlamaNativeImageMaxTokens, "optional maximum image tokens override for llama-cpp-native mtmd preprocessing (0 uses model default)")
	fs.Float64Var(&cfg.LlamaNativeAnnotationTemperature, "llama-native-annotation-temperature", cfg.LlamaNativeAnnotationTemperature, "sampling temperature for llama-cpp-native image/video annotation generation (0 for deterministic greedy decode)")
	fs.Int64Var(&cfg.LlamaNativeAnnotationSeed, "llama-native-annotation-seed", cfg.LlamaNativeAnnotationSeed, "RNG seed for llama-cpp-native image/video annotation generation (-1 uses random seed per request)")
	fs.BoolVar(&cfg.LlamaNativeAnnotationNGramSpeculation, "llama-native-annotation-ngram-speculation", cfg.LlamaNativeAnnotationNGramSpeculation, "experimental: enable llama.cpp n-gram speculative decoding for annotation generation")
	fs.StringVar(&cfg.LlamaNativeQueryInstruction, "llama-native-query-instruction", cfg.LlamaNativeQueryInstruction, "instruction used for llama-cpp-native text query embeddings")
	fs.StringVar(&cfg.LlamaNativePassageInstruction, "llama-native-passage-instruction", cfg.LlamaNativePassageInstruction, "instruction used for llama-cpp-native image/document embeddings")
	fs.StringVar(&cfg.LlamaNativePromptFormat, "llama-native-prompt-format", cfg.LlamaNativePromptFormat, "embedding prompt format: qwen3vl or wemm (default: inferred from known model paths, otherwise qwen3vl); wemm ignores instructions")
	fs.StringVar(&cfg.TranscribeCPPCLI, "transcribe-cpp-cli", cfg.TranscribeCPPCLI, "path to the optional transcribe.cpp CLI")
	fs.StringVar(&cfg.TranscribeCPPModelDir, "transcribe-cpp-model-dir", cfg.TranscribeCPPModelDir, "directory for on-demand transcribe.cpp GGUF model downloads")
	fs.StringVar(&cfg.TranscribeCPPBackend, "transcribe-cpp-backend", cfg.TranscribeCPPBackend, "transcribe.cpp compute backend: auto, cpu, cpu_accel, metal, vulkan, cuda, rocm")
	fs.StringVar(&cfg.ParakeetONNXBundleDir, "parakeet-onnx-bundle-dir", cfg.ParakeetONNXBundleDir, "directory containing the Parakeet ONNX bundle for video transcription")
	fs.StringVar(&cfg.ParakeetONNXRuntimeLib, "parakeet-onnxruntime-lib", cfg.ParakeetONNXRuntimeLib, "path to the ONNX Runtime shared library used for Parakeet video transcription")
	fs.BoolVar(&cfg.ParakeetONNXCoreML, "parakeet-onnx-coreml", cfg.ParakeetONNXCoreML, "whether to request the CoreML execution provider for Parakeet ONNX video transcription")
	fs.BoolVar(&cfg.EnableAnnotations, "enable-annotations", cfg.EnableAnnotations, "whether to load and run image annotation models")
	fs.StringVar(&cfg.AnnotatorModelPath, "llama-native-annotator-model-path", cfg.AnnotatorModelPath, "optional path to a separate llama.cpp GGUF vision model used only for image descriptions/tags")
	fs.StringVar(&cfg.AnnotatorMMProjPath, "llama-native-annotator-mmproj-path", cfg.AnnotatorMMProjPath, "optional path to a separate llama.cpp GGUF mmproj used only for image descriptions/tags")
	fs.StringVar(&cfg.AnnotatorVariant, "llama-native-annotator-variant", cfg.AnnotatorVariant, "default separate llama.cpp annotator model variant when explicit annotator paths are not set: e4b or 26b")
	fs.IntVar(&cfg.AnnotatorGPULayers, "llama-native-annotator-gpu-layers", cfg.AnnotatorGPULayers, "number of layers to offload for the separate llama-cpp-native annotator")
	fs.BoolVar(&cfg.AnnotatorUseGPU, "llama-native-annotator-use-gpu", cfg.AnnotatorUseGPU, "whether the separate llama-cpp-native annotator should use GPU for mtmd/mmproj")
	fs.IntVar(&cfg.AnnotatorContextSize, "llama-native-annotator-context-size", cfg.AnnotatorContextSize, "context size for the separate llama-cpp-native annotator")
	fs.IntVar(&cfg.AnnotatorBatchSize, "llama-native-annotator-batch-size", cfg.AnnotatorBatchSize, "batch size for the separate llama-cpp-native annotator")
	fs.IntVar(&cfg.AnnotatorThreads, "llama-native-annotator-threads", cfg.AnnotatorThreads, "thread count for the separate llama-cpp-native annotator (0 uses backend default)")
	fs.IntVar(&cfg.AnnotatorFlashAttnType, "llama-native-annotator-flash-attn", cfg.AnnotatorFlashAttnType, "flash attention type for the separate annotator (-1=auto, 0=off, 1=on)")
	fs.IntVar(&cfg.AnnotatorCacheTypeK, "llama-native-annotator-cache-type-k", cfg.AnnotatorCacheTypeK, "K cache type for the separate annotator (-1=default, 0=f32, 1=f16, 8=q8_0)")
	fs.IntVar(&cfg.AnnotatorCacheTypeV, "llama-native-annotator-cache-type-v", cfg.AnnotatorCacheTypeV, "V cache type for the separate annotator (-1=default, 0=f32, 1=f16, 8=q8_0)")
	fs.IntVar(&cfg.AnnotatorImageMaxSide, "llama-native-annotator-image-max-side", cfg.AnnotatorImageMaxSide, "maximum image side length used before separate llama-cpp-native annotation generation")
	fs.IntVar(&cfg.AnnotatorImageMaxTokens, "llama-native-annotator-image-max-tokens", cfg.AnnotatorImageMaxTokens, "optional maximum image tokens override for the separate llama-cpp-native annotator (0 uses model default)")
	fs.StringVar(&cfg.VectorBackend, "vector-backend", cfg.VectorBackend, "vector backend: auto, sqlite-vector, bruteforce")
	fs.StringVar(&cfg.SQLiteVectorPath, "sqlite-vector-path", cfg.SQLiteVectorPath, "path to sqlite-vector extension binary (optional: defaults to SQLITE_VECTOR_PATH or tools/sqlite-vector/vector)")
}

func (cfg *runtimeConfig) Resolve() error {
	mode, err := resolveRuntimeMode(cfg.ModeFlag)
	if err != nil {
		return fmt.Errorf("configure mode: %w", err)
	}
	switch cfg.TranscribeCPPBackend {
	case "auto", "cpu", "cpu_accel", "metal", "vulkan", "cuda", "rocm":
	default:
		return fmt.Errorf("invalid transcribe-cpp-backend %q", cfg.TranscribeCPPBackend)
	}
	cfg.Mode = mode
	cfg.ResolvedAPIKey, cfg.UsingDefaultAPIKey = resolveAPIKey(cfg.APIKey)
	if cfg.Mode.startsHTTP() {
		if err := validateHTTPExposure(cfg.Addr, cfg.ResolvedAPIKey, cfg.UsingDefaultAPIKey); err != nil {
			return fmt.Errorf("configure api security: %w", err)
		}
	}
	if cfg.LlamaNativeDimensions <= 0 {
		return fmt.Errorf("configure embedder dimensions: llama-cpp-native dimensions must be positive")
	}
	if cfg.VideoFrameCount <= 0 || cfg.VideoFrameCount > settings.MaxVideoFrameCount {
		return fmt.Errorf("configure video sampling: video frame count must be between 1 and %d", settings.MaxVideoFrameCount)
	}
	if cfg.MaxImageUploadMB <= 0 || cfg.MaxVideoUploadMB <= 0 || cfg.UploadTimeout <= 0 {
		return fmt.Errorf("configure uploads: upload limits and timeout must be positive")
	}
	_, cfg.LlamaNativeModelPath, cfg.LlamaNativeMMProjPath = selectKnownAssetPair(cfg.LlamaNativeModelPath, cfg.LlamaNativeMMProjPath, llamaNativeSearchAssetPairs)
	if err := validateKnownAssetPair(cfg.LlamaNativeModelPath, cfg.LlamaNativeMMProjPath, llamaNativeSearchAssetPairs); err != nil {
		return fmt.Errorf("configure llama-cpp-native options: %w", err)
	}
	cfg.EmbedderAssetWarning = llamaNativeAssetPairWarning(cfg.LlamaNativeModelPath, cfg.LlamaNativeMMProjPath, llamaNativeSearchAssetPairs)
	if strings.TrimSpace(cfg.LlamaNativePromptFormat) == "" {
		cfg.LlamaNativePromptFormat = string(inferLlamaNativePromptFormat(cfg.LlamaNativeModelPath))
	}
	promptFormat, err := llamacppnative.ParsePromptFormat(cfg.LlamaNativePromptFormat)
	if err != nil {
		return fmt.Errorf("configure llama-cpp-native options: %w", err)
	}
	cfg.LlamaNativePromptFormat = string(promptFormat)
	cfg.ResolvedLlamaNativeImageMaxSide, cfg.ResolvedLlamaNativeImageMaxTokens, err = resolveLlamaCPPNativeImageLimits(cfg.LlamaNativeImageMaxSide, cfg.LlamaNativeImageMaxTokens)
	if err != nil {
		return fmt.Errorf("configure llama-cpp-native options: %w", err)
	}
	cfg.LoadAnnotator = shouldLoadAnnotator(cfg.Mode, cfg.EnableAnnotations)
	cfg.AnnotationModeWarning = annotationModeWarning(cfg.Mode, cfg.EnableAnnotations, cfg.AnnotatorModelPath, cfg.AnnotatorMMProjPath)
	return nil
}

func parseRuntimeConfig(args []string, getenv func(string) string) (runtimeConfig, error) {
	cfg := defaultRuntimeConfig(getenv)
	fs := flag.NewFlagSet("imgsearch", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	registerRuntimeFlags(fs, &cfg)
	if err := fs.Parse(args); err != nil {
		return runtimeConfig{}, err
	}
	if err := cfg.Resolve(); err != nil {
		return runtimeConfig{}, err
	}
	return cfg, nil
}
