# Video transcription with transcribe.cpp

Imgsearch supports the existing Parakeet ONNX recognizer and an optional
[transcribe.cpp](https://github.com/handy-computer/transcribe.cpp) CLI.
The upstream source is pinned under `deps/transcribe.cpp` (MIT).

## Build and configure

```sh
git submodule update --init deps/transcribe.cpp
mise run build:transcribe
```

The CLI is built at `deps/transcribe.cpp/build/bin/transcribe-cli`. The build
uses static native libraries, not the server's llama.cpp libraries. Metal is
enabled by upstream on Apple Silicon. For another GPU backend:

```sh
IMGSEARCH_TRANSCRIBE_CMAKE_ARGS="-DTRANSCRIBE_VULKAN=ON" mise run build:transcribe
# Or, on a machine with the CUDA toolkit:
IMGSEARCH_TRANSCRIBE_CMAKE_ARGS="-DTRANSCRIBE_CUDA=ON" mise run build:transcribe
```

The CLI needs CMake, a C/C++ compiler, and the selected GPU backend's SDK.
`ffmpeg` and `ffprobe` must be on the server's PATH for audio extraction.
Normal Go builds and tests do not require the optional CLI.

Startup flags (environment defaults in parentheses):

- `-transcribe-cpp-cli` (`IMGSEARCH_TRANSCRIBE_CPP_CLI`): CLI path. Source builds
  default to `./deps/transcribe.cpp/build/bin/transcribe-cli`.
- `-transcribe-cpp-model-dir` (`IMGSEARCH_TRANSCRIBE_CPP_MODEL_DIR`): model
  download directory; default `./models/transcribe.cpp`. The service user must
  have write access to this directory.
- `-transcribe-cpp-backend` (`IMGSEARCH_TRANSCRIBE_CPP_BACKEND`): `auto` by default;
  also accepts `cpu`, `cpu_accel`, `metal`, `vulkan`, `cuda`, and `rocm`.
  Compile the chosen GPU backend first.

For an installed service, use absolute paths. For example:

```sh
imgsearch -transcribe-cpp-cli /opt/transcribe.cpp/build/bin/transcribe-cli \
  -transcribe-cpp-model-dir /var/lib/imgsearch/models/transcribe.cpp \
  -transcribe-cpp-backend vulkan
```

The CLI is an optional source-build dependency. Existing release archives and
CUDA images do not automatically contain it; build and configure it separately.

## Select a model

Open Settings, select a Video transcription model, then select Save changes.

Settings lists Parakeet ONNX and all 74 transcription-capable records from the
pinned upstream catalog, including Parakeet Unified. VAD, language-ID-only and
diarization-only models are excluded. The selector shows Q8_0 download sizes.

Server validation, downloads and Settings use the same embedded catalog. To
refresh it after an upstream pin update:

```sh
go generate ./internal/transcribe/catalog
```

The model files come from the exact repositories and filenames in the upstream
catalog. Only the selected model is downloaded, on its first transcription job.
Downloads use a temporary file and rename on success. To work offline, put the
matching file in the configured directory first. For example, Unified uses
`parakeet-unified-en-0.6b-Q8_0.gguf` (731 MB).

Old settings keep Parakeet ONNX. Its `-parakeet-onnxruntime-lib`, bundle and
CoreML flags remain supported. ONNX assets are now loaded only when a job uses
that selection. If the selected runtime is not configured, transcript claims
pause rather than using a different model without notice.

Changes apply at job start. An in-flight job keeps its selected model. Existing
transcripts and their search embeddings are not replaced when settings change.
Missing jobs can be queued when the runtime becomes available. No database
migration is required.

## Process and resource choices

Each transcribe.cpp job runs a new CLI process. This costs model-load time but
keeps ggml symbols and GPU allocations separate from the long-lived search
embedder. Server loader-path overrides are not passed to the CLI. The legacy
ONNX recognizer is released when switching to a GGUF model.

Both engines use the same bounded 16 kHz mono extraction path, including the
existing ten-minute limit and no-audio handling. Temporary WAV/text files are
private and removed after each call. Job cancellation terminates the CLI.
Transcript search continues to use the active text embedder, not the ASR model.
Individual models can have shorter input or output limits. Canary, Canary-Qwen,
Cohere, Fun-ASR-Nano, Granite, Qwen3 ASR, Voxtral and MOSS can reject long audio.
Moonshine Streaming has an 81.9-second input cap; ordinary Moonshine has a
194-token output cap. Imgsearch does not add chunking or save partial output
from a failed CLI call. See upstream `deps/transcribe.cpp/docs/input-limits.md`.

Canary defaults to English when no source-language hint is supplied. Imgsearch
does not yet expose that hint. The catalog describes available models, not a
promise that each model accepts every ten-minute clip or detects its language.

## Verification

Unit tests use a fake CLI. To run the real adapter test, build the CLI, download
`whisper-tiny-Q8_0.gguf` to `models/transcribe.cpp/`, then run:

```sh
RUN_TRANSCRIBE_CPP_INTEGRATION=1 go test ./internal/transcribe/transcribecpp \
  -run TestRealTranscribeCPPVideo -v
```

This test extracts and transcribes upstream `samples/jfk.wav` with the CPU
backend. It does not certify every model or GPU backend.
