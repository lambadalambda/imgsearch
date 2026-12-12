# Development

## Running Locally

`llama-cpp-native` is the default and recommended embedder.

1. Install sqlite-vector for your platform:
   - `mise run sqlite-vector-setup`
2. Add and initialize llama.cpp submodule:
   - `git submodule update --init --recursive deps/llama.cpp`
3. Build llama.cpp runtime libraries:
   - `mise run llama-cpp-native-build`
4. Build the Atelier frontend (Node 20+), which is embedded into the Go binary:
   - `mise run build:frontend` (or `cd frontend && npm install && npm run build`)
   - Without this step the server answers `/` with an "Atelier frontend not built yet" page. The `mise run serve*` tasks run it for you.
5. Start the app with native embedding + sqlite-vector:
   - `go run ./cmd/imgsearch -vector-backend sqlite-vector -sqlite-vector-path ./tools/sqlite-vector/vector`
6. On first run, if `./models/lainsoykaf/WeMM-Embedding-2B-GGUF/WeMM-Embedding-2B-Q4_K_M.gguf` or `./models/lainsoykaf/WeMM-Embedding-2B-GGUF/mmproj-WeMM-Embedding-2B-f16.gguf` are missing, imgsearch downloads them automatically from `lainsoykaf/WeMM-Embedding-2B-GGUF` on Hugging Face.
7. Open the UI:
   - `http://127.0.0.1:8080/`

Frontend iteration:
- `mise run dev:frontend` starts the Vite dev server with an API proxy to the Go server, so Svelte edits hot-reload without rebuilding the binary.
- `mise run check:frontend` runs `svelte-check`. See `docs/frontend.md` for the SPA layout and conventions.

Embed-only mode:
- Add `-enable-annotations=false` to skip Gemma resolution/loading and run the API with search-only embedding.

Process modes:
- `-mode=all` runs the HTTP server and worker loop in one process.
- `-mode=api` runs the HTTP server only.
- `-mode=worker` runs the worker loop only.
- `-mode=api -enable-annotations=false` is the recommended split-process API configuration.
- `-mode=worker` is the matching split-process worker configuration.

One-command startup:
- `mise run serve` builds the frontend, then uses the default 2B search model and `e4b` annotator.
- `mise run "serve:8b"` uses the 8B search model and `e4b` annotator.
- `mise run "serve:smoke"` for a local startup smoke check that waits for `/healthz`

Frontend unit tests:
- `cd frontend && npm test` runs the vitest suite for the pure modules under `frontend/src/lib/` (feed feedback model, URL state, library ordering, pin helpers). `mise run test` runs it after the Go suite; `mise run test:go` runs Go only.

Browser UI smoke tests:
- `npm install` if Node dependencies are not installed yet.
- `npm run playwright:install` if Chromium is not installed for Playwright yet.
- `mise run "test:ui"` builds Atelier and runs the browser smoke suite against a local mocked server. Direct root `npm test` runs the same smoke but requires an existing complete frontend build.
- Browser tests are intentionally separate from `mise run test`, which runs Go and frontend unit tests.

Script regression tests:
- `mise run "test:scripts"` runs shell-script portability tests for imports, CUDA container entrypoint defaults, and ONNX Runtime library resolution.

Video transcription in development:
- The `mise run serve*` tasks call `scripts/resolve_onnxruntime_lib.sh`, which downloads the pinned official ONNX Runtime (the version `onnxruntime_go` targets) into `tools/onnxruntime/` on first use for Linux x86_64/aarch64 and macOS arm64, and passes it with `-parakeet-onnxruntime-lib`. Set `IMGSEARCH_ONNXRUNTIME_LIB` to use your own build (required on Intel macOS, which has no official 1.24 build), or `IMGSEARCH_ONNXRUNTIME_DOWNLOAD=0` to forbid downloads.
- Release archives and the CUDA container bundle the same library under `lib/`.
- `mise run "test:full"` runs Go tests, script tests, and browser smoke tests.

Optional native tuning env vars for `mise run serve`:
- `LLAMA_NATIVE_IMAGE_MAX_SIDE` default `384`
- `LLAMA_NATIVE_IMAGE_MAX_TOKENS` default `0`

Native task scripts:
- `scripts/native_defaults.sh` holds the shared WeMM, Qwen 8B, and Gemma presets. `scripts/native_serve.sh <preset> <mode>` runs serve modes; `scripts/native_test.sh <action> <preset>` runs integration tests and benchmarks. Run them from the repository root. Extra arguments go to the server or `go test`.
- Existing environment overrides still apply. Unset or empty values use the preset defaults. Serve tasks leave prompt-format selection to the app; test and benchmark tasks export `wemm` or `qwen3vl` for the test helpers.
- Serve and embedding test/benchmark tasks default to image max side `384`. The startup health check (`serve:smoke`, `scripts/smoke_serve.sh`) keeps its separate default of `512`. Both accept `LLAMA_NATIVE_IMAGE_MAX_SIDE`. The Gemma annotation benchmark defaults to `1024` through `LLAMA_NATIVE_GEMMA_IMAGE_MAX_SIDE`.
- `scripts/mise_serve_tasks_test.sh` (also in `mise run test:scripts`) uses Python 3.11+ and stub commands to check native task arguments and environment values. It needs no models, native libraries, or running server.

Reset local database files:
- `mise run reset-db`

Note: imgsearch now depends on the native llama.cpp path. In source checkouts, the llama.cpp runtime libraries still need to be built first, and non-CGO builds fall back to the stub implementation.

Build artifact note:
- `mise run llama-cpp-native-build` uses `scripts/ensure_llama_cpp_native_build.sh`, which treats `./deps/llama.cpp/build` as the host-native build directory and deletes foreign shared libraries before rebuilding.
- Do not copy Linux Docker build outputs into `./deps/llama.cpp/build` on macOS.
- Keep cross-built artifacts in an explicit separate directory such as `./build-artifacts/llama.cpp/linux-cuda13/`.
- When packaging from explicit cross-built Linux libs, set `IMGSEARCH_LLAMA_LIB_DIR=/absolute/path/to/build-artifacts/llama.cpp/linux-cuda13/bin` before running `scripts/package_release.sh`.

## llama.cpp Native Runtime

`imgsearch` now uses the in-process `llama-cpp-native` path only.

Run explicitly:

- `go run ./cmd/imgsearch -vector-backend sqlite-vector -sqlite-vector-path ./tools/sqlite-vector/vector`

Convenience tasks:

- `mise run llama-cpp-native-build`
- `mise run serve`
- `mise run serve-llama-cpp-native`

Notes:

- Native defaults target `lainsoykaf/WeMM-Embedding-2B-GGUF` (Q4_K_M) at `2048` dimensions with the `wemm` prompt format. The format is inferred from known model file names; set `-llama-native-prompt-format` for renamed or custom files. The Qwen3-VL 2B (`VesNFF/...`) and 8B (`-llama-native-dimensions 4096`, `mise run "serve:8b"`) pairs remain downloadable. The `llama-cpp-native-test*` and `llama-cpp-native-bench` tasks default `LLAMA_NATIVE_PROMPT_FORMAT` to `wemm` (the Go test helpers do not infer it); set it to `qwen3vl` when pointing them at a Qwen model.
- Native path defaults to `-llama-native-image-max-side 384` to reduce normal indexing latency while keeping fixture retrieval quality green.
- Native image embedding preprocesses every image through libvips (direct cgo calls in `internal/embedder/llamacppnative`, so the packaged Ubuntu 24.04 libvips works) and writes a temporary JPEG before mtmd, which avoids WEBP/AVIF decode failures in llama.cpp input handling.
- Native prompting uses Qwen chat-template style framing (`system` + `user` + assistant generation prompt) for text and image embeddings.
- Optional: set `-llama-native-image-max-tokens` to override mtmd image token cap (`0` keeps model defaults).
- Optional: use `-llama-native-query-instruction` and `-llama-native-passage-instruction` to tune retrieval framing.
- Optional: use `-enable-annotations=false` to keep the embedder loaded for search without loading any separate annotation model.
- Optional: use `-mode=api` or `-mode=worker` to split the HTTP server and background worker into separate processes.
- Native embedding model metadata includes model/mmproj filenames, image cap settings, and retrieval instruction settings; changing them creates a new model version and queues missing index jobs for re-embedding.

## Bulk Import

With the app running on `http://127.0.0.1:8080`, import a directory recursively:

- `mise run import-images -- ./fixtures/images`

Optional arguments and behavior:

- `mise run import-images -- ./photos http://127.0.0.1:8080`
- `mise run import-images -- https://boards.4chan.org/v/thread/737156945`
- Import requests include an `X-Imgsearch-API-Key` header. An open server ignores it; a server that requires a credential needs a real token or key (next line).
- `IMGSEARCH_IMPORT_API_KEY='<token>' mise run import-images -- ./photos` overrides the importer key (falls back to `IMGSEARCH_API_KEY` when unset).
- `IMGSEARCH_IMPORT_CONVERT=auto` tries direct upload first, then auto-converts WEBP/AVIF with `vips` on failure.
- `IMGSEARCH_IMPORT_CONVERT=vips` always converts WEBP/AVIF via `vips` before upload.
- `IMGSEARCH_IMPORT_CONVERT=never` never converts and uploads files as-is.
- 4chan imports require `python3` and pull full-size supported picture files plus `.webm` from the thread (not thumbnails).
- `IMGSEARCH_IMPORT_HTTP_MAX_ATTEMPTS` controls how many times 4chan downloads are retried on HTTP 429 (default: 6).
- `IMGSEARCH_IMPORT_HTTP_RETRY_DELAY_SECONDS` controls fallback retry delay in seconds when `Retry-After` is missing (default: 2).
- `IMGSEARCH_IMPORT_4CHAN_USER_AGENT` overrides the browser-like default user agent used for 4chan media downloads.
- `IMGSEARCH_IMPORT_4CHAN_MIN_DELAY_SECONDS` sets the base per-file delay between 4chan media downloads (default: 5).
- `IMGSEARCH_IMPORT_4CHAN_JITTER_SECONDS` adds random delay jitter on top of the base delay (default: 2).

## Fediverse Importer

- `mise run import-fediverse -- https://server/@user --days 7 --dry-run` previews attachments; remove `--dry-run` and optionally add an imgsearch base URL to upload.
- `scripts/import_fediverse.py` uses Python's standard library for profile resolution, opaque-ID pagination, date filtering, bounded downloads, and retries. This standalone CLI uses the Python runtime already needed by the 4chan tooling; application/worker logic remains in Go.
- Actual uploads call `scripts/import_images.sh` with one temporary file at a time, preserving existing conversion/auth/deduplication behavior. Source fetching and destination authentication are deliberately separate. The helper's summary is checked so a silently skipped oversized video cannot count as success.
- `scripts/import_fediverse_test.sh` runs offline unit/HTTP/CLI integration tests. It is included in `mise run test:scripts` and CI's `*_test.sh` discovery. No live server or credentials are required.

## Versioning

- `./imgsearch -version` prints the version, commit, and build date. `/api/stats` returns the same values under `build`, and the Atelier statistics pane shows them.
- `scripts/package_release.sh` stamps these through `-ldflags -X` on `internal/buildinfo`. The version is `IMGSEARCH_VERSION` if set, else the exact git tag on `HEAD`, else `rolling-<YYYYMMDD>-<short sha>`. Archive names end with the short SHA (`imgsearch-linux-x86_64-<sha>.tar.gz`).
- Development builds fall back to the VCS metadata Go embeds (`go build` stamps the commit; `go run` does not).
- Convention: the `rolling` GitHub release tracks `master` and keeps only the newest commit's archives. When a stable cut is wanted, tag `vYYYY.MM.DD` on `master`, move the `CHANGELOG.md` Unreleased entries under that heading, and run the release workflow from the tag.

## Observability

- App health endpoint: `GET /healthz`
- API status endpoint: `GET /api/stats`
- API action endpoint: `POST /api/jobs/retry-failed` retries failed jobs and queues missing index/annotation work

From the UI, use the **Retry Failed / Queue Missing** button in the Indexing Status panel.

`/api/stats` is the main queue snapshot for before/after comparisons when changing indexing behavior.

Useful fields:
- `queue.runnable`: number of `embed_image` jobs ready to run now
- `queue.oldest_runnable_age_seconds`: age of the oldest runnable `embed_image` job
- `job_kinds`: per-job-kind counts, intended to stay useful if indexing is later split into `embed_image` and `annotate_image`

Successful worker runs also log a timing summary line with per-stage durations:
- `total`
- `load`
- `stat`
- `embed`
- `annotate`
- `db`
- `index`

Example workflow before a pipeline change:
1. Run a representative import.
2. Capture `/api/stats` during the run and when the queue drains.
3. Save the worker timing logs.
4. Run the relevant benchmark commands below.
5. Repeat after the change and compare the same data.

## Profiling And Benchmarking

Embedding benchmark:
- `mise run llama-cpp-native-bench-qwen8b`

Annotation benchmark:
- `mise run llama-cpp-native-bench-gemma`

Useful benchmark knobs:
- `BENCH_TIME=5x`
- `BENCH_COUNT=5`

Useful annotation overrides:
- `LLAMA_NATIVE_GEMMA_MODEL_PATH=/path/to/model.gguf`
- `LLAMA_NATIVE_GEMMA_MMPROJ_PATH=/path/to/mmproj.gguf`
- `LLAMA_NATIVE_GEMMA_IMAGE_MAX_SIDE=768`
- `LLAMA_NATIVE_GEMMA_IMAGE_MAX_TOKENS=0`

If you want to benchmark the 26B annotator instead of the default smaller Gemma model, override the Gemma model and mmproj paths when running `mise run llama-cpp-native-bench-gemma`.

## Integration Tests

Run integration suites:

- `mise run llama-cpp-native-test`
- `mise run llama-cpp-native-test-fixtures`
- `mise run sqlite-vector-test`
- `mise run llama-cpp-native-bench-qwen8b`

The semantic checks verify expected relative similarity trends, such as cat images ranking closer to each other than cat-vs-dog, and woman portraits clustering together.

## UI Summary

The default UI at `/` is the Atelier SPA (Svelte 5 + Tailwind 4, embedded from `internal/webui/atelier/dist`):

- masonry library of images and videos with newest/random sort, NSFW visibility toggle, media filter, and Load More
- upload modal with drag and drop, per-file limits, and partial-success results
- text search (with `neg` negative prompt), tag search from the tag cloud, and similar-image search from any card
- similar-video Feed with keyboard and touch navigation, seeking, and session feedback
- lightbox with prev/next, tags, full annotation text, and NSFW / re-annotate / delete actions
- statistics pane with queue, annotation, and build info; live updates over WebSocket
- settings page for the annotation backend (native `e4b`/`26b` or an OpenAI-compatible server), actual remote-job parallelism via **Parallel annotations**, and "Re-annotate all"

Atelier is the only supported shell; retired `/legacy` URLs return 404. Release and CUDA container builds require validated Atelier assets. Legacy-only bulk-delete UI, tags explorer and the live-connection panel are retired; retry-failures UX stays a separate follow-up. See [frontend architecture](frontend.md) for build gates and dispositions.

### WebM playback

Details and Feed retry a decode or unsupported format error at `/media/playback/<hash>.mp4`. The server only converts WebM. This avoids device detection and leaves original links unchanged. Install FFmpeg with libx264 and AAC on the server. The first request waits for conversion. One conversion runs at a time per server. The data directory's `playback-cache/` holds completed MP4 files until you clear it. Clear it when the server is stopped to recover space, including copies of deleted videos.
