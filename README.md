# imgsearch

`imgsearch` is a local-first image organization and similarity search app.

It runs as a small local web app that:
- indexes images into a SQLite-backed library,
- supports text-to-image and image-to-image search,
- keeps data on your machine,
- saves images and videos into named [collections](docs/collections.md),
- uses a built-in default multimodal embedding setup.

## Screenshot

![imgsearch Atelier library view with search controls, media cards, and indexing status](docs/screenshot.webp)

## Quick Start

### Use the Release

1. Download the latest archive from the GitHub `rolling` release for your system (the name ends with the commit SHA).
2. Extract it.
3. Linux: run `./run.sh`. The archive bundles `libvips`, the llama.cpp libraries, `sqlite-vector`, and the ONNX Runtime for video transcription; the wrapper sets the library path and enables transcription.
4. macOS: install `libvips` (for example `brew install vips`), then run `./run.sh` (or `./imgsearch` without video transcription).
5. Open `http://127.0.0.1:8080/` for Atelier, the only supported UI (`/legacy` URLs are retired and return 404).

On first run, `imgsearch` downloads the default WeMM-Embedding-2B model into `./models/lainsoykaf/WeMM-Embedding-2B-GGUF/` if it is missing, and also downloads the default Gemma `e4b` annotator files when annotations are enabled.

### Import Images

With the app running, import a folder recursively:

```bash
./scripts/import_images.sh ~/Pictures/memes
```

Or any other folder:

```bash
./scripts/import_images.sh /path/to/your/images
```

The import script uploads supported images to the local app and indexing continues in the background.

For unattended near-duplicate handling, start the server with `-dedup-strict-images`. Incoming standalone images are directly matched at the Strict threshold; the highest-resolution copy wins and collections/edits follow an upgrade. This is opt-in and lossy, does not sweep the existing library, and retains superseded files on disk. See [import deduplication](docs/import-deduplication.md) for safety limits and API behavior.

You can also import full-size pictures and webms from a 4chan thread URL:

```bash
./scripts/import_images.sh https://boards.4chan.org/v/thread/737156945
```

For 4chan thread imports, the script pulls full files from `i.4cdn.org` (not thumbnails) and currently imports supported thread pictures plus `.webm` files.
If 4chan rate-limits requests (`HTTP 429`), the importer retries with `Retry-After` support.
If needed, tune retry behavior with `IMGSEARCH_IMPORT_HTTP_MAX_ATTEMPTS` and `IMGSEARCH_IMPORT_HTTP_RETRY_DELAY_SECONDS`.
By default, 4chan media downloads are paced (about every 5 seconds with jitter) to reduce rate-limit spikes.
`scripts/import_images.sh` / `mise run import-images` sends an API key header.
If the server requires a credential, set `IMGSEARCH_IMPORT_API_KEY` (or `IMGSEARCH_API_KEY`) to an API token or the startup key. An open server ignores the header.

### Import Media From a Fediverse Account

Preview public image/video attachments posted in the last 30 days:

```bash
mise run import-fediverse -- \
  https://stereophonic.space/users/genmaicha --days 30 --dry-run
```

Import them into a running imgsearch instance (set `IMGSEARCH_IMPORT_API_KEY` to that instance's API key first):

```bash
mise run import-fediverse -- \
  https://stereophonic.space/users/genmaicha \
  https://imgsearch.home.heldscal.la --days 30
```

You can also run `python3 scripts/import_fediverse.py ...` directly. The destination defaults to `IMGSEARCH_API_URL`, then `http://127.0.0.1:8080`; authentication uses the same environment variables as `import_images.sh`.

- Requires Python 3.9+, Bash, and curl; GIF conversion also requires ffmpeg. No Python packages to install.
- Supports Mastodon-compatible account lookup/status APIs, including modern Pleroma/Akkoma, with `/@user` and `/users/user` profile URLs. It is **not** a universal ActivityPub importer.
- Imports original image/video/gifv attachments, including replies and sensitive media when publicly accessible. Skips boosts, audio, link previews, and older posts. Private/followers-only or login-required timelines are not supported.
- `--days` is a rolling UTC window. Pagination follows the server's reverse-chronological account timeline; retention limits or deleted/unavailable posts cannot be recovered.
- Dry-run lists matching original URLs without downloading media or contacting imgsearch. Actual imports process one file at a time and clean up temporary files.
- Re-running is safe for identical files: imgsearch de-duplicates by content hash, although the importer downloads them again.
- Source requests pause one second by default (`--delay` adjusts this) and retry rate limits/transient failures up to three attempts, respecting `Retry-After`. Exhausted HTTP 429 retries or a requested pause over five minutes stop the entire run; retry it later instead of continuing to hit the throttled source. The imgsearch API key is never sent to source/media servers.
- Downloads are limited to 64 MiB per image and 2 GiB per video; `IMGSEARCH_IMPORT_MAX_VIDEO_BYTES` overrides the video limit. The server's own upload limits still apply. Upload/conversion failures are reported, remaining attachments continue, and any failure produces a nonzero exit status.

### Build From Source

If there is no release for your system:

1. Install Go, CMake, and `libvips`.
2. Initialize the llama.cpp submodule:
   - `git submodule update --init --recursive deps/llama.cpp`
3. Build llama.cpp runtime libraries:
   - `./scripts/ensure_llama_cpp_native_build.sh`
4. Install sqlite-vector:
   - `./scripts/setup_sqlite_vector.sh`
5. Run the app:
   - `go run ./cmd/imgsearch`

Cross-platform note:
- Keep host-native llama.cpp artifacts in `./deps/llama.cpp/build` only.
- If you build Linux artifacts from Docker on macOS, write them to an explicit separate directory such as `./build-artifacts/llama.cpp/linux-cuda13/` and pass `IMGSEARCH_LLAMA_LIB_DIR=/absolute/path/to/.../bin` when packaging.

### Podman + CUDA (Ubuntu Container)

If you want to run on a CUDA host through Podman while keeping an Ubuntu userspace, use `Containerfile.cuda`. It builds and validates Atelier in a separate Node stage before compiling Go; no prebuilt host frontend is needed, and Node is not included in the runtime image.

Quick path (host-accessible):

```bash
podman build -f Containerfile.cuda -t imgsearch:cuda .
podman run -d --name imgsearch --replace --gpus=all -p 8080:8080 \
  -e IMGSEARCH_ADDR=0.0.0.0:8080 \
  -e IMGSEARCH_API_KEY='replace-with-a-strong-token' \
  -v "$HOME/imgsearch-data:/data" \
  -v "$HOME/imgsearch-models:/models" \
  imgsearch:cuda
```

The container defaults to loopback-only bind (`127.0.0.1:8080`) for safer startup.
Set `IMGSEARCH_ADDR=0.0.0.0:8080` only when you intentionally want remote access, keep `IMGSEARCH_API_KEY` set, and place the service behind a trusted reverse proxy/TLS boundary.
It also disables llama.cpp CUDA graphs by default to avoid observed 26B video-annotation OOMs on 24 GiB cards; set `IMGSEARCH_CUDA_GRAPHS=1` to opt back in.

Full instructions are in `docs/podman-cuda-ubuntu.md`.

## Models And Downloads

Model choice matters more than most runtime knobs. If you are memory constrained, stay on the default smaller search model and disable annotations before tuning GPU layers or batch size.

Search embedding models:

| Model | Dimensions | Best For | Download |
| --- | ---: | --- | --- |
| WeMM-Embedding-2B-Q4_K_M | 2048 | Default for all systems: best retrieval quality and fastest of the three | Auto-downloaded at default paths |
| Qwen3-VL-Embedding-2B-Q6_K | 2048 | Previous default; keep it to avoid re-embedding an existing library | Auto-downloaded when its paths are selected |
| Qwen3-VL-Embedding-8B-Q4_K_M | 4096 | Previous high-memory profile; slower and not better than WeMM | Auto-downloaded when its paths are selected |

WeMM scores 84.1 text-to-image R@1 on Flickr30k against 80.8 (Qwen 2B) and 81.1 (Qwen 8B), and embeds about 2.5× faster than the 8B. See [embedding model evaluation](docs/embedding-model-evaluation.md).

Annotation models:

| Model | Variant | Best For | Download |
| --- | --- | --- | --- |
| Gemma-4-E4B-Uncensored-HauhauCS-Aggressive-Q4_K_P | `e4b` | Default descriptions/tags with lower memory than 26B | Auto-downloaded when annotations are enabled |
| gemma-4-26b-a4b-it-heretic.q4_k_m | `26b` | Richer descriptions/tags on high-memory systems | Auto-downloaded with `-llama-native-annotator-variant 26b` |

Vision models require two files: the base `.gguf` and the matching `mmproj-*.gguf`. Do not mix files of different models, and keep `-llama-native-dimensions` matched to the embedding model (`2048` for WeMM and Qwen 2B, `4096` for Qwen 8B).

Known model files are recognized by file name in any directory: they are downloaded where their path points, a missing partner file is placed next to them, and the prompt format follows the pair (`wemm` for `WeMM-Embedding-2B-Q4_K_M.gguf`, `qwen3vl` for everything else). Set `-llama-native-prompt-format wemm` for other WeMM quants or renamed files. Combining a model and mmproj from different known models is rejected at startup.

Default search files are downloaded automatically when these paths are missing:

```text
./models/lainsoykaf/WeMM-Embedding-2B-GGUF/WeMM-Embedding-2B-Q4_K_M.gguf
./models/lainsoykaf/WeMM-Embedding-2B-GGUF/mmproj-WeMM-Embedding-2B-f16.gguf
```

Manual pre-download for the default search model:

```bash
mkdir -p ./models/lainsoykaf/WeMM-Embedding-2B-GGUF
curl -L -o ./models/lainsoykaf/WeMM-Embedding-2B-GGUF/WeMM-Embedding-2B-Q4_K_M.gguf \
  https://huggingface.co/lainsoykaf/WeMM-Embedding-2B-GGUF/resolve/main/WeMM-Embedding-2B-Q4_K_M.gguf
curl -L -o ./models/lainsoykaf/WeMM-Embedding-2B-GGUF/mmproj-WeMM-Embedding-2B-f16.gguf \
  https://huggingface.co/lainsoykaf/WeMM-Embedding-2B-GGUF/resolve/main/mmproj-WeMM-Embedding-2B-f16.gguf
```

To stay on the previous Qwen3-VL 2B default (no re-embed), pass its paths:

```bash
./imgsearch \
  -llama-native-model-path ./models/VesNFF/Qwen3-VL-Embedding-2B-GGUF/Qwen3-VL-Embedding-2B-Q6_K.gguf \
  -llama-native-mmproj-path ./models/VesNFF/Qwen3-VL-Embedding-2B-GGUF/mmproj-Qwen3-VL-Embedding-2B-f16.gguf
```

The Qwen 8B files are auto-downloaded when you run with `./models/Qwen/Qwen3-VL-Embedding-8B-Q4_K_M.gguf`, `./models/Qwen/mmproj-Qwen3-VL-Embedding-8B-f16.gguf` and `-llama-native-dimensions 4096` (`mise run "serve:8b"` from a source checkout).

The default `e4b` and optional `26b` annotators are also downloaded automatically when their default paths are used. Skip annotation downloads and model loading with:

```bash
./imgsearch -enable-annotations=false
```

Manual pre-download for the default `e4b` annotator:

```bash
mkdir -p ./models/HauhauCS/Gemma-4-E4B-Uncensored-HauhauCS-Aggressive
curl -L -o ./models/HauhauCS/Gemma-4-E4B-Uncensored-HauhauCS-Aggressive/Gemma-4-E4B-Uncensored-HauhauCS-Aggressive-Q4_K_P.gguf \
  https://huggingface.co/HauhauCS/Gemma-4-E4B-Uncensored-HauhauCS-Aggressive/resolve/main/Gemma-4-E4B-Uncensored-HauhauCS-Aggressive-Q4_K_P.gguf
curl -L -o ./models/HauhauCS/Gemma-4-E4B-Uncensored-HauhauCS-Aggressive/mmproj-Gemma-4-E4B-Uncensored-HauhauCS-Aggressive-f16.gguf \
  https://huggingface.co/HauhauCS/Gemma-4-E4B-Uncensored-HauhauCS-Aggressive/resolve/main/mmproj-Gemma-4-E4B-Uncensored-HauhauCS-Aggressive-f16.gguf
```

Manual pre-download for the `26b` annotator:

```bash
mkdir -p ./models/nohurry/gemma-4-26B-A4B-it-heretic-GUFF
curl -L -o ./models/nohurry/gemma-4-26B-A4B-it-heretic-GUFF/gemma-4-26b-a4b-it-heretic.q4_k_m.gguf \
  https://huggingface.co/nohurry/gemma-4-26B-A4B-it-heretic-GUFF/resolve/main/gemma-4-26b-a4b-it-heretic.q4_k_m.gguf
curl -L -o ./models/nohurry/gemma-4-26B-A4B-it-heretic-GUFF/gemma-4-26B-A4B-it-heretic-mmproj.f16.gguf \
  https://huggingface.co/nohurry/gemma-4-26B-A4B-it-heretic-GUFF/resolve/main/gemma-4-26B-A4B-it-heretic-mmproj.f16.gguf
```

If automatic downloads fail, use the direct URLs in `cmd/imgsearch/default_model_assets.go` to pre-stage the files under `./models/`.

### Switching Models Reindexes Your Library

`imgsearch` versions the embedding configuration. Changing the search model path, mmproj path, embedding dimensions, prompt format, image size, image token cap, or retrieval instructions (Qwen3-VL only) creates a new model version.

Upgrading from a release whose default was Qwen3-VL-Embedding-2B switches existing installs that use the default paths to WeMM: the first start downloads about 2.2 GB and re-embeds the library once. Pass the Qwen 2B paths shown above to avoid this.

On startup after a model/config change, the app removes old embeddings and queues the library for re-embedding. Images and videos stay in the library, but search results are incomplete until the worker catches up. For large libraries, change model settings during idle time or back up `./data` first.

## System Recommendations

### Good GPU Or Unified Memory

The default search model is the best choice here too; spend extra memory on the larger annotator instead:

```bash
./imgsearch -llama-native-annotator-variant 26b
```

### CPU-Only Or Low VRAM

The default search model is already small (2B, Q4_K_M). Disable annotations first if memory is tight; it is usually the biggest remaining memory reduction.

```bash
./imgsearch -enable-annotations=false
```

For CPU-only, add:

```bash
-llama-native-use-gpu=false -llama-native-gpu-layers 0
```

If a low-VRAM GPU still runs out of memory with the default model, add smaller runtime knobs:

```bash
-llama-native-gpu-layers 20 -llama-native-batch-size 128 -llama-native-image-max-side 320
```

For `mise run serve`, no embedder override is needed. To skip annotations from a source checkout, run the binary directly:

```bash
go run ./cmd/imgsearch -enable-annotations=false
```

Use direct `./imgsearch` or `go run ./cmd/imgsearch` when you need flags that are not wired into a `mise` task.

### Search-Only Server

Use this when you mainly care about similarity/text search and want to avoid loading any annotation model:

```bash
./imgsearch -enable-annotations=false
```

This still embeds images and videos for search. It skips generated descriptions/tags, which is usually the largest memory and latency reduction after choosing the smaller search model.

### Large GPU And Better Annotations

On larger GPUs or high-memory unified-memory systems, you can try the 26B annotator for richer descriptions:

```bash
./imgsearch -llama-native-annotator-variant 26b
```

From a source checkout:

```bash
mise run "serve:8b:annotator-26b"
```

This is the heaviest local profile. If interactive search latency matters, run the UI/API without annotations and run a worker separately when you want to backfill annotations:

```bash
./imgsearch -mode=api -enable-annotations=false
./imgsearch -mode=worker -llama-native-annotator-variant 26b
```

Both processes must point at the same `-data-dir` if you split them. On a single GPU, split mode can still increase total memory if API and worker run at the same time; if memory is tight, run the worker as a batch backfill job and stop it before latency-sensitive searches.

### Quick Tuning Reference

| Symptom | First change to try |
| --- | --- |
| GPU out of memory on startup | Use the 2B search model, which is the default, or add `-enable-annotations=false` |
| GPU out of memory while embedding | Lower `-llama-native-gpu-layers`, then lower `-llama-native-batch-size` |
| System memory pressure on CPU | Use the 2B model, disable annotations, and lower `-llama-native-image-max-side` |
| Indexing is too slow but stable | Raise `-llama-native-gpu-layers` or `-llama-native-batch-size` one step at a time |
| Descriptions/tags are not needed | Keep `-enable-annotations=false` permanently |

## Annotation Settings

Descriptions, titles, summaries, and tags come from an annotation backend that you can change at runtime from the Atelier Settings page or through the API, without restarting:

- **Native** runs the bundled Gemma annotator in-process. Pick the `e4b` variant (default, lower memory) or `26b` (richer output, high-memory systems). Switching variants unloads and reloads the GGUF files, downloading them on first use. If you pinned custom paths with `-llama-native-annotator-model-path` / `-llama-native-annotator-mmproj-path`, the variant selector is locked to those files.
- **Remote server** sends images to any OpenAI-compatible chat-completions endpoint with vision support, such as llama-server, Ollama, LM Studio, vLLM, OpenAI, or OpenRouter. Configure the base URL (for example `http://127.0.0.1:11434/v1`), an optional API key, the model name, a request timeout, and the number of parallel requests. While a remote backend is selected, the native annotator is unloaded and no GGUF download happens at startup.

Existing annotations are kept when you switch. Use "Re-annotate all" to refresh the library with the new backend, keeping in mind that paid remote APIs bill per image.

The same settings are available at `GET`/`PUT /api/settings`, and `POST /api/settings/annotation/test` checks a remote server without saving. The worker picks up saved changes between jobs, also when it runs as a separate `-mode=worker` process sharing the same `-data-dir`.

## Security Model

`imgsearch` keeps a single trust boundary: the network address it binds to.

- The default bind is loopback (`127.0.0.1:8080`). If you can reach the address, you are trusted to use both the UI and the API.
- **The API is open by default.** With no API key and no API token, `/api/*` and `/media/*` need no credential. This makes the API easy to use for scripts and LLM agents, and it means that a non-loopback bind (`-addr 0.0.0.0:8080`) exposes the full API, including upload, delete and settings, to everyone who can reach it. Startup logs a `WARNING` in that case; it no longer refuses to start.
- **To require a credential**, create an API token in **Settings → API access**, or set a startup key with `-api-key` / `IMGSEARCH_API_KEY`. Then each API and media request must send a token or the key as `Authorization: Bearer <token>` or `X-Imgsearch-API-Key: <token>`. Tokens are stored as SHA-256 hashes, show in full only when created, and can be deleted in Settings. Deleting the last token opens the API again unless a startup key is set.
- Each load of the UI page (`/`) receives an `imgsearch_api_key` cookie that the API accepts, also when a credential is required. This is intentional: the UI must work without a token. The cookie is `HttpOnly`, `SameSite=Strict`, and `Secure` when served over TLS. It is signed with a secret that is stored in the database together with the startup key, so it survives restarts and stops working when the startup key changes. As a result, tokens stop scripts that do not load the UI page; they do not stop a person, or a script, that loads it first.
- Requests that a browser sends for another website are refused with `403` on `/api/*` and `/media/*` (`Sec-Fetch-Site`, or an `Origin` that is not this host), unless they carry a valid token or key. Without this, an open API would let any page you visit upload files or start jobs on your instance. Scripts, agents and `curl` do not send these headers.
- The stored remote annotation API key is used only for the stored base URL. A connection test, model list or save for another base URL must supply its own key.
- Not covered: there is no `Host` header check, so DNS rebinding against a loopback instance is possible. Use a reverse proxy with authentication if that matters to you.
- Stored media under `/media/images/` and `/media/videos/` sits behind the same rules as `/api/`, and directory paths answer `404` so the library can never be listed.
- `GET /llms.txt` is always open. It is the API reference for LLM agents and scripts, and it explains how to authenticate.
- Settings saved from the UI, including a remote annotation server API key, are stored in plaintext in the local SQLite database under `./data`. Treat the data directory as sensitive.
- If you expose the app beyond your own machine, put it behind a trusted reverse proxy that terminates TLS and enforces authentication. API tokens alone do not protect the UI.

The cookie model is documented in `meta/issues/054-harden-ui-api-cookie-auth.md`; the open default and tokens are in `meta/issues/api-tokens-and-open-default.md`.

## Notes

- The app binds to `127.0.0.1:8080` by default.
- Supported formats: JPEG, PNG, WEBP, and AVIF images; MP4, WebM, QuickTime, and Matroska videos. `scripts/import_images.sh` also converts GIFs to MP4 with ffmpeg.
- Embedding uses the in-process `llama-cpp-native` runtime with the WeMM-Embedding-2B GGUF pair by default.
- The default WeMM embedding files and the default Gemma `e4b` annotator files are downloaded automatically on first run when missing.
- Add `-enable-annotations=false` if you want to run the API without loading the Gemma annotation model.
- Add `-mode=api` or `-mode=worker` if you want to split the HTTP server and background worker into separate processes.
- `/api/*` routes are open by default. Create a token in Settings → API access, or set `-api-key <token>` (or `IMGSEARCH_API_KEY`), to require a credential; see Security Model.
- API clients authenticate with `X-Imgsearch-API-Key: <token>` or `Authorization: Bearer <token>`.
- The API reference for scripts and LLM agents is served at `/llms.txt` (source: `internal/webui/llms.txt`).
- Multipart uploads to `/api/upload` keep partial-success semantics: each uploaded file returns either IDs/digest data or an `error`, and mixed success/failure batches return `207 Multi-Status`.
- Upload limits are per file: images up to 64 MiB and videos up to 2048 MiB by default (`-max-image-upload-mb`, `-max-video-upload-mb`). An oversized file rejects the whole request with `413 Payload Too Large` and a JSON body naming the file, its media type, and `limit_bytes`. One upload request may run for up to `-upload-timeout` (default 30m) regardless of the server-wide read/write timeouts.
- The Atelier upload dialog takes any number of files and whole folders (drag a folder or use "Choose a folder"). Folder picks keep their relative path in the queue and send only the base name, and unsupported files are skipped client-side with a count. Large selections go out as sequential batches of at most 8 files or 4 GiB per `/api/upload` request; the server's own per-request guard is unchanged.
- Video transcription defaults to Parakeet ONNX when `-parakeet-onnxruntime-lib` is configured. Settings can instead select a transcribe.cpp GGUF model, downloaded on its first job. The optional CLI has its own build task and runtime flags; see [Video transcription](docs/video-transcription.md). Existing transcripts are not replaced by a model change.
- Data is stored in `./data` by default.
- The UI includes uploads, indexing status, gallery browsing, text and tag search, similar-image search (including by a pasted or dropped picture), a near-duplicate finder, manual title and tag editing, a similar-video Feed, and an annotation settings page.

## For Developers

Development-focused setup, tasks, integration checks, and lower-level runtime notes are in:

- `docs/development.md`
- `docs/architecture.md`
- `docs/mvp-plan.md`
- `docs/decisions.md`
