#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source_dir="$root/deps/transcribe.cpp"
build_dir="$source_dir/build"
if [[ ! -f "$source_dir/CMakeLists.txt" ]]; then
  printf '%s\n' 'Missing transcribe.cpp source. Run: git submodule update --init deps/transcribe.cpp' >&2
  exit 1
fi
# Keep the CLI self-contained and separate from the server's llama.cpp ggml.
# Extra options can select Vulkan or CUDA; upstream enables Metal on Apple Silicon.
extra=()
if [[ -n "${IMGSEARCH_TRANSCRIBE_CMAKE_ARGS:-}" ]]; then
  read -r -a extra <<< "$IMGSEARCH_TRANSCRIBE_CMAKE_ARGS"
fi
cmake -S "$source_dir" -B "$build_dir" \
  -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=OFF \
  -DTRANSCRIBE_BUILD_SHARED=OFF -DTRANSCRIBE_GGML_BACKEND_DL=OFF \
  -DTRANSCRIBE_BUILD_TESTS=OFF -DTRANSCRIBE_BUILD_EXAMPLES=ON \
  ${extra[@]+"${extra[@]}"}
cmake --build "$build_dir" --target transcribe-cli -j "${IMGSEARCH_TRANSCRIBE_BUILD_JOBS:-2}"
printf '\ntranscribe.cpp CLI: %s/bin/transcribe-cli\n' "$build_dir"
