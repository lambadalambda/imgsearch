#!/usr/bin/env bash
# Keep setup best-effort, as in the original mise tasks; a failed build must stop.
set -u
source "$(dirname "${BASH_SOURCE[0]}")/native_defaults.sh"
preset="${1:-wemm}"
mode="${2:-all}"
shift 2
native_defaults "$preset" || exit $?
args=()
suffix=""
[[ "$preset" == qwen8b ]] && suffix=-8b
case "$mode" in
  all) ;;
  api) args=(-mode api -enable-annotations=false); suffix+=-api ;;
  worker) args=(-mode worker); suffix+=-worker ;;
  annotator-26b) suffix+=-annotator-26b ;;
  *) echo "unknown native serve mode: $mode" >&2; exit 2 ;;
esac
scripts/ensure_sqlite_vector_ready.sh
scripts/ensure_llama_cpp_native_build.sh
ort_lib="${PARAKEET_ONNXRUNTIME_LIB:-$(bash scripts/resolve_onnxruntime_lib.sh)}"
bin="${TMPDIR:-/tmp}/imgsearch-mise-serve${suffix}"
go build -o "$bin" ./cmd/imgsearch || exit $?
args+=(
  -vector-backend sqlite-vector
  -llama-native-model-path "$LLAMA_NATIVE_MODEL_PATH"
  -llama-native-mmproj-path "$LLAMA_NATIVE_MMPROJ_PATH"
  -llama-native-dimensions "$LLAMA_NATIVE_DIMS"
  -llama-native-gpu-layers "$LLAMA_NATIVE_GPU_LAYERS"
  -llama-native-use-gpu="$LLAMA_NATIVE_USE_GPU"
  -llama-native-context-size "$LLAMA_NATIVE_CONTEXT_SIZE"
  -llama-native-batch-size "$LLAMA_NATIVE_BATCH_SIZE"
  -llama-native-threads "$LLAMA_NATIVE_THREADS"
  -llama-native-image-max-side "$LLAMA_NATIVE_IMAGE_MAX_SIDE"
  -llama-native-image-max-tokens "$LLAMA_NATIVE_IMAGE_MAX_TOKENS"
)
if [[ "$mode" == annotator-26b ]]; then
  args+=(-llama-native-annotator-variant 26b)
fi
SQLITE_VECTOR_PATH="$(pwd)/tools/sqlite-vector/vector" exec "$bin" "${args[@]}" \
  -parakeet-onnxruntime-lib "$ort_lib" -parakeet-onnx-coreml="${PARAKEET_ONNX_COREML:-0}" "$@"
