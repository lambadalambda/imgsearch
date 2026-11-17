#!/usr/bin/env bash
# Native integration tests and benchmarks share the same exported runtime preset.
set -u
source "$(dirname "${BASH_SOURCE[0]}")/native_defaults.sh"
action="${1:-semantic}"
preset="${2:-wemm}"
shift 2
case "$action" in
  semantic) args=(-run NativeEmbeddingsAreSemanticallyReasonable -v) ;;
  fixtures) args=(-run NativeFixtureRetrievalQuality -v) ;;
  bench)
    benchmark=BenchmarkNativeEmbedImage
    [[ "$preset" == gemma ]] && benchmark=BenchmarkNativeAnnotateImage
    args=(-run '^$' -bench "$benchmark" -benchtime="${BENCH_TIME:-3x}" -count="${BENCH_COUNT:-3}" -benchmem) ;;
  *) echo "unknown native test action: $action" >&2; exit 2 ;;
esac
scripts/ensure_llama_cpp_native_build.sh
native_defaults "$preset" || exit $?
if [[ "$preset" == gemma ]]; then
  export RUN_LLAMACPP_NATIVE_GEMMA_BENCH=1
  export LLAMA_NATIVE_GEMMA_MODEL_PATH LLAMA_NATIVE_GEMMA_MMPROJ_PATH
  export LLAMA_NATIVE_GEMMA_GPU_LAYERS LLAMA_NATIVE_GEMMA_USE_GPU
  export LLAMA_NATIVE_GEMMA_CONTEXT_SIZE LLAMA_NATIVE_GEMMA_BATCH_SIZE LLAMA_NATIVE_GEMMA_THREADS
  export LLAMA_NATIVE_GEMMA_IMAGE_MAX_SIDE LLAMA_NATIVE_GEMMA_IMAGE_MAX_TOKENS
else
  prompt=wemm
  [[ "$preset" == qwen8b ]] && prompt=qwen3vl
  export RUN_LLAMACPP_NATIVE_INTEGRATION=1
  export LLAMA_NATIVE_PROMPT_FORMAT="${LLAMA_NATIVE_PROMPT_FORMAT:-$prompt}"
  export LLAMA_NATIVE_MODEL_PATH LLAMA_NATIVE_MMPROJ_PATH LLAMA_NATIVE_DIMS
  export LLAMA_NATIVE_GPU_LAYERS LLAMA_NATIVE_USE_GPU
  export LLAMA_NATIVE_CONTEXT_SIZE LLAMA_NATIVE_BATCH_SIZE LLAMA_NATIVE_THREADS
  export LLAMA_NATIVE_IMAGE_MAX_SIDE LLAMA_NATIVE_IMAGE_MAX_TOKENS
fi
exec go test ./internal/embedder/llamacppnative "${args[@]}" "$@"
