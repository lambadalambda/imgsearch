#!/usr/bin/env bash
# Shared native presets. Source from the repository root; empty overrides use defaults.
native_default() {
  local name="$1" value="$2"
  printf -v "$name" '%s' "${!name:-$value}"
}

native_defaults() {
  local preset="$1" prefix=LLAMA_NATIVE_ model mmproj dims=2048 side=384
  case "$preset" in
    wemm)
      model=models/lainsoykaf/WeMM-Embedding-2B-GGUF/WeMM-Embedding-2B-Q4_K_M.gguf
      mmproj=models/lainsoykaf/WeMM-Embedding-2B-GGUF/mmproj-WeMM-Embedding-2B-f16.gguf ;;
    qwen8b)
      model=models/Qwen/Qwen3-VL-Embedding-8B-Q4_K_M.gguf
      mmproj=models/Qwen/mmproj-Qwen3-VL-Embedding-8B-f16.gguf
      dims=4096 ;;
    gemma)
      prefix=LLAMA_NATIVE_GEMMA_
      model=models/HauhauCS/Gemma-4-E4B-Uncensored-HauhauCS-Aggressive/Gemma-4-E4B-Uncensored-HauhauCS-Aggressive-Q4_K_P.gguf
      mmproj=models/HauhauCS/Gemma-4-E4B-Uncensored-HauhauCS-Aggressive/mmproj-Gemma-4-E4B-Uncensored-HauhauCS-Aggressive-f16.gguf
      side=1024 ;;
    *) echo "unknown native preset: $preset" >&2; return 2 ;;
  esac
  native_default "${prefix}MODEL_PATH" "$(pwd)/$model"
  native_default "${prefix}MMPROJ_PATH" "$(pwd)/$mmproj"
  if [[ "$preset" != gemma ]]; then
    native_default LLAMA_NATIVE_DIMS "$dims"
  fi
  native_default "${prefix}GPU_LAYERS" 99
  native_default "${prefix}USE_GPU" true
  native_default "${prefix}CONTEXT_SIZE" 8192
  native_default "${prefix}BATCH_SIZE" 512
  native_default "${prefix}THREADS" 0
  native_default "${prefix}IMAGE_MAX_SIDE" "$side"
  native_default "${prefix}IMAGE_MAX_TOKENS" 0
}
