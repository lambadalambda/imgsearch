"""Offline argument smoke tests for the native mise tasks (no models or builds)."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import tomllib
import unittest

ROOT = Path(__file__).resolve().parents[1]
TASKS = tomllib.loads((ROOT / "mise.toml").read_text())["tasks"]
WEMM = "lainsoykaf/WeMM-Embedding-2B-GGUF"
GEMMA = "HauhauCS/Gemma-4-E4B-Uncensored-HauhauCS-Aggressive"
COMMON = dict(GPU_LAYERS="99", USE_GPU="true", CONTEXT_SIZE="8192",
              BATCH_SIZE="512", THREADS="0", IMAGE_MAX_SIDE="384", IMAGE_MAX_TOKENS="0")


class NativeTasks(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="native tasks ")
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve()
        scripts = self.root / "scripts"
        scripts.mkdir()
        for name in ("native_defaults.sh", "native_serve.sh", "native_test.sh"):
            shutil.copy2(ROOT / "scripts" / name, scripts)
        for name in ("ensure_sqlite_vector_ready.sh", "ensure_llama_cpp_native_build.sh"):
            path = scripts / name
            path.write_text('#!/bin/sh\necho "' + name + '" >> "$SETUP_LOG"\n')
            path.chmod(0o755)
        (scripts / "resolve_onnxruntime_lib.sh").write_text(
            'echo resolve >> "$SETUP_LOG"\nprintf "/resolved ort/lib.so"\n')
        stub = self.root / "go"
        stub.write_text('''#!/usr/bin/env python3
import json, os, pathlib, shutil, sys
if sys.argv[1] == "build":
    with open(os.environ["BUILD_LOG"], "w") as f: json.dump(sys.argv[1:], f)
    if os.environ.get("BUILD_FAIL"): sys.exit(23)
    shutil.copy2(__file__, sys.argv[sys.argv.index("-o") + 1])
else:
    with open(os.environ["COMMAND_LOG"], "w") as f:
        json.dump({"args": sys.argv[1:], "env": dict(os.environ)}, f)
''')
        stub.chmod(0o755)
        self.env = {k: v for k, v in os.environ.items()
                    if not k.startswith(("LLAMA_NATIVE_", "PARAKEET_", "BENCH_"))}
        self.env.update(PATH=f"{self.root}:{os.environ['PATH']}", TMPDIR=str(self.root),
                        COMMAND_LOG=str(self.root / "command.json"),
                        BUILD_LOG=str(self.root / "build.json"),
                        SETUP_LOG=str(self.root / "setup.log"))

    def run_task(self, task, overrides=None):
        setup_log = self.root / "setup.log"
        setup_log.write_text("")
        result = subprocess.run(["bash", "-c", TASKS[task]["run"]], cwd=self.root,
                                env=self.env | (overrides or {}), capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        expected_setup = ["ensure_llama_cpp_native_build.sh"]
        if task.startswith("serve:"):
            expected_setup.insert(0, "ensure_sqlite_vector_ready.sh")
            if not (overrides or {}).get("PARAKEET_ONNXRUNTIME_LIB"):
                expected_setup.append("resolve")
        self.assertEqual(setup_log.read_text().splitlines(), expected_setup)
        return json.loads((self.root / "command.json").read_text())

    def defaults(self, qwen=False, gemma=False):
        if gemma:
            model = f"{GEMMA}/Gemma-4-E4B-Uncensored-HauhauCS-Aggressive-Q4_K_P.gguf"
            proj = f"{GEMMA}/mmproj-Gemma-4-E4B-Uncensored-HauhauCS-Aggressive-f16.gguf"
        elif qwen:
            model = "Qwen/Qwen3-VL-Embedding-8B-Q4_K_M.gguf"
            proj = "Qwen/mmproj-Qwen3-VL-Embedding-8B-f16.gguf"
        else:
            model = f"{WEMM}/WeMM-Embedding-2B-Q4_K_M.gguf"
            proj = f"{WEMM}/mmproj-WeMM-Embedding-2B-f16.gguf"
        values = COMMON | dict(MODEL_PATH=str(self.root / "models" / model),
                               MMPROJ_PATH=str(self.root / "models" / proj))
        if gemma:
            values["IMAGE_MAX_SIDE"] = "1024"
        else:
            values.update(DIMS="4096" if qwen else "2048",
                          PROMPT_FORMAT="qwen3vl" if qwen else "wemm")
        return values

    def test_serve_arguments(self):
        for task, mode, suffix in [("serve:run", [], ""), ("serve:8b:run", [], "-8b"),
                                   ("serve:api", ["-mode", "api", "-enable-annotations=false"], "-api"),
                                   ("serve:worker", ["-mode", "worker"], "-worker"),
                                   ("serve:8b:annotator-26b:run", [], "-8b-annotator-26b")]:
            defaults = self.defaults(qwen="8b" in task)
            for overrides in ({}, {"LLAMA_NATIVE_" + k: "" for k in defaults}
                              | {"PARAKEET_ONNXRUNTIME_LIB": "", "PARAKEET_ONNX_COREML": ""},
                              {"LLAMA_NATIVE_" + k: ("false" if k == "USE_GPU" else "custom value " + k)
                               for k in defaults} | {"PARAKEET_ONNXRUNTIME_LIB": "/custom ort/lib.so", "PARAKEET_ONNX_COREML": "1"}):
                with self.subTest(task=task, overrides=overrides):
                    command = self.run_task(task, overrides)
                    values = {k: overrides.get("LLAMA_NATIVE_" + k) or v for k, v in defaults.items()}
                    args = mode + ["-vector-backend", "sqlite-vector"]
                    for key, flag in [("MODEL_PATH", "model-path"), ("MMPROJ_PATH", "mmproj-path"),
                                      ("DIMS", "dimensions"), ("GPU_LAYERS", "gpu-layers"),
                                      ("USE_GPU", "use-gpu"), ("CONTEXT_SIZE", "context-size"),
                                      ("BATCH_SIZE", "batch-size"), ("THREADS", "threads"),
                                      ("IMAGE_MAX_SIDE", "image-max-side"), ("IMAGE_MAX_TOKENS", "image-max-tokens")]:
                        flag = "-llama-native-" + flag
                        args += [flag + "=" + values[key]] if key == "USE_GPU" else [flag, values[key]]
                    if "annotator" in task:
                        args += ["-llama-native-annotator-variant", "26b"]
                    args += ["-parakeet-onnxruntime-lib", overrides.get("PARAKEET_ONNXRUNTIME_LIB") or "/resolved ort/lib.so",
                             "-parakeet-onnx-coreml=" + (overrides.get("PARAKEET_ONNX_COREML") or "0")]
                    self.assertEqual(command["args"], args)
                    self.assertEqual(command["env"]["SQLITE_VECTOR_PATH"], str(self.root / "tools/sqlite-vector/vector"))
                    self.assertEqual(json.loads((self.root / "build.json").read_text()),
                                     ["build", "-o", str(self.root / ("imgsearch-mise-serve" + suffix)), "./cmd/imgsearch"])

    def test_native_test_and_bench_arguments(self):
        for task in ("llama-cpp-native-test", "llama-cpp-native-test-fixtures", "llama-cpp-native-bench",
                     "llama-cpp-native-bench-qwen8b", "llama-cpp-native-bench-gemma"):
            gemma = task.endswith("gemma")
            prefix = "LLAMA_NATIVE_GEMMA_" if gemma else "LLAMA_NATIVE_"
            defaults = {prefix + k: v for k, v in self.defaults(qwen=task.endswith("qwen8b"), gemma=gemma).items()}
            for overrides in ({}, {k: "" for k in defaults} | {"BENCH_TIME": "", "BENCH_COUNT": ""},
                              {k: ("false" if k.endswith("USE_GPU") else "custom value " + k) for k in defaults}
                              | {"BENCH_TIME": "5x", "BENCH_COUNT": "7"}):
                with self.subTest(task=task, overrides=overrides):
                    command = self.run_task(task, overrides)
                    for key, value in defaults.items():
                        self.assertEqual(command["env"][key], overrides.get(key) or value)
                    toggle = "RUN_LLAMACPP_NATIVE_GEMMA_BENCH" if gemma else "RUN_LLAMACPP_NATIVE_INTEGRATION"
                    self.assertEqual(command["env"][toggle], "1")
                    args = ["test", "./internal/embedder/llamacppnative", "-run"]
                    if "bench" in task:
                        args += ["^$", "-bench", "BenchmarkNativeAnnotateImage" if gemma else "BenchmarkNativeEmbedImage",
                                 "-benchtime=" + (overrides.get("BENCH_TIME") or "3x"),
                                 "-count=" + (overrides.get("BENCH_COUNT") or "3"), "-benchmem"]
                    else:
                        args += ["NativeFixtureRetrievalQuality" if task.endswith("fixtures") else
                                 "NativeEmbeddingsAreSemanticallyReasonable", "-v"]
                    self.assertEqual(command["args"], args)

    def test_extra_arguments_reach_commands(self):
        for task in ("serve:run", "serve:api", "llama-cpp-native-test", "llama-cpp-native-bench"):
            with self.subTest(task=task):
                result = subprocess.run(["bash", "-c", TASKS[task]["run"] + " -custom-flag 'two words'"],
                                        cwd=self.root, env=self.env, capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stderr)
                command = json.loads((self.root / "command.json").read_text())
                self.assertEqual(command["args"][-2:], ["-custom-flag", "two words"])

    def test_build_failure_does_not_start_server(self):
        result = subprocess.run(["bash", "-c", TASKS["serve:run"]["run"]], cwd=self.root,
                                env=self.env | {"BUILD_FAIL": "1"}, capture_output=True)
        self.assertEqual(result.returncode, 23)
        self.assertFalse((self.root / "command.json").exists())


if __name__ == "__main__":
    unittest.main()
