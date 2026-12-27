"""Regression tests for the PEFT audit fixes.

These tests are intentionally self-contained: they exercise public services,
routers and generated artifacts without downloading models or datasets.
"""

import asyncio
import json
import re
import shutil
import sys
import uuid
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from main import app  # noqa: E402
from config import settings  # noqa: E402
from models.schemas import TrainingConfig  # noqa: E402
from services.code_generator import CodeGenerator  # noqa: E402
from services.dataset_processor import DatasetProcessor  # noqa: E402
from services.eval_service import _extract_texts  # noqa: E402
from services.quantization_service import QuantizationService  # noqa: E402
from models.schemas import QuantizationMethod  # noqa: E402
from utils.compute_estimator import ComputeEstimator  # noqa: E402
from routers.training import ConnectionManager  # noqa: E402

client = TestClient(app)


# ---------------------------------------------------------------------------
# Validation: schema errors are 400, malformed/missing requests stay 422
# ---------------------------------------------------------------------------

class TestValidationStatusCodes:
    def test_value_error_on_dataset_id_returns_400(self):
        resp = client.post("/api/validate-dataset", json={"dataset_id": "../../etc/passwd"})
        assert resp.status_code == 400

    def test_missing_required_field_returns_422(self):
        resp = client.post("/api/validate-dataset", json={})
        # dataset_id is optional on DatasetUploadRequest, so use start-training
        # which requires `config`.
        assert resp.status_code in (200, 400, 404)
        resp2 = client.post("/api/start-training", json={})
        assert resp2.status_code == 422

    def test_invalid_code_type_returns_400(self):
        resp = client.post("/api/generate-code", json={"code_type": "evil; rm -rf /", "config": {}})
        assert resp.status_code == 400

    def test_unknown_training_config_field_is_rejected(self):
        resp = client.post(
            "/api/start-training",
            json={"config": {"model_id": "gpt2", "dataset_id": "x.jsonl", "shell": "oops"}},
        )
        assert resp.status_code in (400, 422)

    def test_unsupported_codegen_target_modules_rejected(self):
        gen = CodeGenerator()
        with pytest.raises(ValueError):
            gen.generate_finetuning_script(
                {"model_id": "gpt2"},
                {"lora_config": {"target_modules": ["q_proj']\nimport os; os.system('id')"]}},
            )

    def test_invalid_model_id_in_codegen_rejected(self):
        gen = CodeGenerator()
        with pytest.raises(ValueError):
            gen.generate_inference_script({"model_id": 'gpt2"; import os'}, {})


# ---------------------------------------------------------------------------
# Security: no repository code execution / no leaked internals
# ---------------------------------------------------------------------------

class TestSecurityHardening:
    def test_no_trust_remote_code_true_in_backend_sources(self):
        offenders = []
        pattern = re.compile(r"trust_remote_code\s*[\"']?\s*[:=]\s*True")
        for path in BACKEND_DIR.rglob("*.py"):
            if "tests" in path.parts or ".venv" in path.parts:
                continue
            text = path.read_text(encoding="utf-8", errors="ignore")
            if pattern.search(text):
                offenders.append(path.relative_to(BACKEND_DIR))
        assert offenders == []

    def test_general_exception_handler_does_not_leak_exception_text(self):
        from main import general_exception_handler

        response = asyncio.run(
            general_exception_handler(None, RuntimeError("secret-token /etc/passwd"))
        )
        body = json.loads(response.body)
        assert body["detail"] is None
        assert "secret-token" not in json.dumps(body)
        assert body["status_code"] == 500

    def test_hf_tokenizer_info_error_is_sanitized(self, monkeypatch):
        from utils.hf_utils import HuggingFaceClient
        from transformers import AutoTokenizer

        def boom(*args, **kwargs):
            raise RuntimeError("internal-path-/root/secret")

        monkeypatch.setattr(AutoTokenizer, "from_pretrained", boom)
        info = HuggingFaceClient().get_tokenizer_info("gpt2")
        assert info.get("error") == "Tokenizer information unavailable"
        assert "internal-path" not in json.dumps(info)


# ---------------------------------------------------------------------------
# Generated code templates
# ---------------------------------------------------------------------------

class TestGeneratedTemplates:
    CONFIG = {
        "model_id": "gpt2",
        "dataset_id": "data.jsonl",
        "use_lora": True,
        "quantization": "4bit",
        "lora_config": {
            "r": 8,
            "lora_alpha": 16,
            "lora_dropout": 0.05,
            "target_modules": ["q_proj", "v_proj"],
            "bias": "none",
            "task_type": "CAUSAL_LM",
        },
    }

    def _generate(self):
        gen = CodeGenerator()
        info = {"model_id": "gpt2", "parameter_size": "124M"}
        return {
            "inference": gen.generate_inference_script(info, self.CONFIG).code,
            "gradio": gen.generate_gradio_app(info, self.CONFIG).code,
            "api": gen.generate_api_wrapper(info, self.CONFIG).code,
            "finetuning": gen.generate_finetuning_script(info, self.CONFIG).code,
            "readme": gen.generate_readme(info, self.CONFIG, {}).code,
        }

    def test_generated_code_never_enables_remote_code(self):
        codes = self._generate()
        for name, code in codes.items():
            assert "trust_remote_code=True" not in code, name
            assert '"trust_remote_code": True' not in code, name

    def test_lora_wrappers_resolve_base_model_from_adapter_config(self):
        codes = self._generate()
        for name in ("inference", "gradio", "api"):
            assert "PeftConfig.from_pretrained" in codes[name], name
            assert "base_model_name_or_path" in codes[name], name

    def test_api_wrapper_uses_lifespan_not_deprecated_on_event(self):
        code = self._generate()["api"]
        assert "@app.on_event" not in code
        assert "lifespan=lifespan" in code
        assert "MODEL_PATH" in code

    def test_finetuning_script_fixes(self):
        code = self._generate()["finetuning"]
        assert "processing_class=tokenizer" in code
        assert "tokenizer=tokenizer" not in code
        assert "eval_steps=EVAL_STEPS if tokenized_eval is not None else None" not in code
        assert "attention_mask" in code
        assert "LORA_TARGET_MODULES = ['q_proj', 'v_proj']" in code
        assert "trust_remote_code" in code  # present, but set to False
        assert "trust_remote_code=False" in code or "trust_remote_code\": False" in code

    def test_generated_python_compiles(self):
        codes = self._generate()
        for name in ("inference", "gradio", "api", "finetuning"):
            compile(codes[name], f"{name}.py", "exec")


# ---------------------------------------------------------------------------
# Dataset processing: labels and path containment
# ---------------------------------------------------------------------------

class TestDatasetProcessorRegressions:
    class FakeTokenizer:
        pad_token = "<pad>"
        eos_token = "<eos>"
        pad_token_id = 1
        eos_token_id = 1

        def __call__(self, texts, **kwargs):
            rows = [[5, 6, 1, 1] for _ in texts]
            return {
                "input_ids": rows,
                "attention_mask": [[1, 1, 1, 0] for _ in texts],
            }

    def test_pad_equals_eos_keeps_eos_supervised(self, monkeypatch):
        from datasets import Dataset
        import transformers

        processor = DatasetProcessor()
        filename = f"audit-pad-eos-{uuid.uuid4().hex}.jsonl"
        path = Path(settings.datasets_dir) / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('{"text": "hello"}\n', encoding="utf-8")

        monkeypatch.setattr(
            "datasets.load_dataset",
            lambda *args, **kwargs: Dataset.from_list([{"text": "hello"}]),
        )
        monkeypatch.setattr(
            transformers.AutoTokenizer,
            "from_pretrained",
            lambda *args, **kwargs: self.FakeTokenizer(),
        )

        try:
            result = asyncio.run(
                processor.get_tokenized_dataset(
                    filename,
                    tokenizer_name="fake-tokenizer",
                    max_seq_length=4,
                    validation_split=0.0,
                    seed=42,
                )
            )
            labels = result[0]["labels"]
            # Token 1 at position 2 is EOS (mask=1) and must stay supervised;
            # the trailing pad copy (mask=0) is masked.
            assert labels == [5, 6, 1, -100]
        finally:
            path.unlink(missing_ok=True)
            cache_root = Path(settings.datasets_dir) / "tokenized"
            if cache_root.exists():
                shutil.rmtree(cache_root, ignore_errors=True)

    def test_get_tokenized_dataset_rejects_paths_outside_datasets_dir(self, tmp_path):
        processor = DatasetProcessor()
        outside = tmp_path / "outside.jsonl"
        outside.write_text('{"text": "x"}\n', encoding="utf-8")
        with pytest.raises((ValueError, FileNotFoundError)):
            asyncio.run(
                processor.get_tokenized_dataset(
                    str(outside), tokenizer_name="fake", max_seq_length=8
                )
            )
        with pytest.raises(ValueError):
            asyncio.run(
                processor.get_tokenized_dataset(
                    "../config.py", tokenizer_name="fake", max_seq_length=8
                )
            )

    def test_validate_dataset_rejects_unknown_format(self, tmp_path):
        processor = DatasetProcessor()
        sample = tmp_path / "x.xml"
        sample.write_text("<x/>", encoding="utf-8")
        with pytest.raises(Exception):
            asyncio.run(processor.validate_dataset(str(sample), format="xml"))


# ---------------------------------------------------------------------------
# Eval service helpers
# ---------------------------------------------------------------------------

class _FakeDataset:
    def __init__(self, rows):
        self.rows = rows
        self.column_names = list(rows[0].keys()) if rows else []

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return self.rows[index]


class TestEvalServiceHelpers:
    def test_extract_texts_handles_multiple_schemas(self):
        assert _extract_texts(_FakeDataset([{"text": "plain"}])) == ["plain"]
        assert _extract_texts(_FakeDataset([{"prompt": "p", "completion": "c"}])) == ["p\n\nc"]
        instruction = _extract_texts(
            _FakeDataset([{"instruction": "do", "input": "in", "output": "out"}])
        )
        assert instruction and "### Instruction:" in instruction[0] and "out" in instruction[0]
        assert _extract_texts(_FakeDataset([{"foo": "bar"}])) == ["bar"]
        assert _extract_texts(_FakeDataset([])) == []


# ---------------------------------------------------------------------------
# Experiments: metrics parsing, artifact traversal, no path leaks
# ---------------------------------------------------------------------------

class TestExperimentEndpoints:
    def _make_dirs(self, job_id):
        exp_dir = Path(settings.experiments_dir) / job_id
        out_dir = Path(settings.outputs_dir) / job_id
        exp_dir.mkdir(parents=True, exist_ok=True)
        out_dir.mkdir(parents=True, exist_ok=True)
        return exp_dir, out_dir

    def _cleanup(self, job_id):
        for base in (settings.experiments_dir, settings.outputs_dir):
            shutil.rmtree(Path(base) / job_id, ignore_errors=True)

    def test_eval_endpoint_parses_metrics_jsonl_and_eval_metrics(self):
        job_id = f"audit-eval-{uuid.uuid4().hex[:8]}"
        exp_dir, out_dir = self._make_dirs(job_id)
        try:
            with open(exp_dir / "metrics.jsonl", "w", encoding="utf-8") as fh:
                fh.write(json.dumps({"step": 1, "loss": 3.0, "timestamp": "2026-01-01T00:00:00"}) + "\n")
                fh.write(json.dumps({"step": 2, "loss": 1.25, "gpu_mem_allocated": 1024 ** 3, "timestamp": "2026-01-01T00:01:00"}) + "\n")
            (exp_dir / "eval_metrics.json").write_text(
                json.dumps({"perplexity": 4.5, "eval_samples": 20}), encoding="utf-8"
            )
            resp = client.get(f"/api/experiment/{job_id}/eval")
            assert resp.status_code == 200
            metrics = resp.json()["metrics"]
            assert metrics["perplexity"] == 4.5
            assert metrics["final_loss"] == 1.25
            assert metrics["peak_memory_mb"] == 1024.0
            assert metrics["training_time_seconds"] == 60.0
            assert metrics["total_steps"] == 2
        finally:
            self._cleanup(job_id)

    def test_metadata_artifacts_are_relative_names(self):
        job_id = f"audit-meta-{uuid.uuid4().hex[:8]}"
        exp_dir, _ = self._make_dirs(job_id)
        try:
            (exp_dir / "config.json").write_text(json.dumps({"seed": 7}), encoding="utf-8")
            resp = client.get(f"/api/experiment/{job_id}/metadata")
            assert resp.status_code == 200
            body = resp.json()
            assert body["seed"] == 7
            assert body["artifacts"]["Config"] == "config.json"
            assert all(not str(v).startswith("/") and ":" not in str(v) for v in body["artifacts"].values())
        finally:
            self._cleanup(job_id)

    def test_artifact_endpoint_rejects_unknown_and_traversal_names(self):
        job_id = f"audit-art-{uuid.uuid4().hex[:8]}"
        exp_dir, _ = self._make_dirs(job_id)
        try:
            (exp_dir / "config.json").write_text(json.dumps({"seed": 1}), encoding="utf-8")
            ok = client.get(f"/api/experiment/{job_id}/artifact/config.json")
            assert ok.status_code == 200
            bad = client.get(f"/api/experiment/{job_id}/artifact/..%2F..%2Fconfig.py")
            assert bad.status_code in (400, 404)
            unknown = client.get(f"/api/experiment/{job_id}/artifact/secret.txt")
            assert unknown.status_code == 404
        finally:
            self._cleanup(job_id)

    def test_run_evaluation_rejects_missing_model_and_bad_dataset(self):
        job_id = f"audit-run-{uuid.uuid4().hex[:8]}"
        try:
            resp = client.post(f"/api/experiment/{job_id}/evaluate")
            assert resp.status_code == 404

            out_dir = Path(settings.outputs_dir) / job_id
            (out_dir / "final_model").mkdir(parents=True, exist_ok=True)
            (out_dir / "config.json").write_text(
                json.dumps({"dataset_id": "../../etc/passwd"}), encoding="utf-8"
            )
            resp = client.post(f"/api/experiment/{job_id}/evaluate")
            assert resp.status_code == 400
        finally:
            shutil.rmtree(Path(settings.outputs_dir) / job_id, ignore_errors=True)


# ---------------------------------------------------------------------------
# Dataset upload / validation endpoints
# ---------------------------------------------------------------------------

class TestDatasetEndpoints:
    def test_upload_rejects_unknown_extension(self):
        resp = client.post(
            "/api/upload-dataset",
            files={"file": ("audit-bad.txt", b"hello", "text/plain")},
        )
        assert resp.status_code == 400

    def test_upload_and_duplicate_rejected(self):
        filename = f"audit-upload-{uuid.uuid4().hex[:8]}.jsonl"
        path = Path(settings.datasets_dir) / filename
        try:
            resp = client.post(
                "/api/upload-dataset",
                files={"file": (filename, b'{"text": "hello world"}\n', "application/json")},
            )
            assert resp.status_code == 200, resp.text
            assert resp.json()["dataset_id"] == filename

            dup = client.post(
                "/api/upload-dataset",
                files={"file": (filename, b'{"text": "again"}\n', "application/json")},
            )
            assert dup.status_code == 409
        finally:
            path.unlink(missing_ok=True)

    def test_upload_enforces_size_limit(self, monkeypatch):
        import routers.datasets as datasets_router

        monkeypatch.setattr(datasets_router, "MAX_UPLOAD_BYTES", 8)
        filename = f"audit-big-{uuid.uuid4().hex[:8]}.jsonl"
        path = Path(settings.datasets_dir) / filename
        try:
            resp = client.post(
                "/api/upload-dataset",
                files={"file": (filename, b'{"text": "way more than eight bytes"}\n', "application/json")},
            )
            assert resp.status_code == 413
            assert not path.exists()
            leftovers = list(Path(settings.datasets_dir).glob(".upload-*.tmp"))
            assert leftovers == []
        finally:
            path.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# Quantization service
# ---------------------------------------------------------------------------

class TestQuantizationService:
    def test_zero_byte_model_does_not_divide_by_zero(self, tmp_path, monkeypatch):
        service = QuantizationService()
        model_name = f"audit-empty-{uuid.uuid4().hex[:8]}"
        model_dir = service.models_dir / model_name
        model_dir.mkdir(parents=True, exist_ok=True)
        (model_dir / "empty.bin").write_bytes(b"")
        try:
            result = asyncio.run(
                service.quantize_model(model_name, QuantizationMethod.GGUF, bits=4)
            )
            assert result.compression_ratio == 1.0
            assert result.estimated_memory_reduction == 0.0
            assert result.simulated is True
            out_dir = Path(result.output_path)
            assert (out_dir / "quantization_manifest.json").is_file()
            manifest = json.loads((out_dir / "quantization_manifest.json").read_text(encoding="utf-8"))
            assert manifest["simulated"] is True

            comparison = asyncio.run(service.compare_quantization_methods(model_name))
            assert comparison["original_size_mb"] == 0.0
            for entry in comparison["comparisons"].values():
                assert entry["compression_ratio"] == 1.0

            with pytest.raises(ValueError):
                asyncio.run(service.quantize_model("../../etc", QuantizationMethod.GGUF, 4))
        finally:
            shutil.rmtree(model_dir, ignore_errors=True)
            shutil.rmtree(
                service.models_dir / f"{model_name}_quantized_gguf_4bit", ignore_errors=True
            )


# ---------------------------------------------------------------------------
# Training router helpers
# ---------------------------------------------------------------------------

class TestTrainingRouterHelpers:
    def test_connection_manager_disconnect_is_idempotent(self):
        manager = ConnectionManager()
        marker = object()
        manager.active_connections["job"] = [marker]
        # Unknown job, registered socket twice, then unknown again: none raise.
        manager.disconnect("missing", marker)
        manager.disconnect("job", marker)
        manager.disconnect("job", marker)
        assert "job" not in manager.active_connections

    def test_hyperparameter_request_validator(self):
        resp = client.post(
            "/api/recommend-hyperparameters",
            json={"model_id": "gpt2", "dataset_id": "../secret"},
        )
        assert resp.status_code == 400


# ---------------------------------------------------------------------------
# Compute estimator
# ---------------------------------------------------------------------------

class TestComputeEstimatorFixes:
    def test_throughput_scales_linearly_with_batch_size(self):
        at4 = ComputeEstimator.calculate_throughput(7_000_000_000, 4, 512, "A100")
        at8 = ComputeEstimator.calculate_throughput(7_000_000_000, 8, 512, "A100")
        assert at4 > 0
        assert at8 == pytest.approx(at4 * 2, rel=1e-6)

    def test_estimate_training_memory_honours_precision(self):
        fp16 = ComputeEstimator.estimate_training_memory(
            1_000_000_000, 1, 512, precision="fp16", quantization=None
        )
        fp32 = ComputeEstimator.estimate_training_memory(
            1_000_000_000, 1, 512, precision="fp32", quantization=None
        )
        assert fp32["model_memory_gb"] > fp16["model_memory_gb"]

    def test_estimate_training_memory_rejects_bad_inputs(self):
        with pytest.raises(ValueError):
            ComputeEstimator.estimate_training_memory(100, 0, 512)
        with pytest.raises(ValueError):
            ComputeEstimator.estimate_training_memory(100, 1, 512, precision="int3")

    def test_training_time_rejects_non_positive_throughput(self):
        with pytest.raises(ValueError):
            ComputeEstimator.estimate_training_time(100, 1, 4, 1, samples_per_second=0)

    def test_recommend_batch_size_never_returns_zero(self):
        result = ComputeEstimator.recommend_batch_size(
            num_params=1_000_000_000_000,
            available_vram_gb=1.0,
            seq_length=512,
            quantization=None,
        )
        assert result == 1

    def test_model_analyzer_precision_estimates_are_distinct(self):
        from services.model_analyzer import ModelAnalyzer

        analyzer = ModelAnalyzer()
        estimates = analyzer.estimate_memory_requirements(1_000_000_000)
        assert estimates["inference_fp16"] > estimates["inference_int8"] > estimates["inference_int4"]
        assert estimates["training_full_fp16"] > estimates["training_lora_fp16"] > estimates["training_qlora_4bit"]

    def test_analyzer_returns_sanitized_error(self):
        from services.model_analyzer import ModelAnalyzer

        analyzer = ModelAnalyzer()

        def boom(*args, **kwargs):
            raise RuntimeError("secret internal /srv/model path")

        with patch.object(analyzer.hf_client, "get_model_info", side_effect=boom):
            with pytest.raises(Exception) as excinfo:
                asyncio.run(analyzer.analyze_model("gpt2"))
        assert "secret" not in str(excinfo.value)


# ---------------------------------------------------------------------------
# Frontend static checks (build-breaking missing modules / leaked hosts)
# ---------------------------------------------------------------------------

class TestFrontendConsistency:
    FRONTEND_DIR = BACKEND_DIR.parent / "frontend"

    def test_shared_lib_modules_exist(self):
        for name in ("api.ts", "utils.ts", "theme-provider.tsx", "animations.tsx", "websocket.ts"):
            assert (self.FRONTEND_DIR / "lib" / name).is_file(), name

    def test_components_do_not_hardcode_backend_host_or_remote_code(self):
        for path in (self.FRONTEND_DIR / "components").glob("*.tsx"):
            text = path.read_text(encoding="utf-8")
            assert "http://localhost:8000" not in text, path.name
            assert "ws://localhost:8000" not in text, path.name
            assert "trust_remote_code=True" not in text, path.name

    def test_training_uses_job_access_token_for_websocket(self):
        text = (self.FRONTEND_DIR / "components" / "Training.tsx").read_text(encoding="utf-8")
        assert "access_token" in text
        assert "wsManager.connect" in text
        assert "trainingAccessToken" in text
