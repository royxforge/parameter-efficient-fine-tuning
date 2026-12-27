import json
from datetime import datetime
from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

from routers.deps import training_service
from utils.logger import get_logger
from utils.security import (
    new_error_id,
    safe_child_path,
    validate_dataset_id,
)
from config import settings

logger = get_logger(__name__)

router = APIRouter()

# Only these artifacts can be fetched through the download endpoint. The
# previous implementation accepted arbitrary names and joined them onto the
# experiment directory, allowing path traversal.
ARTIFACT_MAP = {
    "Metrics JSON": "metrics.json",
    "Metrics Log": "metrics.jsonl",
    "Training Metrics": "training_metrics.json",
    "Evaluation Metrics": "eval_metrics.json",
    "Loss Graph": "loss.png",
    "Config": "config.json",
    "Model Card": "model_card.json",
}
ALLOWED_ARTIFACTS = frozenset(ARTIFACT_MAP.values())


def _read_json(path: Path):
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError) as exc:
        logger.warning(f"Failed to read {path.name}: {exc}")
        return None


def _parse_metrics_jsonl(path: Path) -> dict:
    """Summarise Trainer callback logs written by TrainingService."""
    logs = []
    try:
        with open(path, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    entry = json.loads(line)
                except ValueError:
                    continue
                if isinstance(entry, dict):
                    logs.append(entry)
    except OSError as exc:
        logger.warning(f"Failed to read metrics log: {exc}")
        return {}

    if not logs:
        return {}

    final_loss = None
    for entry in reversed(logs):
        if entry.get("loss") is not None:
            final_loss = entry["loss"]
            break
        if entry.get("train_loss") is not None:
            final_loss = entry["train_loss"]
            break
    if final_loss is None:
        for entry in reversed(logs):
            if entry.get("eval_loss") is not None:
                final_loss = entry["eval_loss"]
                break

    steps = [entry.get("step") for entry in logs if isinstance(entry.get("step"), (int, float))]
    total_steps = int(max(steps)) if steps else len(logs)

    peak_memory_mb = None
    for entry in logs:
        for key, is_bytes in (("gpu_mem_allocated", True), ("gpu_mem_reserved", True), ("gpu_memory_mb", False)):
            value = entry.get(key)
            if isinstance(value, (int, float)) and value > 0:
                mb = value / (1024 * 1024) if is_bytes else float(value)
                if peak_memory_mb is None or mb > peak_memory_mb:
                    peak_memory_mb = mb

    training_time_seconds = None
    timestamps = []
    for entry in logs:
        stamp = entry.get("timestamp")
        if isinstance(stamp, str):
            try:
                timestamps.append(datetime.fromisoformat(stamp))
            except ValueError:
                pass
    if len(timestamps) >= 2:
        delta = (timestamps[-1] - timestamps[0]).total_seconds()
        if delta >= 0:
            training_time_seconds = delta

    return {
        "final_loss": final_loss,
        "total_steps": total_steps,
        "peak_memory_mb": round(peak_memory_mb, 1) if peak_memory_mb is not None else None,
        "training_time_seconds": training_time_seconds,
    }


def _collect_eval_metrics(experiment_dir: Path, job_dir: Path):
    """Merge the metrics files produced by training and evaluation."""
    metrics: dict = {}
    found = False

    legacy_file = experiment_dir / "metrics.json"
    if legacy_file.is_file():
        data = _read_json(legacy_file)
        if isinstance(data, dict):
            found = True
            training_logs = data.get("training_logs") or []
            if training_logs and isinstance(training_logs, list) and isinstance(training_logs[-1], dict):
                metrics["final_loss"] = training_logs[-1].get("loss")
                metrics["total_steps"] = len(training_logs)
                peak = max(
                    (log.get("gpu_memory_mb", 0) or 0 for log in training_logs if isinstance(log, dict)),
                    default=0,
                )
                metrics["peak_memory_mb"] = peak or None
            if data.get("perplexity") is not None:
                metrics["perplexity"] = data.get("perplexity")
            if data.get("training_time") is not None:
                metrics["training_time_seconds"] = data.get("training_time")

    metrics_log = experiment_dir / "metrics.jsonl"
    if metrics_log.is_file():
        summary = _parse_metrics_jsonl(metrics_log)
        if summary:
            found = True
            for key, value in summary.items():
                if value is not None and metrics.get(key) is None:
                    metrics[key] = value

    eval_file = experiment_dir / "eval_metrics.json"
    if eval_file.is_file():
        data = _read_json(eval_file)
        if isinstance(data, dict):
            found = True
            if data.get("perplexity") is not None:
                metrics["perplexity"] = data.get("perplexity")
            if data.get("eval_samples") is not None:
                metrics["eval_samples"] = data.get("eval_samples")

    trainer_file = job_dir / "training_metrics.json"
    if trainer_file.is_file():
        data = _read_json(trainer_file)
        if isinstance(data, dict):
            found = True
            if metrics.get("final_loss") is None and data.get("train_loss") is not None:
                metrics["final_loss"] = data.get("train_loss")
            if metrics.get("training_time_seconds") is None and data.get("train_runtime") is not None:
                metrics["training_time_seconds"] = data.get("train_runtime")
            if metrics.get("total_steps") is None and data.get("step") is not None:
                try:
                    metrics["total_steps"] = int(data.get("step"))
                except (TypeError, ValueError):
                    pass
            if metrics.get("peak_memory_mb") is None:
                for key in ("gpu_mem_allocated", "gpu_mem_reserved"):
                    value = data.get(key)
                    if isinstance(value, (int, float)) and value > 0:
                        metrics["peak_memory_mb"] = round(value / (1024 * 1024), 1)
                        break

    if not found:
        return None

    for key in (
        "perplexity",
        "final_loss",
        "training_time_seconds",
        "peak_memory_mb",
        "total_steps",
        "eval_samples",
    ):
        metrics.setdefault(key, None)
    return metrics


@router.get("/api/experiment/{job_id}/eval")
async def get_experiment_eval(job_id: str):
    """Get evaluation metrics and model card for a training job."""
    try:
        experiment_dir = safe_child_path(Path(settings.experiments_dir), job_id)
        job_dir = safe_child_path(Path(settings.outputs_dir), job_id)

        result: dict = {"job_id": job_id, "metrics": None, "model_card": None}
        result["metrics"] = _collect_eval_metrics(experiment_dir, job_dir)

        model_card_file = experiment_dir / "model_card.json"
        if not model_card_file.is_file():
            model_card_file = job_dir / "model_card.json"

        if model_card_file.is_file():
            card = _read_json(model_card_file)
            if isinstance(card, dict):
                result["model_card"] = card

        return result

    except HTTPException:
        raise
    except Exception as e:
        error_id = new_error_id()
        logger.error(f"Failed to get experiment eval (error_id={error_id}): {e}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Failed to load experiment evaluation (error_id={error_id})",
        )


@router.get("/api/experiment/{job_id}/metadata")
async def get_experiment_metadata(job_id: str):
    """Get experiment metadata including config and artifacts list."""
    try:
        experiment_dir = safe_child_path(Path(settings.experiments_dir), job_id)
        job_dir = safe_child_path(Path(settings.outputs_dir), job_id)

        result = {
            "experiment_id": job_id,
            "seed": None,
            "config": None,
            "artifacts": {},
        }

        config_file = experiment_dir / "config.json"
        if not config_file.is_file():
            config_file = job_dir / "config.json"

        if config_file.is_file():
            config_data = _read_json(config_file)
            if isinstance(config_data, dict):
                result["config"] = config_data
                result["seed"] = config_data.get("seed", 42)

        artifacts_to_check = [
            ("metrics.json", "Metrics JSON"),
            ("metrics.jsonl", "Metrics Log"),
            ("training_metrics.json", "Training Metrics"),
            ("eval_metrics.json", "Evaluation Metrics"),
            ("loss.png", "Loss Graph"),
            ("config.json", "Config"),
            ("model_card.json", "Model Card"),
        ]

        for filename, display_name in artifacts_to_check:
            file_path = experiment_dir / filename
            if not file_path.is_file():
                file_path = job_dir / filename
            if file_path.is_file():
                # Return the relative artifact name, never an absolute server
                # path, so the response cannot disclose the host layout.
                result["artifacts"][display_name] = filename

        return result

    except HTTPException:
        raise
    except Exception as e:
        error_id = new_error_id()
        logger.error(f"Failed to get experiment metadata (error_id={error_id}): {e}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Failed to load experiment metadata (error_id={error_id})",
        )


@router.get("/api/experiment/{job_id}/artifact/{artifact_name}")
async def download_experiment_artifact(job_id: str, artifact_name: str):
    """Download a specific experiment artifact."""
    try:
        experiment_dir = safe_child_path(Path(settings.experiments_dir), job_id)
        job_dir = safe_child_path(Path(settings.outputs_dir), job_id)

        filename = ARTIFACT_MAP.get(artifact_name, artifact_name)
        if filename not in ALLOWED_ARTIFACTS:
            raise HTTPException(status_code=404, detail="Artifact not found")

        file_path = safe_child_path(experiment_dir, filename)
        if not file_path.is_file():
            candidate = safe_child_path(job_dir, filename)
            if not candidate.is_file():
                raise HTTPException(status_code=404, detail="Artifact not found")
            file_path = candidate

        media_type = "application/json"
        if filename.endswith(".png"):
            media_type = "image/png"
        elif filename.endswith(".pdf"):
            media_type = "application/pdf"
        elif filename.endswith(".jsonl"):
            media_type = "application/x-ndjson"

        return FileResponse(
            path=str(file_path),
            filename=filename,
            media_type=media_type,
        )

    except HTTPException:
        raise
    except Exception as e:
        error_id = new_error_id()
        logger.error(f"Failed to download artifact (error_id={error_id}): {e}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Failed to download artifact (error_id={error_id})",
        )


@router.post("/api/experiment/{job_id}/evaluate")
async def run_evaluation(job_id: str):
    """Run evaluation on a completed training job."""
    try:
        from services.eval_service import EvalService

        model_path = safe_child_path(Path(settings.outputs_dir), job_id) / "final_model"
        if not model_path.is_dir():
            raise HTTPException(
                status_code=404,
                detail="Model not found. Training may not be complete.",
            )

        eval_service = EvalService()

        config_file = safe_child_path(Path(settings.outputs_dir), job_id) / "config.json"
        config = {}
        dataset_path = ""
        if not config_file.is_file():
            raise HTTPException(
                status_code=400,
                detail="Training configuration not found for this job.",
            )
        config = _read_json(config_file) or {}
        if not isinstance(config, dict):
            config = {}

        dataset_id = config.get("dataset_id", "")
        try:
            validate_dataset_id(dataset_id)
        except ValueError:
            raise HTTPException(
                status_code=400,
                detail="The job's dataset id is invalid; upload the dataset again.",
            )
        dataset_path_obj = safe_child_path(Path(settings.datasets_dir), dataset_id)
        if not dataset_path_obj.is_file():
            raise HTTPException(
                status_code=400,
                detail="The dataset used for training is no longer available.",
            )
        dataset_path = str(dataset_path_obj)

        metrics = await eval_service.evaluate_model(
            model_path=str(model_path),
            dataset_path=dataset_path,
            config=config,
            split="test",
        )

        model_card = await eval_service.generate_model_card(
            job_id=job_id,
            training_args=config,
            dataset_stats={"path": dataset_id, "samples": metrics.get("eval_samples", 0)},
            eval_metrics=metrics,
            ablations={
                "use_lora": config.get("use_lora", True),
                "qlora": config.get("qlora", True),
                "use_gradient_checkpointing": config.get("gradient_checkpointing", True),
                "use_double_quant": config.get("bnb_4bit_use_double_quant", True),
                "use_paged_optimizers": config.get("use_paged_optimizers", True),
            },
            environment={
                "gpu_available": False,
                "pytorch_version": "2.x",
            },
        )

        experiment_dir = safe_child_path(Path(settings.experiments_dir), job_id)
        experiment_dir.mkdir(parents=True, exist_ok=True)

        with open(experiment_dir / "eval_metrics.json", "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)

        with open(experiment_dir / "model_card.json", "w", encoding="utf-8") as f:
            json.dump(model_card, f, indent=2)

        return {
            "status": "success",
            "metrics": metrics,
            "model_card": model_card,
        }

    except HTTPException:
        raise
    except Exception as e:
        error_id = new_error_id()
        logger.error(f"Evaluation failed (error_id={error_id}): {e}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Evaluation failed (error_id={error_id})",
        )
