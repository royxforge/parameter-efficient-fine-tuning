import asyncio
import io
import uuid
import zipfile
from pathlib import Path
from typing import List

from fastapi import APIRouter, HTTPException, Query, WebSocket, WebSocketDisconnect, status
from fastapi.responses import FileResponse, StreamingResponse

from models.schemas import (
    StartTrainingRequest, JobResponse, TrainingProgress,
    HyperparameterRequest, HyperparameterRecommendation,
    DatasetInfo, ComputeTier, TaskType
)
from routers.deps import training_service, model_analyzer, hyperparameter_optimizer, dataset_processor
from services.training_service import JobActiveError, JobNotFoundError
from utils.logger import get_logger
from utils.security import new_error_id, safe_child_path, sanitize_download_name
from config import settings

logger = get_logger(__name__)

router = APIRouter()

# Download packaging limits: an unbounded rglob zip is a disk/CPU DoS vector.
MAX_PACKAGE_BYTES = 2 * 1024 * 1024 * 1024
# Hard cap on a progress-stream lifetime so a socket cannot poll forever.
MAX_WS_SECONDS = 30 * 60


def _error_id() -> str:
    """Short correlation id so clients can reference a logged failure."""
    return uuid.uuid4().hex[:8]


class ConnectionManager:
    def __init__(self):
        self.active_connections: dict[str, list[WebSocket]] = {}

    async def connect(self, job_id: str, websocket: WebSocket):
        await websocket.accept()
        if job_id not in self.active_connections:
            self.active_connections[job_id] = []
        self.active_connections[job_id].append(websocket)
        logger.info(f"WebSocket connected for job: {job_id}")

    def disconnect(self, job_id: str, websocket: WebSocket):
        connections = self.active_connections.get(job_id)
        if connections is not None:
            # The socket may never have been registered (failed accept) or may
            # already have been removed; discard() keeps double-disconnects and
            # concurrent shutdown races from raising ValueError.
            try:
                connections.remove(websocket)
            except ValueError:
                pass
            if not connections:
                self.active_connections.pop(job_id, None)
        logger.info(f"WebSocket disconnected for job: {job_id}")


manager = ConnectionManager()


def _iter_safe_files(root: Path):
    """Yield files beneath *root*, skipping symlinks and escaping paths."""
    root_resolved = root.resolve()
    for file_path in root.rglob('*'):
        if file_path.is_symlink():
            continue
        try:
            resolved = file_path.resolve()
        except OSError:
            continue
        if not resolved.is_relative_to(root_resolved) or resolved == root_resolved:
            continue
        if resolved.is_file():
            yield resolved, resolved.relative_to(root_resolved)


@router.post("/api/start-training", response_model=JobResponse)
async def start_training(request: StartTrainingRequest):
    try:
        logger.info("=" * 60)
        logger.info(f"STARTING TRAINING JOB")
        logger.info(f"Model: {request.config.model_id}")
        logger.info(f"Dataset: {request.config.dataset_id}")
        logger.info(f"Epochs: {request.config.num_epochs}")
        logger.info(f"Learning Rate: {request.config.learning_rate}")
        logger.info(f"Use LoRA: {request.config.use_lora}")
        if request.config.use_lora and request.config.lora_config:
            logger.info(f"LoRA Config: r={request.config.lora_config.r}, alpha={request.config.lora_config.lora_alpha}")
            logger.info(f"Target Modules: {request.config.lora_config.target_modules}")
        logger.info(f"Job Name: {request.job_name}")
        logger.info("=" * 60)

        job_id = await training_service.start_training(
            config=request.config,
            job_name=request.job_name
        )

        logger.info(f"Training job created successfully: {job_id}")

        return JobResponse(
            job_id=job_id,
            status="queued",
            message="Training job created successfully",
            estimated_duration_minutes=30,
            access_token=training_service.get_job_access_token(job_id),
        )

    except HTTPException:
        raise
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        error_id = _error_id()
        logger.error(f"Failed to start training (error_id={error_id}): {e}", exc_info=True)
        raise HTTPException(
            status_code=400,
            detail=f"Failed to start training (error_id={error_id})",
        )


@router.get("/api/training-progress/{job_id}", response_model=TrainingProgress)
async def get_training_progress(job_id: str):
    try:
        progress = training_service.get_training_progress(job_id)
        return progress
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        error_id = _error_id()
        logger.error(f"Failed to get progress (error_id={error_id}): {e}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Failed to get training progress (error_id={error_id})",
        )


@router.post("/api/cancel-training/{job_id}")
async def cancel_training(job_id: str):
    try:
        training_service.cancel_training(job_id)
        return {"message": f"Training job {job_id} cancelled"}
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        error_id = _error_id()
        logger.error(f"Failed to cancel training (error_id={error_id}): {e}", exc_info=True)
        raise HTTPException(
            status_code=400,
            detail=f"Failed to cancel training (error_id={error_id})",
        )


@router.get("/api/training-jobs")
async def list_training_jobs():
    try:
        jobs = training_service.get_all_jobs()
        return {"jobs": jobs}
    except Exception as e:
        error_id = _error_id()
        logger.error(f"Failed to list training jobs (error_id={error_id}): {e}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Failed to list training jobs (error_id={error_id})",
        )


@router.delete("/api/training-jobs/{job_id}")
async def delete_training_job(
    job_id: str,
    purge_artifacts: bool = Query(
        True, description="Also delete the job's on-disk checkpoints and experiment artifacts"
    ),
):
    """Delete a training job and reclaim the disk space its artifacts occupy.

    Cancelling a job only stops it; checkpoints, adapters and experiment logs
    stay on disk unless they are deleted explicitly, and job state is kept in
    memory only (so artifacts survive a restart as unreachable orphans). This
    endpoint removes both, and reports how much space was freed.

    Pass ``purge_artifacts=false`` to drop only the in-memory job record.
    """
    try:
        return training_service.delete_job(job_id, purge_artifacts=purge_artifacts)
    except JobActiveError as e:
        raise HTTPException(status_code=409, detail=str(e))
    except JobNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        error_id = _error_id()
        logger.error(
            f"Failed to delete job {job_id} (error_id={error_id}): {e}", exc_info=True
        )
        raise HTTPException(
            status_code=500,
            detail=f"Failed to delete job (error_id={error_id})",
        )


@router.post("/api/recommend-hyperparameters", response_model=HyperparameterRecommendation)
async def recommend_hyperparameters(request: HyperparameterRequest):
    try:
        logger.info(f"Generating recommendations for {request.model_id}")

        model_info = await model_analyzer.analyze_model(request.model_id)

        dataset_info = None
        dataset_path = safe_child_path(Path(settings.datasets_dir), request.dataset_id)
        if dataset_path.exists():
            fmt = "jsonl" if request.dataset_id.endswith(".jsonl") else "json" if request.dataset_id.endswith(".json") else "csv" if request.dataset_id.endswith(".csv") else "json"
            dataset_info = await dataset_processor.validate_dataset(
                str(dataset_path),
                format=fmt,
                dataset_id=request.dataset_id
            )

        if dataset_info is None:
            dataset_info = DatasetInfo(
                dataset_id=request.dataset_id,
                num_samples=1000,
                num_train_samples=900,
                num_validation_samples=100,
                avg_tokens=256,
                max_tokens=512,
                min_tokens=50,
                data_preview=[],
                columns=["text"],
                validation_warnings=["Dataset not found on disk - using estimated statistics"],
                format="json",
                size_mb=10.0
            )

        recommendations = hyperparameter_optimizer.recommend_hyperparameters(
            model_info=model_info,
            dataset_info=dataset_info,
            compute_tier=ComputeTier(request.compute_tier),
            task_type=TaskType(request.task_type)
        )

        return recommendations

    except HTTPException:
        raise
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        error_id = _error_id()
        logger.error(
            f"Hyperparameter recommendation failed (error_id={error_id}): {e}",
            exc_info=True,
        )
        raise HTTPException(
            status_code=400,
            detail=f"Hyperparameter recommendation failed (error_id={error_id})",
        )


@router.get("/api/download-model/{job_id}")
async def download_model(job_id: str):
    try:
        logger.info(f"Preparing model download for job: {job_id}")

        output_dir = safe_child_path(Path(settings.outputs_dir), job_id) / "final_model"

        if not output_dir.exists():
            raise HTTPException(
                status_code=404,
                detail=f"Model not found for job {job_id}. Training may not be complete."
            )

        zip_buffer = io.BytesIO()

        total_bytes = 0
        with zipfile.ZipFile(zip_buffer, 'w', zipfile.ZIP_DEFLATED) as zip_file:
            for file_path, arcname in _iter_safe_files(output_dir):
                total_bytes += file_path.stat().st_size
                if total_bytes > MAX_PACKAGE_BYTES:
                    raise HTTPException(
                        status_code=413,
                        detail="Model package exceeds the 2GB download limit",
                    )
                zip_file.write(file_path, arcname)
                logger.info(f"Added to ZIP: {arcname}")

            job_dir = safe_child_path(Path(settings.outputs_dir), job_id)
            for extra_name in ("config.json", "training_metrics.json"):
                extra_path = safe_child_path(job_dir, extra_name)
                if extra_path.is_file():
                    total_bytes += extra_path.stat().st_size
                    if total_bytes > MAX_PACKAGE_BYTES:
                        raise HTTPException(
                            status_code=413,
                            detail="Model package exceeds the 2GB download limit",
                        )
                    zip_file.write(extra_path, extra_name)

        zip_buffer.seek(0)

        logger.info(f"Model package created for job: {job_id}")

        safe_name = sanitize_download_name(job_id[:8], "model")
        return StreamingResponse(
            zip_buffer,
            media_type="application/zip",
            headers={
                "Content-Disposition": f"attachment; filename=model-{safe_name}.zip"
            }
        )

    except HTTPException:
        raise
    except Exception as e:
        error_id = _error_id()
        logger.error(f"Failed to download model (error_id={error_id}): {e}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Model download failed (error_id={error_id})"
        )


@router.get("/api/download-package/{job_id}")
async def download_package(job_id: str):
    try:
        logger.info(f"Creating download package for job: {job_id}")

        job_dir = safe_child_path(Path(settings.outputs_dir), job_id)
        if not job_dir.exists():
            raise HTTPException(status_code=404, detail="Job not found")

        zip_buffer = io.BytesIO()

        total_bytes = 0
        with zipfile.ZipFile(zip_buffer, 'w', zipfile.ZIP_DEFLATED) as zip_file:
            for file_path, arcname in _iter_safe_files(job_dir):
                total_bytes += file_path.stat().st_size
                if total_bytes > MAX_PACKAGE_BYTES:
                    raise HTTPException(
                        status_code=413,
                        detail="Model package exceeds the 2GB download limit",
                    )
                zip_file.write(file_path, arcname)

        zip_buffer.seek(0)

        safe_name = sanitize_download_name(job_id, "job")
        return StreamingResponse(
            zip_buffer,
            media_type="application/zip",
            headers={
                "Content-Disposition": f"attachment; filename=model_{safe_name}.zip"
            }
        )

    except HTTPException:
        raise
    except Exception as e:
        error_id = _error_id()
        logger.error(f"Package download failed (error_id={error_id}): {e}", exc_info=True)
        raise HTTPException(
            status_code=400,
            detail=f"Package download failed (error_id={error_id})"
        )


@router.get("/api/download-file/{job_id}/{filename}")
async def download_file(job_id: str, filename: str):
    try:
        job_dir = safe_child_path(Path(settings.outputs_dir), job_id)
        file_path = safe_child_path(job_dir, filename)

        if not file_path.exists():
            raise HTTPException(status_code=404, detail="File not found")
        if not file_path.is_file():
            raise HTTPException(status_code=404, detail="File not found")

        return FileResponse(
            path=str(file_path),
            filename=sanitize_download_name(filename, "download"),
            media_type="application/octet-stream"
        )

    except HTTPException:
        raise
    except Exception as e:
        error_id = _error_id()
        logger.error(f"File download failed (error_id={error_id}): {e}", exc_info=True)
        raise HTTPException(
            status_code=400,
            detail=f"File download failed (error_id={error_id})"
        )


@router.websocket("/ws/training/{job_id}")
async def training_websocket(
    websocket: WebSocket,
    job_id: str,
    token: str | None = Query(default=None),
):
    """Stream training progress for a job.

    Requires the per-job ``access_token`` returned by ``/api/start-training``.
    Job ids are not secrets, and the stream carries loss values, checkpoint
    paths and GPU stats, so unauthenticated subscribers are closed with 1008.
    """
    if not training_service.verify_job_token(job_id, token):
        logger.warning(f"Rejected unauthenticated WebSocket for job: {job_id}")
        await websocket.close(code=status.WS_1008_POLICY_VIOLATION)
        return

    await manager.connect(job_id, websocket)

    try:
        try:
            progress = training_service.get_training_progress(job_id)
            await websocket.send_json({
                "type": "progress",
                "data": progress.model_dump()
            })
        except ValueError:
            await websocket.send_json({
                "type": "error",
                "message": "Job not found"
            })
            return

        deadline = asyncio.get_running_loop().time() + MAX_WS_SECONDS
        while True:
            if asyncio.get_running_loop().time() > deadline:
                await websocket.send_json({
                    "type": "error",
                    "message": "Progress stream timed out",
                })
                break
            try:
                progress = training_service.get_training_progress(job_id)

                await websocket.send_json({
                    "type": "progress",
                    "data": progress.model_dump()
                })

                if progress.status in ["completed", "failed", "cancelled"]:
                    await websocket.send_json({
                        "type": "complete",
                        "status": progress.status
                    })
                    break

                await asyncio.sleep(1)

            except WebSocketDisconnect:
                break
            except Exception as e:
                logger.error(f"WebSocket error: {e}")
                break

    finally:
        manager.disconnect(job_id, websocket)