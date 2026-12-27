import json
import os
import uuid
from pathlib import Path

from fastapi import APIRouter, HTTPException, UploadFile, File

from models.schemas import DatasetUploadRequest, DatasetInfo, SUPPORTED_DATASET_FORMATS
from routers.deps import dataset_processor
from utils.logger import get_logger
from utils.security import (
    new_error_id,
    safe_child_path,
    validate_model_id,
)
from config import settings

logger = get_logger(__name__)

router = APIRouter()

# Upload guard rails: reading the whole request body into memory was an
# unbounded memory DoS, and a Hub dataset with millions of rows could fill the
# disk of the API host.
MAX_UPLOAD_BYTES = 100 * 1024 * 1024
MAX_HF_DATASET_SAMPLES = 100_000
_CHUNK_SIZE = 1024 * 1024


def _format_from_filename(filename: str) -> str | None:
    lower = filename.lower()
    if lower.endswith(".csv"):
        return "csv"
    if lower.endswith(".jsonl"):
        return "jsonl"
    if lower.endswith(".json"):
        return "json"
    return None


@router.post("/api/upload-dataset", response_model=DatasetInfo)
async def upload_dataset(
    file: UploadFile = File(None),
    dataset_id: str = None,
    format: str = None
):
    try:
        if file:
            filename = Path(file.filename or "").name
            if not filename or filename.startswith('.'):
                raise HTTPException(status_code=400, detail="Invalid filename")

            detected = _format_from_filename(filename)
            if format is None:
                if detected is None:
                    raise HTTPException(
                        status_code=400,
                        detail="Unsupported file extension; use .json, .jsonl or .csv",
                    )
                format = detected
            else:
                format = format.lower()
                if format not in SUPPORTED_DATASET_FORMATS:
                    raise HTTPException(
                        status_code=400,
                        detail="Unsupported dataset format; use json, jsonl or csv",
                    )
                if detected is None:
                    raise HTTPException(
                        status_code=400,
                        detail="Unsupported file extension; use .json, .jsonl or .csv",
                    )

            file_path = safe_child_path(Path(settings.datasets_dir), filename)
            if file_path.exists():
                raise HTTPException(
                    status_code=409,
                    detail=f"Dataset '{filename}' already exists; use a different name",
                )

            tmp_path = file_path.parent / f".upload-{uuid.uuid4().hex}.tmp"
            total = 0
            try:
                with open(tmp_path, 'wb') as out:
                    while True:
                        chunk = await file.read(_CHUNK_SIZE)
                        if not chunk:
                            break
                        total += len(chunk)
                        if total > MAX_UPLOAD_BYTES:
                            raise HTTPException(
                                status_code=413,
                                detail="Dataset exceeds the 100MB upload limit",
                            )
                        out.write(chunk)
                os.replace(tmp_path, file_path)
            except BaseException:
                try:
                    tmp_path.unlink(missing_ok=True)
                except OSError:
                    pass
                raise

            logger.info(f"Dataset uploaded: {filename} (format: {format}, {total} bytes)")

            try:
                dataset_info = await dataset_processor.validate_dataset(
                    str(file_path),
                    format=format,
                    dataset_id=filename
                )
            except Exception:
                # Never leave an unparseable upload behind: it would block the
                # same filename from being uploaded again.
                try:
                    file_path.unlink(missing_ok=True)
                except OSError:
                    pass
                raise
            return dataset_info

        elif dataset_id:
            try:
                from datasets import load_dataset

                # Hub dataset ids use the same "name" / "org/name" shape as
                # model ids; raw paths are rejected before any network access.
                validate_model_id(dataset_id)
                logger.info(f"Loading HuggingFace dataset: {dataset_id}")

                # trust_remote_code must stay False: a malicious dataset repo
                # would otherwise execute arbitrary code in the server process.
                hf_dataset = load_dataset(
                    dataset_id, split="train", trust_remote_code=False
                )
                if len(hf_dataset) > MAX_HF_DATASET_SAMPLES:
                    raise HTTPException(
                        status_code=400,
                        detail=(
                            f"Dataset has {len(hf_dataset)} samples; the limit is "
                            f"{MAX_HF_DATASET_SAMPLES}"
                        ),
                    )

                local_filename = f"{dataset_id.replace('/', '_')}.jsonl"
                local_path = safe_child_path(Path(settings.datasets_dir), local_filename)
                local_path.parent.mkdir(parents=True, exist_ok=True)

                tmp_path = local_path.parent / f".hf-{uuid.uuid4().hex}.tmp"
                try:
                    with open(tmp_path, 'w', encoding='utf-8') as f:
                        for example in hf_dataset:
                            f.write(json.dumps(example, default=str) + '\n')
                    os.replace(tmp_path, local_path)
                except BaseException:
                    try:
                        tmp_path.unlink(missing_ok=True)
                    except OSError:
                        pass
                    raise

                logger.info(f"Saved HF dataset to {local_path} ({len(hf_dataset)} samples)")

                dataset_info = await dataset_processor.validate_dataset(
                    str(local_path),
                    format="jsonl",
                    dataset_id=dataset_id
                )
                return dataset_info

            except ImportError:
                raise HTTPException(
                    status_code=400,
                    detail="HuggingFace datasets library not installed. Run: pip install datasets"
                )
            except HTTPException:
                raise
            except ValueError as e:
                raise HTTPException(status_code=400, detail=str(e))
            except Exception as e:
                error_id = new_error_id()
                logger.error(f"HF dataset loading failed (error_id={error_id}): {e}", exc_info=True)
                raise HTTPException(
                    status_code=400,
                    detail=f"Failed to load HuggingFace dataset (error_id={error_id})",
                )
        else:
            raise HTTPException(
                status_code=400,
                detail="Either file or dataset_id must be provided"
            )

    except HTTPException:
        raise
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        error_id = new_error_id()
        logger.error(f"Dataset upload failed (error_id={error_id}): {e}", exc_info=True)
        raise HTTPException(
            status_code=400,
            detail=f"Dataset upload failed (error_id={error_id})",
        )


@router.post("/api/validate-dataset", response_model=DatasetInfo)
async def validate_dataset(request: DatasetUploadRequest):
    try:
        dataset_id = request.dataset_id
        fmt = request.format

        if not dataset_id:
            datasets_dir = Path(settings.datasets_dir)
            if not datasets_dir.exists() or not any(datasets_dir.iterdir()):
                raise HTTPException(
                    status_code=400,
                    detail="No dataset_id provided and no datasets found in storage. Upload a file first via /api/upload-dataset."
                )
            candidates = sorted(datasets_dir.glob("*.json")) + sorted(datasets_dir.glob("*.jsonl")) + sorted(datasets_dir.glob("*.csv"))
            if not candidates:
                raise HTTPException(
                    status_code=400,
                    detail="No dataset files found in storage. Upload a file first via /api/upload-dataset."
                )
            dataset_id = candidates[0].name
            if not fmt:
                fmt = _format_from_filename(dataset_id)

        if not fmt:
            fmt = _format_from_filename(dataset_id) or "json"

        dataset_path = safe_child_path(Path(settings.datasets_dir), dataset_id)
        if not dataset_path.is_file():
            raise HTTPException(
                status_code=404,
                detail=f"Dataset '{dataset_id}' not found in storage"
            )

        logger.info(f"Validating dataset: {dataset_path} (format: {fmt})")
        dataset_info = await dataset_processor.validate_dataset(
            str(dataset_path),
            format=fmt,
            dataset_id=dataset_id
        )
        return dataset_info

    except HTTPException:
        raise
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        error_id = new_error_id()
        logger.error(f"Dataset validation failed (error_id={error_id}): {e}", exc_info=True)
        raise HTTPException(
            status_code=400,
            detail=f"Dataset validation failed (error_id={error_id})",
        )
