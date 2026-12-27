from pathlib import Path

from fastapi import APIRouter, HTTPException

from models.schemas import QuantizationRequest, QuantizationResult
from routers.deps import quantization_service
from utils.logger import get_logger
from utils.security import new_error_id, safe_child_path
from config import settings

logger = get_logger(__name__)

router = APIRouter()


@router.post("/api/quantize", response_model=QuantizationResult)
async def quantize_model(request: QuantizationRequest):
    try:
        logger.info(f"Quantizing model at {request.model_path}")

        result = await quantization_service.quantize_model(
            model_path=request.model_path,
            method=request.method,
            bits=request.bits
        )

        return result

    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except HTTPException:
        raise
    except Exception as e:
        error_id = new_error_id()
        logger.error(f"Quantization failed (error_id={error_id}): {e}", exc_info=True)
        raise HTTPException(
            status_code=400,
            detail=f"Quantization failed (error_id={error_id})",
        )


@router.get("/api/quantization-comparison/{job_id}")
async def compare_quantization_methods(job_id: str):
    try:
        model_path = safe_child_path(Path(settings.outputs_dir), job_id) / "final_model"
        if not model_path.exists():
            raise HTTPException(
                status_code=404,
                detail="Trained model not found for this job",
            )

        comparison = await quantization_service.compare_quantization_methods(
            model_path
        )
        return comparison

    except HTTPException:
        raise
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        error_id = new_error_id()
        logger.error(f"Quantization comparison failed (error_id={error_id}): {e}", exc_info=True)
        raise HTTPException(
            status_code=400,
            detail=f"Quantization comparison failed (error_id={error_id})",
        )
