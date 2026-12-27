import json
from pathlib import Path
from typing import Dict, Any, Tuple

from fastapi import HTTPException

from models.schemas import QuantizationResult, QuantizationMethod
from utils.logger import get_logger
from utils.security import safe_child_path
from config import settings

logger = get_logger(__name__)

# Relative size factors used when a real quantization backend is unavailable.
# The result is explicitly flagged as simulated and written to a manifest in
# the output directory instead of silently producing an empty "model" folder
# with fabricated metrics.
_SIZE_FACTORS = {
    QuantizationMethod.BITS_4: {4: 0.25, 8: 0.5},
    QuantizationMethod.BITS_8: {4: 0.25, 8: 0.5},
    QuantizationMethod.GPTQ: {4: 0.27, 8: 0.52},
    QuantizationMethod.GGUF: {4: 0.30, 8: 0.55},
}


class QuantizationService:
    def __init__(self):
        self.models_dir = Path(settings.models_dir)
        self.models_dir.mkdir(parents=True, exist_ok=True)

    async def quantize_model(
        self,
        model_path: str,
        method: QuantizationMethod,
        bits: int = 4
    ) -> QuantizationResult:
        logger.info(f"Starting quantization: {model_path} with {method} at {bits}-bit")

        if not isinstance(method, QuantizationMethod):
            raise ValueError(f"Unsupported quantization method: {method}")
        if bits not in (4, 8):
            raise ValueError("Only 4-bit and 8-bit quantization are supported")

        try:
            model_dir = safe_child_path(self.models_dir, model_path)
        except HTTPException as exc:
            raise ValueError("Invalid model path") from exc
        if not model_dir.exists():
            raise ValueError(f"Model path does not exist: {model_path}")

        original_size_mb = self._calculate_directory_size(model_dir)

        output_dir = safe_child_path(
            model_dir.parent,
            f"{model_dir.name}_quantized_{method.value}_{bits}bit",
        )
        output_dir.mkdir(parents=True, exist_ok=True)

        size_factor = _SIZE_FACTORS.get(method, {}).get(bits, 0.5)
        quantized_size_mb = original_size_mb * size_factor
        simulated = True

        compression_ratio = (
            original_size_mb / quantized_size_mb if quantized_size_mb > 0 else 1.0
        )
        estimated_speedup = self._estimate_speedup(method, bits)
        estimated_memory_reduction = (
            1.0 - (quantized_size_mb / original_size_mb) if original_size_mb > 0 else 0.0
        )

        manifest = {
            "simulated": simulated,
            "source_model": model_dir.name,
            "method": method.value,
            "bits": bits,
            "original_size_mb": round(original_size_mb, 2),
            "estimated_quantized_size_mb": round(quantized_size_mb, 2),
            "note": (
                "No quantization backend was executed. Sizes and speedups are "
                "estimates recorded for planning purposes only."
            ),
        }
        with open(output_dir / "quantization_manifest.json", "w", encoding="utf-8") as fh:
            json.dump(manifest, fh, indent=2)

        result = QuantizationResult(
            original_size_mb=round(original_size_mb, 2),
            quantized_size_mb=round(quantized_size_mb, 2),
            compression_ratio=round(compression_ratio, 2),
            method=method.value,
            bits=bits,
            output_path=str(output_dir),
            estimated_speedup=estimated_speedup,
            estimated_memory_reduction=round(estimated_memory_reduction, 2),
            simulated=simulated,
        )

        logger.info(f"Quantization estimate completed: {compression_ratio:.2f}x compression")
        return result

    def _calculate_directory_size(self, directory: Path) -> float:
        total_size = 0

        if directory.is_file():
            return directory.stat().st_size / (1024 * 1024)

        for file in directory.rglob('*'):
            try:
                if file.is_file():
                    total_size += file.stat().st_size
            except OSError:
                # A file that disappears mid-walk should not abort the estimate.
                continue

        return total_size / (1024 * 1024)

    def _estimate_speedup(self, method: QuantizationMethod, bits: int) -> float:
        speedup_map = {
            (QuantizationMethod.BITS_4, 4): 1.8,
            (QuantizationMethod.BITS_8, 8): 1.4,
            (QuantizationMethod.GPTQ, 4): 2.0,
            (QuantizationMethod.GPTQ, 8): 1.5,
            (QuantizationMethod.GGUF, 4): 2.2,
            (QuantizationMethod.GGUF, 8): 1.6,
        }

        return speedup_map.get((method, bits), 1.0)

    async def compare_quantization_methods(
        self,
        model_path: Any
    ) -> Dict[str, Any]:
        logger.info(f"Comparing quantization methods for: {model_path}")

        if isinstance(model_path, Path):
            # Already resolved by a router that enforced containment.
            model_dir = model_path
        else:
            try:
                model_dir = safe_child_path(self.models_dir, str(model_path))
            except HTTPException as exc:
                raise ValueError("Invalid model path") from exc
        if not model_dir.exists():
            raise ValueError(f"Model path does not exist: {model_path}")

        original_size = self._calculate_directory_size(model_dir)

        comparisons = {}

        methods = [
            (QuantizationMethod.BITS_4, 4),
            (QuantizationMethod.BITS_8, 8),
            (QuantizationMethod.GPTQ, 4),
            (QuantizationMethod.GGUF, 4),
        ]

        for method, bits in methods:
            speedup = self._estimate_speedup(method, bits)
            size_factor = _SIZE_FACTORS[method][bits]
            quantized_size = original_size * size_factor
            compression_ratio = (
                round(original_size / quantized_size, 2) if quantized_size > 0 else 1.0
            )

            comparisons[f"{method.value}_{bits}bit"] = {
                "method": method.value,
                "bits": bits,
                "original_size_mb": round(original_size, 2),
                "quantized_size_mb": round(quantized_size, 2),
                "compression_ratio": compression_ratio,
                "estimated_speedup": speedup,
                "memory_reduction_pct": round((1 - size_factor) * 100, 1),
                "recommended_use_case": self._get_use_case_recommendation(method, bits),
                "simulated": True,
            }

        return {
            "original_size_mb": round(original_size, 2),
            "comparisons": comparisons,
            "recommendation": self._get_best_recommendation(comparisons),
            "simulated": True,
        }

    def _get_use_case_recommendation(self, method: QuantizationMethod, bits: int) -> str:
        recommendations = {
            (QuantizationMethod.BITS_4, 4): "Best for low-memory GPUs, good quality/size tradeoff",
            (QuantizationMethod.BITS_8, 8): "Better quality, moderate memory savings",
            (QuantizationMethod.GPTQ, 4): "Best speed/quality for GPUs, optimized inference",
            (QuantizationMethod.GGUF, 4): "Best for CPU inference with llama.cpp",
        }

        return recommendations.get((method, bits), "General purpose")

    def _get_best_recommendation(self, comparisons: Dict[str, Any]) -> str:
        return (
            "For GPU inference: GPTQ 4-bit offers best speed/quality balance. "
            "For CPU inference: GGUF 4-bit with llama.cpp. "
            "For best quality with memory constraints: 8-bit quantization."
        )
