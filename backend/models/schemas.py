"""Shared Pydantic schemas and enums for the backend API."""

import math
import re
from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from utils.security import (
    validate_dataset_id,
    validate_model_id,
    validate_relative_path,
)

# Allowlists for values that are interpolated into generated Python scripts or
# passed directly to transformers. Rejecting unknown values prevents both
# misconfiguration (which previously failed deep inside the trainer) and code
# injection through generated code templates.
SUPPORTED_OPTIMIZERS = frozenset({
    "adamw_hf", "adamw_torch", "adamw_torch_fused", "adamw_torch_xla",
    "adamw_torch_npu_moe", "adamw_apex_fused", "adafactor", "adamw_anyprecision",
    "adamw_bnb_8bit", "adamw_8bit", "lion_8bit", "lion_32bit",
    "paged_adamw_32bit", "paged_adamw_8bit", "paged_adamw", "paged_8bit",
    "paged_lion_32bit", "paged_lion_8bit", "paged_lion", "rmsprop",
    "rmsprop_tf", "sgd", "adagrad",
})
SUPPORTED_SCHEDULERS = frozenset({
    "linear", "cosine", "cosine_with_restarts", "polynomial", "constant",
    "constant_with_warmup", "inverse_sqrt", "reduce_lr_on_plateau",
    "cosine_with_min_lr", "warmup_stable_decay", "piecewise_constant",
})
SUPPORTED_COMPUTE_DTYPES = frozenset({"float16", "bfloat16", "float32"})
SUPPORTED_QUANT_TYPES = frozenset({"nf4", "fp4"})
SUPPORTED_LORA_BIASES = frozenset({"none", "all", "lora_only"})
SUPPORTED_DATASET_FORMATS = frozenset({"json", "jsonl", "csv"})
SUPPORTED_CODE_TYPES = frozenset({"inference", "gradio", "api", "readme", "finetuning"})

_IDENTIFIER_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.]*$")
_SAFE_SUMMARY_RE = re.compile(r"^[A-Za-z0-9 .,:/_%+\-]{1,128}$")


class ComputeTier(str, Enum):
    FREE = "free"
    BASIC = "basic"
    PRO = "pro"
    ENTERPRISE = "enterprise"


class TaskType(str, Enum):
    TEXT_GENERATION = "text-generation"
    TEXT_CLASSIFICATION = "text-classification"
    TOKEN_CLASSIFICATION = "token-classification"
    QUESTION_ANSWERING = "question-answering"
    SUMMARIZATION = "summarization"
    TRANSLATION = "translation"


class TrainingStatus(str, Enum):
    QUEUED = "queued"
    INITIALIZING = "initializing"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class QuantizationMethod(str, Enum):
    BITS_4 = "4bit"
    BITS_8 = "8bit"
    GPTQ = "gptq"
    GGUF = "gguf"


class ModelAnalyzeRequest(BaseModel):
    model_id: str

    @field_validator("model_id")
    @classmethod
    def _validate_model_id(cls, value: str) -> str:
        return validate_model_id(value)


class ModelInfo(BaseModel):
    model_id: str
    architecture: str = "unknown"
    num_parameters: int = 0
    parameter_size: str = "0"
    supported_tasks: List[str] = Field(default_factory=list)
    tokenizer_type: str = "unknown"
    context_length: int = 2048
    vram_requirements: Dict[str, float] = Field(default_factory=dict)
    license: str = "unknown"
    model_type: str = "unknown"
    hidden_size: int = 0
    num_layers: int = 0
    num_attention_heads: int = 0
    vocab_size: int = 0
    has_bias: bool = True
    activation_function: str = "unknown"


class DatasetUploadRequest(BaseModel):
    dataset_id: Optional[str] = None
    format: Optional[str] = None

    @field_validator("dataset_id")
    @classmethod
    def _validate_dataset_id(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return value
        return validate_dataset_id(value)

    @field_validator("format")
    @classmethod
    def _validate_format(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return value
        normalized = value.lower()
        if normalized not in SUPPORTED_DATASET_FORMATS:
            raise ValueError("Unsupported dataset format; use json, jsonl or csv")
        return normalized


class DatasetInfo(BaseModel):
    dataset_id: str
    num_samples: int
    num_train_samples: int
    num_validation_samples: int
    avg_tokens: float
    max_tokens: int
    min_tokens: int
    data_preview: List[Dict[str, Any]] = Field(default_factory=list)
    columns: List[str] = Field(default_factory=list)
    validation_warnings: List[str] = Field(default_factory=list)
    format: str = "json"
    size_mb: float = 0.0


class LoRAConfig(BaseModel):
    r: int = Field(default=8, ge=1, le=1024)
    lora_alpha: int = Field(default=16, ge=1, le=4096)
    lora_dropout: float = Field(default=0.05, ge=0.0, le=1.0)
    target_modules: List[str] = Field(default_factory=lambda: ["q_proj", "v_proj"])
    bias: str = "none"
    task_type: str = "CAUSAL_LM"

    @field_validator("task_type")
    @classmethod
    def _validate_task_type(cls, value: str) -> str:
        # Training always loads AutoModelForCausalLM, so PEFT must use the
        # causal-LM adapter head. SEQ_CLS/TOKEN_CLS would be silently wrong.
        if value != "CAUSAL_LM":
            raise ValueError(
                "Only LoRA task_type='CAUSAL_LM' is supported for causal LM training"
            )
        return value

    @field_validator("bias")
    @classmethod
    def _validate_bias(cls, value: str) -> str:
        if value not in SUPPORTED_LORA_BIASES:
            raise ValueError("Invalid LoRA bias; use none, all or lora_only")
        return value

    @field_validator("target_modules")
    @classmethod
    def _validate_target_modules(cls, value: List[str]) -> List[str]:
        if not value or len(value) > 64:
            raise ValueError("target_modules must contain between 1 and 64 entries")
        for module in value:
            if not isinstance(module, str) or len(module) > 128 or not _IDENTIFIER_RE.match(module):
                raise ValueError(f"Invalid LoRA target module: {module!r}")
        return value


class TrainingConfig(BaseModel):
    # extra="forbid": unknown fields are almost always typos or a client
    # sending a stale schema; silently ignoring them let misconfigured runs
    # proceed with defaults. extra="allow" also let arbitrary payloads into
    # the config dict that is persisted with the job.
    model_config = ConfigDict(extra="forbid")

    model_id: str = Field(..., min_length=1, pattern=r"^[A-Za-z0-9._/\-]+$")
    dataset_id: str = Field(..., min_length=1)
    task_type: TaskType = TaskType.TEXT_GENERATION
    learning_rate: float = Field(default=2e-4, gt=0, le=1.0)
    batch_size: int = Field(default=4, ge=1, le=1024)
    gradient_accumulation_steps: int = Field(default=1, ge=1, le=1024)
    num_epochs: int = Field(default=3, ge=1, le=1000)
    warmup_steps: int = Field(default=50, ge=0)
    optimizer: str = "paged_adamw_8bit"
    scheduler: str = "cosine"
    weight_decay: float = Field(default=0.01, ge=0.0, le=1.0)
    max_grad_norm: float = Field(default=1.0, gt=0)
    use_lora: bool = True
    lora_config: Optional[LoRAConfig] = None
    quantization: Optional[QuantizationMethod] = QuantizationMethod.BITS_4
    load_in_4bit: bool = True
    load_in_8bit: bool = False
    fp16: bool = True
    bf16: bool = False
    gradient_checkpointing: bool = True
    max_seq_length: int = Field(default=512, ge=1, le=1_000_000)
    validation_split: float = Field(default=0.1, ge=0.0, lt=1.0)
    logging_steps: int = Field(default=10, ge=1)
    save_steps: int = Field(default=100, ge=1)
    eval_steps: int = Field(default=100, ge=1)

    seed: int = 42
    qlora: bool = True
    bnb_4bit_compute_dtype: str = "float16"
    bnb_4bit_quant_type: str = "nf4"
    bnb_4bit_use_double_quant: bool = True
    use_paged_optimizers: bool = True
    save_total_limit: int = Field(default=3, ge=1)
    group_by_length: bool = True
    report_to: List[str] = Field(default_factory=list)

    @field_validator("model_id")
    @classmethod
    def _validate_model_id(cls, value: str) -> str:
        return validate_model_id(value)

    @field_validator("dataset_id")
    @classmethod
    def _validate_dataset_id(cls, value: str) -> str:
        return validate_dataset_id(value)

    @field_validator("task_type")
    @classmethod
    def _validate_task_type(cls, value: TaskType) -> TaskType:
        # The trainer only builds AutoModelForCausalLM + CAUSAL_LM adapters.
        # Reject other tasks instead of silently training a causal LM on them.
        if value != TaskType.TEXT_GENERATION:
            raise ValueError(
                f"Unsupported task_type '{value.value}': training currently "
                "supports only 'text-generation'"
            )
        return value

    @field_validator("optimizer")
    @classmethod
    def _validate_optimizer(cls, value: str) -> str:
        if value not in SUPPORTED_OPTIMIZERS:
            raise ValueError(f"Unsupported optimizer: {value!r}")
        return value

    @field_validator("scheduler")
    @classmethod
    def _validate_scheduler(cls, value: str) -> str:
        if value not in SUPPORTED_SCHEDULERS:
            raise ValueError(f"Unsupported scheduler: {value!r}")
        return value

    @field_validator("bnb_4bit_compute_dtype")
    @classmethod
    def _validate_compute_dtype(cls, value: str) -> str:
        if value not in SUPPORTED_COMPUTE_DTYPES:
            raise ValueError("Invalid bnb_4bit_compute_dtype")
        return value

    @field_validator("bnb_4bit_quant_type")
    @classmethod
    def _validate_quant_type(cls, value: str) -> str:
        if value not in SUPPORTED_QUANT_TYPES:
            raise ValueError("Invalid bnb_4bit_quant_type")
        return value

    @model_validator(mode="after")
    def _validate_quantization_consistency(self) -> "TrainingConfig":
        """Reject combinations that bitsandbytes/transformers cannot apply."""
        if self.load_in_4bit and self.load_in_8bit:
            raise ValueError(
                "load_in_4bit and load_in_8bit are mutually exclusive."
            )
        if self.fp16 and self.bf16:
            raise ValueError("fp16 and bf16 are mutually exclusive.")
        if self.quantization == QuantizationMethod.BITS_4 and self.load_in_8bit:
            raise ValueError(
                "quantization='4bit' is inconsistent with load_in_8bit=True."
            )
        if self.quantization == QuantizationMethod.BITS_8 and self.load_in_4bit:
            raise ValueError(
                "quantization='8bit' is inconsistent with load_in_4bit=True."
            )
        if self.quantization is None and (self.load_in_4bit or self.load_in_8bit):
            # load_in_4bit defaults to True, so a None quantization step with
            # the default flags still asks bitsandbytes to load quantized;
            # require the pair to agree instead of silently ignoring one.
            if self.qlora:
                raise ValueError(
                    "quantization=None is inconsistent with qlora=True and "
                    "load_in_4bit=True; set quantization or disable both."
                )
        return self


class HyperparameterRequest(BaseModel):
    model_id: str
    dataset_id: str
    compute_tier: str = ComputeTier.FREE.value
    task_type: str = TaskType.TEXT_GENERATION.value

    @field_validator("model_id")
    @classmethod
    def _validate_model_id(cls, value: str) -> str:
        return validate_model_id(value)

    @field_validator("dataset_id")
    @classmethod
    def _validate_dataset_id(cls, value: str) -> str:
        return validate_dataset_id(value)

    @field_validator("compute_tier")
    @classmethod
    def _validate_compute_tier(cls, value: str) -> str:
        valid = {tier.value for tier in ComputeTier}
        if value not in valid:
            raise ValueError(f"Unsupported compute_tier: {value!r}")
        return value

    @field_validator("task_type")
    @classmethod
    def _validate_hyper_task_type(cls, value: str) -> str:
        if value != TaskType.TEXT_GENERATION.value:
            raise ValueError(
                f"Unsupported task_type '{value}': training currently supports "
                "only 'text-generation'"
            )
        return value


class HyperparameterRecommendation(BaseModel):
    config: TrainingConfig
    explanations: Dict[str, str] = Field(default_factory=dict)
    estimated_vram_gb: float
    estimated_training_time_hours: float
    estimated_cost_usd: float = 0.0
    confidence_score: float
    warnings: List[str] = Field(default_factory=list)


class StartTrainingRequest(BaseModel):
    config: TrainingConfig
    job_name: Optional[str] = None


class JobResponse(BaseModel):
    job_id: str
    status: str
    message: str
    estimated_duration_minutes: Optional[int] = None
    # Required to subscribe to /ws/training/{job_id}; returned only from the
    # creation call so the stream is not open to anyone who guesses a job id.
    access_token: Optional[str] = None


class TrainingMetrics(BaseModel):
    step: int
    epoch: float
    train_loss: float
    learning_rate: float
    grad_norm: float = 0.0
    samples_per_second: float = 0.0
    steps_per_second: float = 0.0


class TrainingProgress(BaseModel):
    job_id: str
    status: TrainingStatus
    current_step: int
    total_steps: int
    current_epoch: float
    total_epochs: int
    train_loss: Optional[float] = None
    val_loss: Optional[float] = None
    best_val_loss: Optional[float] = None
    learning_rate: float = 0.0
    samples_per_second: float = 0.0
    eta_seconds: int = 0
    gpu_memory_usage: Optional[float] = None
    gpu_utilization: Optional[float] = None
    latest_metrics: Optional[TrainingMetrics] = None
    checkpoints: List[str] = Field(default_factory=list)
    started_at: Optional[str] = None
    completed_at: Optional[str] = None
    error_message: Optional[str] = None
    progress_message: Optional[str] = None


class QuantizationRequest(BaseModel):
    model_path: str = Field(..., min_length=1, max_length=512)
    method: QuantizationMethod
    bits: int = 4

    @field_validator("model_path")
    @classmethod
    def _validate_model_path(cls, value: str) -> str:
        return validate_relative_path(value, field="model_path")

    @field_validator("bits")
    @classmethod
    def _validate_bits(cls, value: int) -> int:
        if value not in (4, 8):
            raise ValueError("Only 4-bit and 8-bit quantization are supported")
        return value

    @model_validator(mode="after")
    def _validate_method_bits(self) -> "QuantizationRequest":
        if self.method == QuantizationMethod.BITS_4 and self.bits != 4:
            raise ValueError("method='4bit' requires bits=4")
        if self.method == QuantizationMethod.BITS_8 and self.bits != 8:
            raise ValueError("method='8bit' requires bits=8")
        return self


class QuantizationResult(BaseModel):
    original_size_mb: float
    quantized_size_mb: float
    compression_ratio: float
    method: str
    bits: int
    output_path: str
    estimated_speedup: float
    estimated_memory_reduction: float
    # True when the result is a planning estimate written to a manifest rather
    # than an actually quantized model directory.
    simulated: bool = False


_CODEGEN_BOOL_KEYS = (
    "use_lora", "qlora", "load_in_4bit", "load_in_8bit", "fp16", "bf16",
    "gradient_checkpointing", "group_by_length", "bnb_4bit_use_double_quant",
    "use_paged_optimizers",
)
_CODEGEN_NUMERIC_KEYS = (
    "learning_rate", "batch_size", "gradient_accumulation_steps", "num_epochs",
    "warmup_steps", "weight_decay", "max_grad_norm", "max_seq_length",
    "validation_split", "seed", "logging_steps", "save_steps", "eval_steps",
    "save_total_limit", "final_loss", "training_time", "num_samples",
    "avg_tokens", "inference_speed",
)
_CODEGEN_SUMMARY_KEYS = ("gpu_type",)


def _validate_codegen_config(value: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize and validate config values interpolated into generated code."""
    config = dict(value)
    if config.get("model_id") is not None:
        validate_model_id(config["model_id"])
    if config.get("dataset_id") is not None:
        validate_dataset_id(config["dataset_id"])

    for key in _CODEGEN_BOOL_KEYS:
        if key in config:
            if not isinstance(config[key], bool):
                raise ValueError(f"{key} must be a boolean")
    for key in _CODEGEN_NUMERIC_KEYS:
        if key in config and config[key] is not None:
            raw = config[key]
            if isinstance(raw, bool) or not isinstance(raw, (int, float)):
                raise ValueError(f"{key} must be a number")
            if not math.isfinite(float(raw)):
                raise ValueError(f"{key} must be finite")
            if key == "learning_rate" and raw <= 0:
                raise ValueError("learning_rate must be positive")
            if key in {"validation_split"} and not 0 <= raw < 1:
                raise ValueError("validation_split must be in [0, 1)")
            if key in {
                "batch_size", "gradient_accumulation_steps", "num_epochs",
                "max_seq_length", "logging_steps", "save_steps", "eval_steps",
                "save_total_limit",
            } and (int(raw) != raw or raw < 1):
                raise ValueError(f"{key} must be a positive integer")
    if config.get("optimizer") is not None and config["optimizer"] not in SUPPORTED_OPTIMIZERS:
        raise ValueError("Unsupported optimizer")
    if config.get("scheduler") is not None and config["scheduler"] not in SUPPORTED_SCHEDULERS:
        raise ValueError("Unsupported scheduler")
    if config.get("task_type") is not None:
        if config["task_type"] not in {t.value for t in TaskType}:
            raise ValueError("Unsupported task_type")
    if config.get("bnb_4bit_compute_dtype") is not None and config["bnb_4bit_compute_dtype"] not in SUPPORTED_COMPUTE_DTYPES:
        raise ValueError("Invalid bnb_4bit_compute_dtype")
    if config.get("bnb_4bit_quant_type") is not None and config["bnb_4bit_quant_type"] not in SUPPORTED_QUANT_TYPES:
        raise ValueError("Invalid bnb_4bit_quant_type")
    for key in _CODEGEN_SUMMARY_KEYS:
        if key in config and config[key] is not None:
            if not isinstance(config[key], str) or not _SAFE_SUMMARY_RE.match(config[key]):
                raise ValueError(f"Invalid {key}")

    lora = config.get("lora_config")
    if lora is not None:
        if not isinstance(lora, dict):
            raise ValueError("lora_config must be an object")
        lora = dict(lora)
        for key in ("r", "lora_alpha"):
            if key in lora and lora[key] is not None:
                raw = lora[key]
                if isinstance(raw, bool) or not isinstance(raw, (int, float)) or not math.isfinite(float(raw)) or raw < 1:
                    raise ValueError(f"Invalid lora_config.{key}")
        if "lora_dropout" in lora and lora["lora_dropout"] is not None:
            raw = lora["lora_dropout"]
            if isinstance(raw, bool) or not isinstance(raw, (int, float)) or not 0 <= raw <= 1:
                raise ValueError("Invalid lora_config.lora_dropout")
        if lora.get("bias", "none") not in SUPPORTED_LORA_BIASES:
            raise ValueError("Invalid lora_config.bias")
        if lora.get("task_type", "CAUSAL_LM") != "CAUSAL_LM":
            raise ValueError("Only LoRA task_type='CAUSAL_LM' is supported")
        modules = lora.get("target_modules")
        if modules is not None:
            if not isinstance(modules, list) or not modules or len(modules) > 64:
                raise ValueError("Invalid lora_config.target_modules")
            for module in modules:
                if not isinstance(module, str) or len(module) > 128 or not _IDENTIFIER_RE.match(module):
                    raise ValueError("Invalid lora_config.target_modules entry")
        config["lora_config"] = lora
    return config


class CodeGenerationRequest(BaseModel):
    model_info: Dict[str, Any] = Field(default_factory=dict)
    config: Dict[str, Any] = Field(default_factory=dict)
    code_type: str

    @field_validator("code_type")
    @classmethod
    def _validate_code_type(cls, value: str) -> str:
        if value not in SUPPORTED_CODE_TYPES:
            raise ValueError(f"Unsupported code_type: {value!r}")
        return value

    @field_validator("model_info")
    @classmethod
    def _validate_model_info(cls, value: Dict[str, Any]) -> Dict[str, Any]:
        if value.get("model_id") is not None:
            validate_model_id(value["model_id"])
        return value

    @field_validator("config")
    @classmethod
    def _validate_config(cls, value: Dict[str, Any]) -> Dict[str, Any]:
        return _validate_codegen_config(value)


class GeneratedCode(BaseModel):
    code: str
    filename: str
    language: str
    description: str


class ErrorResponse(BaseModel):
    error: str
    detail: Optional[str] = None
    status_code: int
