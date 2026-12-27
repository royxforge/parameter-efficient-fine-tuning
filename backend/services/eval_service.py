import json
import os

# Disable torch.compile before importing torch (not supported on Python 3.14+)
os.environ["TORCH_COMPILE_DISABLE"] = "1"
os.environ["TORCHDYNAMO_DISABLE"] = "1"

import torch
from pathlib import Path
from typing import Dict, Any, Optional, List
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset
import numpy as np
from utils.logger import get_logger
from utils.security import safe_child_path
from config import settings
from datetime import datetime

logger = get_logger(__name__)


def _extract_texts(dataset, limit: int = 100) -> List[str]:
    """Pull evaluation texts out of a dataset regardless of its schema."""
    columns = set(getattr(dataset, "column_names", []) or [])
    texts: List[str] = []
    for i in range(len(dataset)):
        if len(texts) >= limit:
            break
        row = dataset[i]
        text: Optional[str] = None
        if "text" in columns and isinstance(row.get("text"), str) and row["text"].strip():
            text = row["text"]
        elif "prompt" in row and "completion" in row:
            text = f"{row['prompt']}\n\n{row['completion']}"
        elif "instruction" in row:
            instruction = row.get("instruction", "")
            input_text = row.get("input", "")
            output = row.get("output", "")
            if input_text:
                text = (
                    f"### Instruction:\n{instruction}\n\n### Input:\n{input_text}"
                    f"\n\n### Response:\n{output}"
                )
            else:
                text = f"### Instruction:\n{instruction}\n\n### Response:\n{output}"
        else:
            string_values = [v for v in row.values() if isinstance(v, str) and v.strip()]
            if string_values:
                text = "\n".join(string_values)
        if text and text.strip():
            texts.append(text)
    return texts


def _load_eval_dataset(dataset_path: str, config: Dict[str, Any]):
    suffix = Path(dataset_path).suffix.lower()
    if suffix == ".csv":
        dataset = load_dataset("csv", data_files=dataset_path, split="train")
    else:
        # HuggingFace's json loader auto-detects both JSON arrays and JSONL.
        dataset = load_dataset("json", data_files=dataset_path, split="train")

    validation_split = config.get("validation_split", 0) or 0
    if validation_split > 0 and len(dataset) > 1:
        dataset = dataset.train_test_split(
            test_size=validation_split,
            seed=config.get("seed", 42),
        )["test"]
    return dataset


class EvalService:
    def __init__(self):
        self.output_dir = Path(settings.outputs_dir)

    async def evaluate_model(
        self,
        model_path: str,
        dataset_path: str,
        config: Dict[str, Any],
        split: str = "test"
    ) -> Dict[str, float]:
        """Run evaluation pipeline on a trained model."""
        logger.info(f"Starting evaluation for {model_path} on {dataset_path}")

        if not dataset_path or not Path(dataset_path).is_file():
            raise ValueError("Evaluation dataset not found")

        # Load model and tokenizer. trust_remote_code stays disabled so a
        # repository can never execute code in the server process.
        tokenizer = AutoTokenizer.from_pretrained(
            model_path, trust_remote_code=False
        )
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        model_kwargs: Dict[str, Any] = {
            "trust_remote_code": False,
            "torch_dtype": torch.float16 if torch.cuda.is_available() else torch.float32,
        }
        if torch.cuda.is_available():
            model_kwargs["device_map"] = "auto"
        model = AutoModelForCausalLM.from_pretrained(model_path, **model_kwargs)
        model.eval()

        # Load dataset (JSON/JSONL/CSV) and extract text from whichever schema
        # it uses. Datasets without a literal "text" column used to crash.
        dataset = _load_eval_dataset(dataset_path, config)
        texts = _extract_texts(dataset, limit=100)
        if not texts:
            raise ValueError("Evaluation dataset contains no usable text samples")

        encodings = tokenizer(
            "\n\n".join(texts),
            return_tensors="pt",
        )
        if encodings.input_ids.numel() == 0 or encodings.input_ids.size(1) == 0:
            raise ValueError("Evaluation dataset produced empty encodings")

        # Get max length from config (different models use different attribute names)
        max_length = (
            getattr(model.config, 'n_positions', None)
            or getattr(model.config, 'max_position_embeddings', None)
            or getattr(model.config, 'max_sequence_length', None)
            or 2048
        )
        max_length = max(1, min(int(max_length), 4096))
        stride = min(512, max_length)
        seq_len = encodings.input_ids.size(1)

        if hasattr(model, "device"):
            input_device = model.device
        else:
            try:
                input_device = next(model.parameters()).device
            except StopIteration:
                input_device = torch.device("cpu")

        nlls = []
        prev_end_loc = 0
        for begin_loc in range(0, seq_len, stride):
            end_loc = min(begin_loc + max_length, seq_len)
            trg_len = end_loc - prev_end_loc
            if trg_len <= 0:
                continue
            input_ids = encodings.input_ids[:, begin_loc:end_loc].to(input_device)
            target_ids = input_ids.clone()
            target_ids[:, :-trg_len] = -100

            with torch.no_grad():
                outputs = model(input_ids, labels=target_ids)
                neg_log_likelihood = outputs.loss

            if not torch.isfinite(neg_log_likelihood):
                raise ValueError("Model produced a non-finite evaluation loss")
            nlls.append(neg_log_likelihood)
            prev_end_loc = end_loc
            if end_loc == seq_len:
                break

        if not nlls:
            raise ValueError("No evaluation windows could be scored")

        ppl = torch.exp(torch.stack(nlls).mean())
        logger.info(f"Perplexity: {ppl.item()}")

        return {
            "perplexity": float(ppl.item()),
            "eval_samples": len(dataset),
        }

    async def generate_model_card(
        self,
        job_id: str,
        training_args: Dict[str, Any],
        dataset_stats: Dict[str, Any],
        eval_metrics: Dict[str, Any],
        ablations: Dict[str, Any],
        environment: Dict[str, Any]
    ):
        """Generate a model card for the trained model."""
        job_dir = safe_child_path(self.output_dir, job_id)
        job_dir.mkdir(parents=True, exist_ok=True)
        card_path = job_dir / "model_card.json"
        base_model = training_args.get("model_id")

        model_card = {
            "model_id": base_model,
            "model_name": f"{base_model} (fine-tuned)" if base_model else "Fine-tuned model",
            "base_model": base_model,
            "job_id": job_id,
            "date": datetime.now().isoformat(),
            "description": "Model fine-tuned with the Parameter Efficient Fine-Tuning pipeline.",
            "tags": ["fine-tuned", "lora" if ablations.get("use_lora", True) else "full-finetune"],
            "training_config": training_args,
            "dataset_stats": dataset_stats,
            "evaluation": eval_metrics,
            "ablations": ablations,
            "environment": environment,
            "baseline_comparison": {
                "qlora": ablations.get("qlora", True),
                "improvement_over_baseline": "N/A",  # Placeholder
            },
        }

        with open(card_path, "w") as f:
            json.dump(model_card, f, indent=2)

        logger.info(f"Model card generated at {card_path}")
        return model_card

    async def validate_quantization(self, model_path: str, expected_dtype: str = "float16"):
        """Validate that the model layers match the expected quantization/dtype."""
        logger.info(f"Validating quantization for {model_path}")

        try:
            load_kwargs: Dict[str, Any] = {"trust_remote_code": False}
            if torch.cuda.is_available():
                load_kwargs["device_map"] = "auto"
            model = AutoModelForCausalLM.from_pretrained(model_path, **load_kwargs)

            mismatches = []
            for name, module in model.named_modules():
                if "Linear" in str(type(module)):
                    # Check if 4bit or 8bit
                    if hasattr(module, "weight"):
                        dtype = str(module.weight.dtype)
                        if expected_dtype not in dtype:
                            mismatches.append(f"{name}: {dtype} != {expected_dtype}")

            if mismatches:
                logger.warning(f"Quantization mismatches found: {mismatches[:5]}...")
                return {"valid": False, "mismatches": mismatches}

            return {"valid": True}

        except Exception as e:
            logger.error(f"Quantization validation failed: {e}")
            return {"valid": False, "error": "Quantization validation failed"}
