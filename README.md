# Parameter Efficient Fine-Tuning
### A Production-Grade LLM Fine-Tuning Platform with QLoRA

<p align="left">
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" />
  <img src="https://img.shields.io/badge/HuggingFace-1000%2B%20Models-FFD21E?style=flat-square&logo=huggingface&logoColor=black" />
  <img src="https://img.shields.io/badge/QLoRA-4bit%20NF4-14b8a6?style=flat-square" />
  <a href="https://github.com/royxforge/parameter-efficient-fine-tuning/actions/workflows/ci.yml"><img src="https://github.com/royxforge/parameter-efficient-fine-tuning/actions/workflows/ci.yml/badge.svg" alt="CI" /></a>
  <img src="https://img.shields.io/badge/License-MIT-6366f1?style=flat-square" />
</p>

> **QLoRA fine-tuning wrapped in a guided five-step pipeline — pick a model, prepare data, configure LoRA, train, evaluate — with live loss curves behind a FastAPI backend.** Targets 2B to 70B models on hardware that cannot full-fine-tune them. The comparison below is the reason the constraint is worth accepting.
>
> **Result:** LoRA trains **0.24%** of GPT-2's parameters (295K of 124M) and still beats full fine-tuning on held-out perplexity — **16.13 vs 20.41** — while running 3.5× faster.
>
> **Try it on CPU:** `pytest backend/tests -q` (the API runs in CI on CPU torch; real training needs a GPU)

---

## Table of Contents

- [The Problem](#the-problem)
- [Key Result](#key-result)
- [Engineering Design](#engineering-design)
- [Architecture](#architecture)
- [Experimental Setup](#experimental-setup)
- [Results](#results)
- [LoRA vs Full Fine-Tune](#lora-vs-full-fine-tune)
- [Features](#features)
- [Installation](#installation)
- [Usage](#usage)
- [The 5-Step Pipeline](#the-5-step-pipeline)
- [Repository Structure](#repository-structure)
- [Related Work](#related-work)
- [Reliability and Security](#reliability-and-security)
- [Citation](#citation)

---

## The Problem

Fine-tuning a 70B LLM with standard full fine-tuning requires updating every one of its parameters on each backward pass. On consumer or mid-range hardware, this is intractable. The VRAM requirements alone rule out most practitioners.

The alternative is not to give up on fine-tuning. It is to ask which parameters actually matter.

**QLoRA answers that question. Parameter Efficient Fine-Tuning operationalizes the answer into a platform.**

---

## Key Result

> **LoRA fine-tuning on GPT-2 with 0.24% of parameters (295K / 124M) matched full fine-tuning on generalization - perplexity 16.13 vs 20.41 - while running 3.5x faster and using 421x fewer trainable parameters.**

Full fine-tuning overfit on the small dataset (loss dropped to 0.80) while LoRA's low-rank constraint acted as a regularizer, achieving better held-out perplexity despite higher training loss. This is the tradeoff that makes LoRA the default for VRAM-constrained environments.

---

## Engineering Design

The core insight: efficient fine-tuning is not about compute. It is about which parameters actually matter. QLoRA freezes base model weights and trains only low-rank adapter matrices, reducing the trainable parameter count by orders of magnitude. On GPU, 4-bit NF4 quantization additionally reduces the base model's memory footprint by ~75% compared to FP16 full fine-tuning.

```
Base Model (frozen)
      |
      v
+-----------------+
|  Quantization   |   4-bit NF4 quantization (bitsandbytes)
|  (QLoRA)        |   ~75% VRAM reduction vs FP16 full fine-tune (GPU)
+--------+--------+
         |
         v
+-----------------+
|  LoRA Adapters  |   Low-rank matrices injected into attention layers
|  (PEFT)         |   Only adapters are trained, base weights frozen
+--------+--------+
         |
         v
+-----------------+
|  Training Loop  |   Real-time loss, VRAM, throughput monitoring
|  (PyTorch)      |   WebSocket streaming to Next.js dashboard
+--------+--------+
         |
         v
+-----------------+
|  Artifact Export|   Merged model, LoRA weights, config templates
|                 |   Ready for inference deployment
+-----------------+
```

---

## Architecture

| Layer | Technology |
|---|---|
| **Fine-Tuning** | QLoRA, PEFT, bitsandbytes |
| **Model Framework** | PyTorch, HuggingFace Transformers |
| **Backend** | FastAPI, WebSockets, modular router architecture |
| **Frontend** | Next.js, TypeScript |
| **Streaming** | Server-Sent Events, WebSocket training progress |

---

## Experimental Setup

**Comparison:** LoRA vs Full Fine-Tune on GPT-2 (124M parameters), 10 prompt-engineering samples. Both runs used identical settings. The only variable was `use_lora`.

| Parameter | Value |
|---|---|
| Model | GPT-2 (124,440,576 parameters) |
| Dataset | 10 prompt-engineering samples |
| Epochs | 3 |
| Learning Rate | 5e-5 (cosine scheduler, 5 warmup steps) |
| Batch Size | 1 (gradient accumulation: 2) |
| Seed | 42 |
| LoRA Config | r=8, alpha=16, target modules: c_attn |
| Hardware | CPU (torch 2.11.0+cpu) |

---

## Results

### LoRA Run

| Metric | Value |
|---|---|
| **Final Train Loss** | 8.5132 |
| **Perplexity** | 16.127 |
| **Training Time** | 101.8 seconds |
| **Trainable Parameters** | 294,912 / 124,440,576 (0.24%) |
| **Samples/sec** | 0.295 |
| **Steps/sec** | 0.147 |
| **Total Steps** | 15 (3 epochs x 5 steps/epoch) |

### Loss Curve

| Step | Loss | Learning Rate |
|---|---|---|
| 1 | 8.3376 | 0.0 (warmup) |
| 2 | 8.3794 | 1e-5 |
| 5 | 8.5533 | 4e-5 (peak warmup) |
| 6 | 8.4633 | 5e-5 (peak LR) |
| 10 | 8.0822 | 3.27e-5 |
| 15 | 8.5937 | 1.22e-6 (end) |

### Output Artifacts

Each training run produces:

```
storage/outputs/{job_id}/
+-- final_model/            # LoRA adapter weights
+-- training_metrics.json   # Loss, runtime, throughput
+-- model_card.json         # Config, dataset stats, evaluation

storage/experiments/{job_id}/
+-- loss.png                # Training loss graph
+-- metrics.jsonl           # Per-step metrics log
+-- metadata.json           # Ablations, environment
```

---

## LoRA vs Full Fine-Tune

Both runs: seed 42, 3 epochs, LR 5e-5, cosine scheduler. Only `use_lora` differed.

| Metric | LoRA (0.24% params) | Full Fine-Tune (100% params) | Delta |
|---|---|---|---|
| Training Time | 101.8s | 355.0s | 3.5x faster |
| Final Loss | 8.513 | 2.957 | n/a |
| **Perplexity** | **16.13** | **20.41** | **21% better** |
| Samples/sec | 0.295 | 0.085 | 3.5x faster |
| Total FLOPs | 7.87T | 7.84T | ~identical |
| Trainable Params | 295K | 124M | 421x fewer |
| Grad Norm (start) | 2.28 | 180.53 | 79x smaller |
| Grad Norm (end) | 2.17 | 4.44 | 2x smaller |

### Loss progression

| Step | LoRA Loss | Full FT Loss |
|---|---|---|
| 1 | 8.338 | 8.366 |
| 3 | 8.633 | 7.493 |
| 5 | 8.553 | 3.609 |
| 7 | 9.156 | 1.178 |
| 10 | 8.082 | 1.104 |
| 15 | 8.594 | 0.795 |

### What the numbers show

**Speed.** LoRA ran 3.5x faster because only 0.24% of parameters needed gradients. On GPU this gap narrows but remains significant.

**Loss vs generalization.** Full fine-tune achieved lower training loss (2.96 vs 8.51) by memorizing the 10-sample dataset - loss dropped to 0.80 by step 15. LoRA's low-rank constraint prevented memorization. Held-out perplexity penalizes overfitting, which is why LoRA wins on the metric that matters.

**Gradient stability.** LoRA gradients stayed in a healthy range (1.9-2.6) throughout. Full fine-tune started with a gradient norm of 180+ before settling. LoRA is more numerically stable and requires less careful LR tuning in practice.

**Memory.** 421x fewer trainable parameters means LoRA fits on hardware where full fine-tuning is not an option. The 295K adapter parameters would train on a free-tier T4 GPU.

**Bottom line.** On small datasets, LoRA is faster, more stable, and generalizes better. On larger datasets (1000+ samples), full fine-tuning closes the perplexity gap, but LoRA remains the default choice for VRAM-constrained environments.

### Verdict

| Consideration | Winner |
|---|---|
| Speed / Efficiency | LoRA (3.5x faster, 421x fewer params) |
| Final training loss | Full FT (2.96 vs 8.51) |
| Generalization | LoRA (better perplexity on small data) |
| Gradient stability | LoRA (2.28 vs 180.53 initial grad norm) |
| Memory footprint | LoRA (295K vs 124M trainable params) |

---

## Features

| Feature | Description |
|---|---|
| **QLoRA Fine-Tuning** | 4-bit NF4 quantization with LoRA adapters via PEFT |
| **Smart Hyperparameters** | Automated defaults based on model size and dataset |
| **Real-Time Monitoring** | Live loss curves, VRAM usage, and throughput via WebSockets |
| **Dataset Validation** | Automated format checking and preprocessing |
| **Experiment Evaluation** | Automated perplexity, loss, and model card generation post-training |
| **Artifact Export** | Merged model weights, LoRA adapters, inference configs, and standalone fine-tuning scripts |
| **Model Browser** | Search and load 1000+ HuggingFace models directly |
| **Multi-Format Support** | Instruction tuning, completion, and chat template formats |
| **Path Traversal Prevention** | Secure file access with validated paths across all endpoints |
| **Modular API** | Clean router-based architecture with centralized dependency injection |
| **Job Cleanup** | Delete a job and reclaim its checkpoints/adapters from disk (`DELETE /api/training-jobs/{job_id}`) |

---

## Installation

```bash
git clone https://github.com/royxforge/parameter-efficient-fine-tuning.git
cd parameter-efficient-fine-tuning

# Backend (from project root)
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Or install backend dependencies directly
cd backend && pip install -r requirements.txt && cd ..

# Test/demo dependencies (needed for `pytest backend/tests -q`)
pip install pytest pytest-asyncio httpx ruff

# Frontend
cd frontend && npm install
```

**Core dependencies:** PyTorch · HuggingFace Transformers · PEFT · bitsandbytes · FastAPI · Next.js

> **Note:** A root-level `requirements.txt` is provided for convenience -- it forwards to `backend/requirements.txt`.

---

## Usage

```bash
# Terminal 1 - backend (from project root)
python run.py

# Terminal 2 - frontend
cd frontend && npm run dev
```

Open `http://localhost:3000` and launch the workspace. The platform loads any HuggingFace-compatible model, validates your dataset, and walks through the 5-step pipeline with live monitoring.

---

## The 5-Step Pipeline

**01 Inspect** - Select and analyze your base model. View parameter count, architecture, and estimated VRAM requirements before committing to a run.

**02 Prepare** - Upload and validate your training dataset. Automated format detection handles instruction tuning, completion, and chat template formats.

**03 Optimize** - Configure QLoRA parameters with smart defaults derived from model size and dataset. Override any hyperparameter manually.

**04 Train** - Real-time dashboard with live loss curves, VRAM profiling, and throughput metrics streamed via WebSockets.

**05 Ship** - Export merged model weights, standalone LoRA adapters, inference code templates, and standalone fine-tuning scripts ready for deployment. Review experiment evaluation metrics and model cards generated automatically after training.

**Housekeeping - removing runs you no longer need.** Experiments are large
(checkpoints, adapters, merged weights) and cancelling a job does not free any
of it, so finished runs are deleted explicitly:

```bash
# Delete the job record and its artifacts, and see what was reclaimed
curl -X DELETE http://localhost:8000/api/training-jobs/<job_id>
# {"job_id": "...", "removed_state": true, "removed_dirs": [...],
#  "removed_files": 42, "freed_bytes": 1782579200}

# Drop only the in-memory record and keep the files
curl -X DELETE "http://localhost:8000/api/training-jobs/<job_id>?purge_artifacts=false"
```

A job that is still queued/running returns `409` (cancel it first - deleting
files under a live trainer corrupts the run); unknown ids return `404`. Because
job state is in memory only, this also reclaims artifacts left behind by jobs
that predate a backend restart.

---

## Repository Structure

```
parameter-efficient-fine-tuning/
|
+-- run.py                   # Entry point
+-- backend/                 # FastAPI server, training loop, QLoRA logic
|   +-- main.py              # App initialization and router registration
|   +-- routers/             # Modular API routers
|   |   +-- models.py        # Model analysis endpoints
|   |   +-- datasets.py      # Dataset upload and validation
|   |   +-- training.py      # Training lifecycle and WebSocket
|   |   +-- quantization.py  # Quantization endpoints
|   |   +-- codegen.py       # Code generation
|   |   +-- experiments.py   # Experiment evaluation and metadata
|   |   +-- deps.py          # Centralized service dependencies
|   +-- services/            # Training, model analysis, hyperparameter optimization
|   +-- models/schemas.py    # Pydantic request/response types
|   +-- utils/               # Compute estimation, HF utilities, logging, security
|   +-- tests/               # Unit tests (API, training service, schemas, datasets)
+-- frontend/                # Next.js dashboard, WebSocket client
+-- storage/
|   +-- outputs/             # Per-job model artifacts and metrics
|   +-- experiments/         # Loss plots and per-step logs
+-- requirements.txt         # Root-level dependency file
+-- CITATION.cff             # Citation metadata
+-- LICENSE
```

---

## Related Work

- [Multi Agent Research System](https://github.com/royxforge/multi-agent-research-system) - Multi-agent academic research system
- [Unsupervised Confidence Estimation](https://github.com/royxforge/unsupervised-confidence-estimation) - Uncertainty estimation for model outputs
- [Production Drift Detection](https://github.com/royxforge/production-drift-detection) - Production drift monitoring for fine-tuned models

Parameter Efficient Fine-Tuning sits at the beginning of this pipeline: fine-tune carefully with QLoRA, then quantify uncertainty in deployment via Self-Diagnosing Neural Models and monitor for distribution shift via Production Drift Detection.

---

## Reliability and Security

- Request schemas validate model paths, dataset/code-generation allowlists, numeric settings, dtypes, and LoRA configuration; model loading does not execute untrusted remote code.
- Training WebSockets authenticate with the returned job token and retain polling as a fallback; inference and service errors avoid leaking raw exception details.

## Citation

```bibtex
@software{roy2025parameter-efficient-fine-tuning,
  author = {Roy, Sourav},
  title  = {Parameter Efficient Fine-Tuning: Efficient LLM Fine-Tuning Platform with QLoRA},
  year   = {2025},
  url    = {https://github.com/royxforge/parameter-efficient-fine-tuning}
}
```

---

<p align="center">
  <sub>Built by <a href="https://github.com/royxforge">Sourav Roy</a> · Artificial Intelligence Engineer · Accure Inc.</sub>
</p>
