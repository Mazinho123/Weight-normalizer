# wt — Local Weight Tool

Build and serve quantized GGUF models locally, or book a shared worker and download only the finished model.

## Overview

**Shared remote builds.** Book a temporary S3 workspace, submit a public Hugging Face model and download the finished GGUF. One operator runs the worker for a team. Members can disconnect while it builds and reuse staged weights for another quantization. A Docker demo exercises the full workflow with an S3 emulator. [Try the demo or deploy a worker](deploy/WORKSPACES.md)

```
User provides weights (.safetensors folder, .zip, .tar.gz, .gguf)
         │
         ▼
┌──────────────────────────────────────────────────────┐
│                    wt CLI (typer)                     │
│  build, serve, info, plan, install, doctor, list     │
├──────────────────────────────────────────────────────┤
│                                                       │
│  Analyzer              Docker Pipeline               │
│  · format detection     · convert_hf_to_gguf.py      │
│  · hardware scan        · llama-quantize             │
│  · offline arch map     · llama-server (serving)     │
│         │                        │                    │
│         └────────┬───────────────┘                    │
│                  ▼                                    │
│         Optimized GGUF → Running Server               │
└──────────────────────────────────────────────────────┘
```

## Features

- **Auto-detect hardware**: NVIDIA, AMD, Apple Silicon, and CPU-only support
- **Smart quantization**: Automatically selects the best quant level for your GPU VRAM
- **Resume builds**: Interrupted builds resume where they left off
- **Offline local builds**: Use local weights after the initial Docker image pull
- **OpenAI-compatible API**: Serve any GGUF with a standard chat completions API

## Tech Stack

| Component | Technology |
|---|---|
| Language | Python ≥3.10 |
| CLI | [Typer](https://typer.tiangolo.com/) ≥0.12 |
| Output | [Rich](https://rich.readthedocs.io/) ≥13.0 |
| GPU Detection | [pynvml](https://pypi.org/project/pynvml/) (NVIDIA), rocminfo (AMD), sysctl (Apple) |
| System Info | [psutil](https://pypi.org/project/psutil/) ≥5.0 |
| Containers | Docker (llama.cpp images) |
| Testing | pytest |

## Installation

### Prerequisites

- **Python** ≥3.10
- **Docker** (Docker Desktop on macOS/Windows, Docker Engine on Linux)
- **NVIDIA GPU** (optional): Install [nvidia-container-toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/)
- **AMD GPU** (optional): Install [ROCm Docker support](https://rocm.docs.amd.com/)

### Install wt

```bash
# Clone the repository
git clone https://github.com/Mazinho123/Weight-normalizer.git weight-tool
cd weight-tool

# Install in development mode
pip install -e .

# Or install with dev dependencies (for testing)
pip install -e ".[dev]"
```

> [!IMPORTANT]
> **Windows Command Conflict:** The name `wt` conflicts with the built-in executable for **Windows Terminal** (`wt.exe`).
> If you are running on Windows, replace `wt` with `python -m wt` in all command invocations (e.g., `python -m wt install`, `python -m wt build ...`).

### Setup Docker Images

```bash
# Auto-detect GPU and pull the right llama.cpp image
wt install  # (Or "python -m wt install" on Windows)
```

## Commands

| Command | Description |
|---|---|
| `wt install` | Check Docker, pull the right llama.cpp image for your GPU |
| `wt doctor` | Full system diagnostics (Docker, GPU, RAM, disk) |
| `wt info <path>` | Quick peek at weights + hardware summary |
| `wt plan <path>` | Detailed build plan with time/disk estimates |
| `wt build <path> [-o dir]` | Full pipeline: extract → convert → quantize |
| `wt workspace create` / `release` | Book or release a temporary remote workspace |
| `wt build hf://OWNER/MODEL --workspace ID --quant Q4_K_M` | Queue a build on the operator's worker |
| `wt status ID` / `wt fetch ID --job JOB` | Inspect remote builds or download a verified GGUF |
| `wt serve <path.gguf>` | Serve a GGUF with OpenAI-compatible API on `:8080` |
| `wt stop` | Stop the running server |
| `wt list` | Show previously built models in cache |
| `wt clean <path>` | Remove build artifacts |

## Usage

### Quick Start

```bash
# 1. Setup (one-time)
wt install

# 2. Check your system
wt doctor

# 3. See what you've got
wt info ./my-model-weights/

# 4. Preview the build plan
wt plan ./my-model-weights/

# 5. Build
wt build ./my-model-weights/ -o ./output/

# 6. Serve
wt serve ./output/model-q4_k_m.gguf

# 7. Use the API
curl http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"my-model", "messages":[{"role":"user","content":"Hello!"}]}'
```

### Working with Archives

```bash
# wt can peek inside archives without extracting
wt info ./model-weights.zip
wt info ./model-weights.tar.gz

# Build directly from archives
wt build ./model-weights.zip -o ./output/
```

### Resume Interrupted Builds

```bash
# If a build is interrupted (Ctrl+C, disk full, etc.)
# just run the same command again
wt build ./my-model-weights/ -o ./output/
# It will skip completed steps and resume
```

## Environment Variables

Remote members set `WT_REMOTE_URL` and `WT_REMOTE_TOKEN`. Local builds derive configuration from:

1. **Local hardware** (GPU, RAM, disk — auto-detected)
2. **Model weights** (format, architecture, size — auto-detected)
3. **Docker** (images pulled on `wt install`)

State is stored in `~/.wt/`:
- `~/.wt/work/<hash>/` — Build workspaces with state files
- `~/.wt/work/<hash>/.wt-state.json` — Pipeline progress for resume

## Running Tests

```bash
# Install dev dependencies
pip install -e ".[dev]"

# Run all tests
pytest

# Run with coverage
pytest --cov=wt

# Run specific test module
pytest tests/test_planner.py -v
```

### Integration Tests

```bash
# Run the integration test script (creates mock models, tests info/plan/list)
bash scripts/test-with-tiny-model.sh

# Full pipeline test with a real model (requires Docker)
wt build ./TinyLlama-1.1B/ -o ./test-output/
wt serve ./test-output/model-q4_k_m.gguf
curl http://localhost:8080/v1/chat/completions \
  -d '{"model":"tinyllama","messages":[{"role":"user","content":"hi"}]}'
```

## Build / Deploy

This is a CLI tool installed via pip. No separate build step needed.

```bash
# Install from source
pip install .

# Or build a wheel
pip install build
python -m build

# The wheel will be in dist/
ls dist/
```

## Architecture

```
wt/
├── cli.py                  # Typer CLI: all 9 commands
│
├── analyzer/               # Hardware + weight analysis
│   ├── config.py           # config.json → ModelConfig
│   ├── hardware.py         # GPU, RAM, disk detection
│   └── weights.py          # Format detection, param counting
│
├── planner/                # Build planning
│   ├── plan.py             # Plan/Action dataclasses
│   └── rules.py            # Quant selection decision tree
│
├── converter/              # Docker-based conversion
│   ├── archive.py          # Archive peek + extract
│   ├── convert.py          # HF → FP16 GGUF via Docker
│   ├── docker.py           # Docker helpers
│   ├── pipeline.py         # Stateful build pipeline
│   └── quantize.py         # FP16 → quantized GGUF
│
├── server/                 # Model serving
│   ├── health.py           # Health check polling
│   └── runner.py           # Container lifecycle
│
├── installer/              # Setup + diagnostics
│   └── install.py          # Docker check, image pull
│
└── models/                 # Model metadata
    └── arch_map.py         # HF model_type → GGUF arch
```

### Quantization Decision Tree

| Model/VRAM Ratio | Quant Type | Quality | Size vs FP16 |
|---|---|---|---|
| ≤ 1.0 (fits in VRAM) | Q8_0 | Best | ~50% |
| 1.0 – 2.0 | Q4_K_M | Good | ~25% |
| 2.0 – 3.0 | Q3_K_M | Decent | ~19% |
| 3.0 – 5.0 | Q2_K | Usable | ~13% |
| > 5.0 | Q2_K + partial offload | Minimal | ~13% |

### Docker Images

| GPU | Image |
|---|---|
| NVIDIA CUDA | `ghcr.io/ggml-org/llama.cpp:server-cuda` |
| AMD ROCm | `ghcr.io/ggml-org/llama.cpp:server-rocm` |
| Apple / CPU | `ghcr.io/ggml-org/llama.cpp:server` |

### Supported Architectures

LLaMA, Mistral, Mixtral, Qwen2, Gemma (1/2/3), GLM/ChatGLM, DeepSeek v2/v3, Phi-3, StarCoder2, Falcon, BERT, Cohere/Command-R.

## Troubleshooting

### Docker Not Available

```
$ wt doctor
✗ Docker not found. Install Docker Desktop:
  https://docs.docker.com/desktop/
  Then run: wt install
```

### GPU Not Accessible in Docker

```
$ wt doctor
✗ NVIDIA GPU not accessible in Docker.
  Install nvidia-container-toolkit:
  https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/
  Then restart Docker and run: wt install
```

### Out of Disk Space

The planner estimates disk needs upfront. If you run out during a build:
1. The state file preserves progress
2. Free space, then resume with `wt build <same-path>`
3. Clean up the intermediate FP16 file to reclaim ~50% of space

### Interrupted Build (Ctrl+C)

```
^C
⚠️  Interrupted. Progress saved.
   Resume with: wt build <same-path>
   Or clean with: wt clean <path>
```

## License

MIT
