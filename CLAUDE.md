# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What This Repository Is

TimesFM (Time Series Foundation Model) is a Google Research pretrained decoder-only foundation model for zero-shot time series forecasting. The current version is **TimesFM 2.5** (200M parameters). Model weights are NOT stored in this repo — they download automatically from Hugging Face Hub (~800 MB to `~/.cache/huggingface/`).

## Installation

This project uses `uv` as the package manager:

```bash
uv venv && source .venv/bin/activate
uv pip install -e ".[torch]"    # PyTorch backend (recommended)
uv pip install -e ".[flax]"     # Flax/JAX backend
uv pip install -e ".[xreg]"     # Adds covariate/XReg support
```

## Common Commands

```bash
# Run all tests
pytest tests/

# Run a specific test file
pytest tests/test_torch_layers.py -v

# Run a specific test class or method
pytest tests/test_base_utils.py::TestStripLeadingNans -v

# Build the package
uv run python -m build

# System preflight check (RAM, GPU, disk)
python timesfm-forecasting/scripts/check_system.py
```

## Code Style

Ruff is configured in `pyproject.toml`:
- Line length: 88
- Indent width: 2 spaces

## Architecture

### Dual-Backend Design

The codebase maintains two parallel implementations with identical behavior:

- `src/timesfm/torch/` — PyTorch layers
- `src/timesfm/flax/` — Flax/JAX layers

Both contain `transformer.py`, `dense.py`, `normalization.py`, and `util.py`. When modifying a layer, changes must be made in **both** backends.

### Model Layers (same in both backends)

- `ResidualBlock` (`dense.py`): Hidden → Activation → Output + skip connection
- `RMSNorm` (`normalization.py`): Layer normalization
- `RandomFourierFeatures` (`dense.py`): Positional encoding
- `Transformer` (`transformer.py`): Multi-head self-attention + feed-forward stack

### Model Configuration

`src/timesfm/configs.py` defines all model hyperparameters as frozen dataclasses. The `TimesFM_2p5_200M_Definition` dataclass specifies the shipped defaults:
- Input patch length: 32, output patch length: 128
- Max context: 16,384 points
- 20 transformer layers, 16 heads, 1280-dim model
- 9 quantile outputs (0.1–0.9)

### Inference Stack

1. `src/timesfm/timesfm_2p5/timesfm_2p5_base.py` — Framework-agnostic logic: NaN stripping (`strip_leading_nans`), NaN interpolation, patching/unpatching, quantile calibration, quantile crossing fix
2. `src/timesfm/timesfm_2p5/timesfm_2p5_torch.py` — PyTorch model class (inherits `PyTorchModelHubMixin` for HF Hub integration)
3. `src/timesfm/timesfm_2p5/timesfm_2p5_flax.py` — Flax/JAX model class

### Covariate Support

`src/timesfm/utils/xreg_lib.py` implements `XReg` — ridge regression over external regressors (promotions, holidays, etc.) applied on top of the base forecast.

### Public API

`src/timesfm/__init__.py` exports the user-facing classes with lazy imports to avoid requiring both backends at once.

## Key File Locations

| Purpose | File |
|---------|------|
| Model config dataclasses | `src/timesfm/configs.py` |
| Core inference logic | `src/timesfm/timesfm_2p5/timesfm_2p5_base.py` |
| PyTorch model class | `src/timesfm/timesfm_2p5/timesfm_2p5_torch.py` |
| Flax model class | `src/timesfm/timesfm_2p5/timesfm_2p5_flax.py` |
| Covariate regression | `src/timesfm/utils/xreg_lib.py` |
| Unit tests | `tests/` |
| Usage examples | `timesfm-forecasting/examples/` |
| API reference | `timesfm-forecasting/references/api_reference.md` |

## Archived Code

The `v1/` directory contains the older TimesFM 1.0 and 2.0 implementations (500M-parameter models, JAX-only). These are not maintained — all active development is in `src/timesfm/`.
