# Contributing to MT LambdaSim

Thank you for your interest in contributing to MT LambdaSim!

## Development Setup

- **MTT S5000:** Use only the [official MUSA Docker image](README.md#installation) with Linux DDK 5.2.0 on the host. Use the container's Python environment directly. Do not use `uv`.
- **NVIDIA GPU or CPU:** Install the development dependencies with `uv` and activate the virtual environment:

  ```bash
  uv sync --extra dev
  source .venv/bin/activate
  ```

- Optional USD assets from [MT LambdaAssetDock](https://github.com/MooreThreads/MT-LambdaAssetDock) can be downloaded on demand via `python assets/download_assets.py`.

## Coding Conventions

- Target Python 3.10–3.12 and follow Ruff formatting (`line-length = 120`).
- All new source files written for this repository must include the Apache-2.0 Moore Threads copyright header.
- Preserve existing third-party copyright and license notices; record any modifications below the original notice per Apache-2.0.
- Keep solver and runtime paths unified across CPU, MUSA, and Vulkan backends wherever applicable.

## Running Tests

Run tests from the repository root in the environment configured above:

```bash
# Fast unit tests
python -m pytest -q -m "not slow"

# Full test suite
python -m pytest -q tests

# Optional desktop editor tests (requires the gui extra)
cd lambda_engine
QT_QPA_PLATFORM=offscreen python -m pytest -q tests
```

## Pull Requests

- Keep commits focused with clear, imperative English commit subjects.
- Include unit tests covering bug fixes or new behavior, and note which backends (CPU / Vulkan / MUSA) were verified.
- By submitting a pull request, you agree that your contribution is licensed under the Apache License, Version 2.0.
