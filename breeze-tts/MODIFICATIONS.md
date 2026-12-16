# Modifications

This directory is a copy of [Breeze TTS 2](https://github.com/breezeblue-ai/breeze-tts)
(upstream commit `a43d19e`, 2026-11-17), licensed under the Apache License 2.0 (see
[LICENSE](LICENSE)). The following changes were made for EchoScript and are distributed
under the same license.

## Changed files

| File | Change |
| --- | --- |
| `breeze_infer/api.py` | The model is loaded on demand (first request or `POST /v1/load`) and unloaded after a configurable idle period (`idle_unload`, 120 s by default), freeing GPU memory between generation runs. Adds a `preload` option and reports load state on `/health`. |
| `breeze_infer/__init__.py` | Exports the importable wrapper API (`BreezeTTS`, `SynthesisResult`, `resolve_model`, `ModelResolutionError`). |
| `infer.py` | The `model` argument accepts either a local checkpoint directory or a Hugging Face repo id, which is downloaded with `snapshot_download`. |

## Added files

| File | Purpose |
| --- | --- |
| `breeze_infer/wrapper.py` | High-level, importable Python API for Breeze TTS 2 inference. |
| `tests/test_wrapper.py` | Tests for the wrapper API. |
| `pyproject.toml` | Packaging, so the directory can be installed with `pip install -e`. |
| `MODIFICATIONS.md` | This file. |
