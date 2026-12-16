# Modified for EchoScript (2026). See MODIFICATIONS.md for the changes.
"""Breeze TTS inference runtime package."""

from .wrapper import BreezeTTS, ModelResolutionError, SynthesisResult, resolve_model

__all__ = [
    "BreezeTTS",
    "ModelResolutionError",
    "SynthesisResult",
    "resolve_model",
]
