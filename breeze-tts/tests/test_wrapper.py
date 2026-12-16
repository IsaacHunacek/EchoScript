# Added for EchoScript (2026). See MODIFICATIONS.md.
from pathlib import Path

import numpy as np
import pytest

from breeze_infer.wrapper import ModelResolutionError, SynthesisResult, resolve_model


def test_resolve_model_accepts_local_directory(tmp_path: Path) -> None:
    assert resolve_model(tmp_path) == tmp_path


def test_resolve_model_rejects_empty_identifier() -> None:
    with pytest.raises(ModelResolutionError, match="empty"):
        resolve_model("  ")


def test_synthesis_result_stores_float32_contract() -> None:
    result = SynthesisResult(np.zeros(4, dtype=np.float32), 24000)
    assert result.audio.dtype == np.float32
    assert result.sample_rate == 24000
