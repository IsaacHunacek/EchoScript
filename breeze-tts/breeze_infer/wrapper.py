# Added for EchoScript (2026). See MODIFICATIONS.md.
"""High-level, importable API for Breeze TTS 2 inference."""

from __future__ import annotations

import threading
from contextlib import closing
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Iterator

import numpy as np

from breeze_infer.runtime import (
    load_runtime,
    resolve_device,
    set_all_seeds,
    update_generation_config_for_breeze,
)
from breeze_infer.templates import get_template, prepare_inputs, select_template_name
from models.fast_streaming import FastBreezeStreamingRuntime, FastStreamingConfig
from models.warmup_profile import load_warmup_profile


REPO_ROOT = Path(__file__).resolve().parents[1]
FAST_CONFIG = REPO_ROOT / "configs" / "fast.json"
MAX_NEW_TOKENS = 1500
MAX_SEQ_LEN = 2048
REPETITION_PENALTY = 1.1


@dataclass(frozen=True)
class SynthesisResult:
    """A completed synthesis result."""

    audio: np.ndarray
    sample_rate: int


class ModelResolutionError(ValueError):
    """Raised when a model identifier cannot be resolved."""


def resolve_model(model: str | Path, revision: str | None = None) -> Path:
    """Resolve a local checkpoint directory or Hugging Face repository ID."""
    model_text = str(model).strip()
    if not model_text:
        raise ModelResolutionError("The model argument is empty.")

    local_dir = Path(model_text).expanduser()
    if local_dir.is_dir():
        return local_dir

    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import HFValidationError
    from huggingface_hub.utils import validate_repo_id

    try:
        if model_text.count("/") != 1:
            raise HFValidationError("expected '<namespace>/<name>'")
        validate_repo_id(model_text)
    except HFValidationError as exc:
        raise ModelResolutionError(
            f"{model_text!r} is neither an existing local directory nor a valid "
            "Hugging Face repo id such as 'BreezeBlue/breeze-tts-2': "
            f"{exc}"
        ) from exc

    return Path(snapshot_download(repo_id=model_text, revision=revision))


class BreezeTTS:
    """Reusable single-request Breeze TTS 2 inference wrapper.

    Usage::

        from breeze_infer import BreezeTTS

        tts = BreezeTTS("BreezeBlue/breeze-tts-2")
        result = tts.synthesize("Hello, world!", instruction="A warm narrator")
        tts.save(result, "hello.wav")
        tts.close()
    """

    def __init__(
        self,
        model: str | Path,
        *,
        revision: str | None = None,
        device: str | None = None,
        fast_all: bool | None = None,
        fast_text_encoder: bool = False,
        fast_backbone_prefill: bool = False,
        fast_backbone_decode: bool = False,
        fast_depth_decoder: bool = False,
        fast_codec: bool = False,
    ) -> None:
        self.model_dir = resolve_model(model, revision=revision)
        self.device = resolve_device(device)
        self._lock = threading.Lock()
        self._closed = False

        tokenizer, model_obj, audio_tokenizer = load_runtime(
            self.model_dir,
            device=self.device,
            attn_implementation="eager",
        )
        update_generation_config_for_breeze(model_obj)

        config = FastStreamingConfig(
            max_new_tokens=MAX_NEW_TOKENS,
            max_seq_len=MAX_SEQ_LEN,
            fast_all=fast_all,
            fast_text_encoder=fast_text_encoder,
            fast_backbone_prefill=fast_backbone_prefill,
            fast_backbone_decode=fast_backbone_decode,
            fast_depth_decoder=fast_depth_decoder,
            fast_codec=fast_codec,
            repetition_penalty=REPETITION_PENALTY,
        )
        self.tokenizer = tokenizer
        self.model = model_obj
        self.audio_tokenizer = audio_tokenizer
        self.runtime = FastBreezeStreamingRuntime(
            model_obj,
            audio_tokenizer,
            config,
            tokenizer=tokenizer,
        )

        if self.runtime.fast_enabled:
            profile = load_warmup_profile(FAST_CONFIG)
            profile = replace(profile, codec_chunk_frames=self.runtime.codec_chunk_frames)
            self.runtime.warmup_from_profile(profile)

    @property
    def sample_rate(self) -> int:
        return int(self.runtime.sample_rate)

    def __enter__(self) -> "BreezeTTS":
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()

    def close(self) -> None:
        """Mark the wrapper closed and release the inference lock lifecycle."""
        self._closed = True

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("BreezeTTS has been closed")

    def _prepare_inputs(
        self,
        *,
        text: str,
        instruction: str | None,
        ref_audio: str | Path | None,
        ref_text: str | None,
        cfg_scale: float,
        seed: int,
    ) -> dict:
        if not text or not text.strip():
            raise ValueError("text must be non-empty")
        if not np.isfinite(cfg_scale) or cfg_scale <= 0:
            raise ValueError("cfg_scale must be greater than 0")

        has_ref_audio = ref_audio is not None
        has_ref_text = bool(ref_text and ref_text.strip())
        if has_ref_audio != has_ref_text:
            raise ValueError("ref_audio and ref_text must be provided together")

        request = {"id": "importable-wrapper", "text": text.strip(), "speaker": "S0"}
        if instruction and instruction.strip():
            request["instruction"] = instruction.strip()
        if ref_audio is not None:
            reference_path = Path(ref_audio).expanduser()
            if not reference_path.is_file():
                raise FileNotFoundError(f"Reference audio not found: {reference_path}")
            request["ref_audio_path"] = str(reference_path)
            request["ref_text"] = ref_text.strip()

        template_name = select_template_name(request)
        set_all_seeds(seed)
        return prepare_inputs(
            self.tokenizer,
            self.audio_tokenizer,
            self.model,
            [request],
            get_template(template_name),
            guidance_scale=cfg_scale,
            guidance_scale_ref=None,
            guidance_scale_ins=None,
        )

    def stream_audio(
        self,
        text: str,
        *,
        instruction: str | None = None,
        ref_audio: str | Path | None = None,
        ref_text: str | None = None,
        cfg_scale: float = 1.0,
        seed: int = 42,
        request_id: str | None = None,
    ) -> Iterator[np.ndarray]:
        """Yield one float32 mono audio NumPy array per streaming chunk."""
        self._ensure_open()
        with self._lock:
            inputs = self._prepare_inputs(
                text=text,
                instruction=instruction,
                ref_audio=ref_audio,
                ref_text=ref_text,
                cfg_scale=cfg_scale,
                seed=seed,
            )
            set_all_seeds(seed)
            chunks = self.runtime.iter_audio_chunks(
                inputs,
                request_id=request_id or "importable-wrapper",
                seed=seed,
            )
            with closing(chunks):
                for chunk in chunks:
                    if chunk.audio.size:
                        yield np.asarray(chunk.audio, dtype=np.float32).reshape(-1)

    def synthesize(
        self,
        text: str,
        *,
        instruction: str | None = None,
        ref_audio: str | Path | None = None,
        ref_text: str | None = None,
        cfg_scale: float = 1.0,
        seed: int = 42,
        request_id: str | None = None,
    ) -> SynthesisResult:
        """Synthesize text and return mono float32 audio plus its sample rate."""
        parts = list(
            self.stream_audio(
                text,
                instruction=instruction,
                ref_audio=ref_audio,
                ref_text=ref_text,
                cfg_scale=cfg_scale,
                seed=seed,
                request_id=request_id,
            )
        )
        if not parts:
            return SynthesisResult(np.empty(0, dtype=np.float32), self.sample_rate)
        return SynthesisResult(
            np.concatenate(parts).astype(np.float32, copy=False),
            self.sample_rate,
        )

    @staticmethod
    def save(result: SynthesisResult, output: str | Path) -> Path:
        """Save a synthesis result as a PCM16 WAV file."""
        import soundfile as sf

        output_path = Path(output).expanduser()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(output_path, result.audio, result.sample_rate, subtype="PCM_16")
        return output_path
