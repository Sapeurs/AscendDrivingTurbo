"""Ground-truth token extraction extension points.

The truth definition is fixed by the design: it is whatever the training
processor produces.  Extractors are pluggable so tests can use mocks and
production can use a pinned HuggingFace processor without loading weights.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

from ..config import ProcessorConfig
from ..errors import ConfigError
from ..models import Sample
from ..registry import Registry, is_custom, load_object

TRUTH_EXTRACTORS = Registry("truth_extractor")


class MetadataTruth:
    """Read truth token counts already present in dataset metadata."""

    def __init__(self, cfg: Optional[ProcessorConfig] = None) -> None:
        self.cfg = cfg

    def __call__(self, sample: Sample) -> Optional[float]:
        for key in ("tokens_real", "real_tokens", "truth_tokens"):
            value = sample.extra.get(key)
            if isinstance(value, (int, float)) and value > 0:
                return float(value)
        return None


class ProcessorTruth:
    """Count tokens with a HuggingFace processor/tokenizer (no model weights).

    A processor instance can be injected for tests.  When not injected, the
    processor is loaded lazily from ``processor.hf_path`` on first use.
    """

    def __init__(
        self,
        cfg: ProcessorConfig,
        processor: Any = None,
    ) -> None:
        self.cfg = cfg
        self._processor = processor

    def _load(self) -> Any:
        if self._processor is not None:
            return self._processor
        if not self.cfg.hf_path:
            raise ConfigError(
                "processor.hf_path is required for the processor truth extractor"
            )
        try:
            from transformers import AutoProcessor
        except Exception as exc:  # noqa: BLE001
            raise ConfigError(
                "transformers is required for processor truth extraction; "
                "install the optional 'truth' extra"
            ) from exc
        self._processor = AutoProcessor.from_pretrained(
            self.cfg.hf_path,
            trust_remote_code=self.cfg.trust_remote_code,
            revision=self.cfg.revision,
        )
        return self._processor

    def count_text(self, text: str) -> int:
        processor = self._load()
        if hasattr(processor, "count_tokens"):
            return int(processor.count_tokens(text))
        tokenizer = getattr(processor, "tokenizer", processor)
        encoded = tokenizer(text, return_attention_mask=False)
        input_ids = encoded["input_ids"]
        if input_ids and isinstance(input_ids[0], list):
            input_ids = input_ids[0]
        return int(len(input_ids))

    def __call__(self, sample: Sample) -> Optional[float]:
        if sample.has_media:
            raise ConfigError(
                "ProcessorTruth currently supports text-only samples; "
                "register a custom:module:fn extractor for multimodal truth"
            )
        return float(self.count_text(sample.text))


def get_truth_extractor(
    spec: str = "metadata",
    processor_cfg: Optional[ProcessorConfig] = None,
    processor: Any = None,
) -> Any:
    if is_custom(spec):
        factory = load_object(spec)
        return factory(processor_cfg)
    if spec == "metadata":
        return MetadataTruth(processor_cfg)
    if spec == "processor":
        if processor_cfg is None:
            raise ConfigError("processor config is required for processor truth")
        return ProcessorTruth(processor_cfg, processor=processor)
    raise ConfigError(
        f"unknown truth extractor {spec!r}; valid: metadata, processor, custom:module:fn"
    )


def extract_truth(sample: Sample, extractor: Any) -> Optional[float]:
    value = extractor(sample)
    if value is None:
        return None
    if not isinstance(value, (int, float)):
        raise ConfigError(f"truth extractor returned non-numeric value: {value!r}")
    return float(value)


__all__ = [
    "TRUTH_EXTRACTORS",
    "MetadataTruth",
    "ProcessorTruth",
    "get_truth_extractor",
    "extract_truth",
]