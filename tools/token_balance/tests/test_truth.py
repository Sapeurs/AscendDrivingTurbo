import pytest

from token_balance.config import ProcessorConfig
from token_balance.errors import ConfigError
from token_balance.estimate.truth import (
    MetadataTruth,
    ProcessorTruth,
    extract_truth,
    get_truth_extractor,
)
from token_balance.models import MediaItem, Sample


class MockProcessor:
    def __init__(self):
        self.calls = []

    def count_tokens(self, text):
        self.calls.append(text)
        return len(text) + 3


def make_sample(**kwargs):
    payload = {
        "sample_id": "s0",
        "index": 0,
        "modality": "text",
        "text": "你好world",
    }
    payload.update(kwargs)
    return Sample(**payload)


def test_metadata_truth_reads_tokens_real():
    sample = make_sample(extra={"tokens_real": 42})
    assert extract_truth(sample, MetadataTruth()) == 42.0


def test_metadata_truth_does_not_treat_text_token_count_as_full_truth():
    assert extract_truth(make_sample(token_count=17), MetadataTruth()) is None
    assert extract_truth(make_sample(), MetadataTruth()) is None


def test_processor_truth_with_mock_processor():
    mock = MockProcessor()
    extractor = ProcessorTruth(ProcessorConfig(hf_path=None), processor=mock)
    assert extract_truth(make_sample(), extractor) == len("你好world") + 3
    assert mock.calls == ["你好world"]


def test_processor_truth_rejects_multimodal_without_custom_extractor():
    sample = make_sample(
        modality="image", images=[MediaItem(kind="image", path="a.png")]
    )
    extractor = ProcessorTruth(ProcessorConfig(), processor=MockProcessor())
    with pytest.raises(ConfigError):
        extract_truth(sample, extractor)


def test_get_truth_extractor_variants():
    assert isinstance(get_truth_extractor("metadata"), MetadataTruth)
    extractor = get_truth_extractor(
        "processor", ProcessorConfig(), processor=MockProcessor()
    )
    assert isinstance(extractor, ProcessorTruth)
    with pytest.raises(ConfigError):
        get_truth_extractor("unknown-extractor")


def test_extract_truth_rejects_non_numeric():
    with pytest.raises(ConfigError):
        extract_truth(make_sample(), lambda sample: "many")