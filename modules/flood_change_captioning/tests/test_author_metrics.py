import torch
import pytest

from modules.flood_change_captioning.src.author_metrics import (
    compute_author_metric_report,
    sharpened_cosine_similarity,
)


class _FakeSentenceEncoder:
    def encode(self, values, *, normalize_embeddings, batch_size, show_progress_bar):
        assert normalize_embeddings is True
        assert batch_size == 8
        assert show_progress_bar is False
        if values[0].startswith("prediction"):
            return torch.tensor([[1.0, 0.0], [0.0, 1.0]])
        return torch.tensor([[1.0, 0.0], [0.6, 0.8]])


class _FakeMetric:
    def __init__(self, key, value):
        self.key = key
        self.value = value

    def compute(self, *, predictions, references):
        assert len(predictions) == len(references)
        return {self.key: self.value}


def test_sharpened_cosine_similarity_matches_rscc_q_zero_p_three_protocol():
    predictions = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    references = torch.tensor([[1.0, 0.0], [0.6, 0.8]])

    score = sharpened_cosine_similarity(predictions, references)

    assert score == pytest.approx(0.756)


def test_author_metric_report_reports_overall_and_source_groups_in_paper_units():
    pairs = [
        {"sample_id": "ebd-1", "source_dataset": "EBD", "prediction": "prediction one two", "reference": "reference one"},
        {"sample_id": "xbd-1", "source_dataset": "xBD", "prediction": "prediction three", "reference": "reference three four"},
    ]

    report = compute_author_metric_report(
        pairs,
        sentence_encoder=_FakeSentenceEncoder(),
        rouge_metric=_FakeMetric("rougeL", 0.25),
        meteor_metric=_FakeMetric("meteor", 0.5),
        batch_size=8,
    )

    assert report["overall"] == {
        "sample_count": 2,
        "rouge_l_percent": 25.0,
        "meteor_percent": 50.0,
        "st5_scs_percent": pytest.approx(75.6),
        "avg_word_length": 2.5,
    }
    assert report["by_source"]["EBD"]["sample_count"] == 1
    assert report["by_source"]["xBD"]["avg_word_length"] == 2.0
