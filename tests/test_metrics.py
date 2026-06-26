"""Unit tests for metrics module."""

import pytest
from src.metrics import rouge_l


class TestRougeL:
    """ROUGE-L metric tests."""

    def test_exact_match(self):
        """Identical strings should yield ROUGE-L of 1.0."""
        score = rouge_l("test", "test")
        assert score == 1.0

    def test_empty_strings(self):
        """Both empty strings should yield a valid score."""
        score = rouge_l("", "")
        # ROUGE-L with empty strings: typically 0.0 or 1.0 depending on scorer
        assert score >= 0.0

    def test_no_overlap(self):
        """Completely different strings should yield near-zero score."""
        score = rouge_l("abc def", "xyz 123")
        assert score == 0.0

    def test_partial_overlap(self):
        """Partially overlapping strings should yield score between 0 and 1."""
        score = rouge_l("Ankara is the capital", "Ankara")
        assert 0 < score < 1.0

    def test_accented_characters(self):
        """Turkish characters should work correctly."""
        score = rouge_l("İstanbul Boğazı", "İstanbul")
        assert 0 < score < 1.0

    def test_reference_longer_than_prediction(self):
        """Handles case where reference is longer than prediction."""
        ref = "Bu uzun bir referans metnidir"
        pred = "referans"
        score = rouge_l(ref, pred)
        assert 0 <= score <= 1.0

    def test_case_sensitivity(self):
        """ROUGE with stemming should handle case differences."""
        score = rouge_l("Running", "running")
        # With stemming, these should match exactly
        assert score == 1.0


class TestLlamaJudge:
    """LLM Judge tests (mock client)."""

    def test_judge_returns_int(self):
        """Test that llm_judge returns 0 on empty response (no real API)."""
        from src.metrics import llm_judge

        class MockClient:
            def complete(self, prompt, system=""):
                return {"text": ""}

        client = MockClient()
        result = llm_judge("some output", "some expected", client)
        assert result == 0  # Empty response causes ValueError → returns 0

    def test_judge_handles_exception(self):
        """Test that llm_judge handles client exceptions gracefully."""
        from src.metrics import llm_judge

        class BrokenClient:
            def complete(self, prompt, system=""):
                raise Exception("API error")

        client = BrokenClient()
        result = llm_judge("output", "expected", client)
        assert result == 0  # Exception should return 0