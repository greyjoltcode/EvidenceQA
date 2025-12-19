"""Tests for retrieval module."""

import pytest

from evidenceqa.retrieve import BM25Retriever, build_evidence_pack, tokenize


class TestTokenize:
    """Tests for tokenize function."""

    def test_basic_tokenization(self):
        """Basic text is tokenized correctly."""
        tokens = tokenize("Hello world")
        assert tokens == ["hello", "world"]

    def test_lowercase_conversion(self):
        """Text is converted to lowercase."""
        tokens = tokenize("HELLO World")
        assert tokens == ["hello", "world"]

    def test_punctuation_handling(self):
        """Punctuation is handled correctly."""
        tokens = tokenize("Hello, world! How are you?")
        assert "hello" in tokens
        assert "world" in tokens
        assert "how" in tokens

    def test_short_tokens_filtered(self):
        """Single character tokens are filtered out."""
        tokens = tokenize("a b c hello world")
        assert "a" not in tokens
        assert "b" not in tokens
        assert "hello" in tokens

    def test_numbers_preserved(self):
        """Numbers are preserved in tokens."""
        tokens = tokenize("The trial had 200 participants")
        assert "200" in tokens
        assert "trial" in tokens


class TestBM25Retriever:
    """Tests for BM25Retriever class."""

    def test_build_index(self, sample_passages):
        """Index is built from passages."""
        retriever = BM25Retriever()
        retriever.build_index(sample_passages)

        assert retriever.is_indexed
        assert retriever.passage_count == len(sample_passages)

    def test_search_returns_results(self, sample_passages):
        """Search returns relevant results."""
        retriever = BM25Retriever()
        retriever.build_index(sample_passages)

        results = retriever.search("diabetes treatment efficacy")
        assert len(results) > 0

    def test_search_ranking_is_deterministic(self, sample_passages):
        """Same query returns same ranking every time."""
        retriever = BM25Retriever()
        retriever.build_index(sample_passages)

        query = "clinical trial participants"
        rankings = []
        for _ in range(10):
            results = retriever.search(query, top_k=5)
            rankings.append([r.id for r in results])

        for i, ranking in enumerate(rankings[1:], 1):
            assert ranking == rankings[0], f"Ranking {i} differs from ranking 0"

    def test_search_scores_are_deterministic(self, sample_passages):
        """Same query returns same scores every time."""
        retriever = BM25Retriever()
        retriever.build_index(sample_passages)

        query = "safety profile adverse events"
        scores_list = []
        for _ in range(5):
            results = retriever.search(query, top_k=5)
            scores_list.append([(r.id, r.score) for r in results])

        for i, scores in enumerate(scores_list[1:], 1):
            assert scores == scores_list[0], f"Scores {i} differ"

    def test_index_order_does_not_affect_ranking(self, sample_passages):
        """Shuffling passages doesn't change which results are returned."""
        import random

        retriever1 = BM25Retriever()
        retriever1.build_index(sample_passages)

        shuffled = sample_passages.copy()
        random.seed(42)
        random.shuffle(shuffled)

        retriever2 = BM25Retriever()
        retriever2.build_index(shuffled)

        query = "trial participants clinical"
        results1 = {r.id for r in retriever1.search(query, top_k=5)}
        results2 = {r.id for r in retriever2.search(query, top_k=5)}

        # Same passages should be returned (order may vary with tied scores)
        assert results1 == results2

    def test_empty_query_returns_empty_results(self, sample_passages):
        """Empty query returns empty results."""
        retriever = BM25Retriever()
        retriever.build_index(sample_passages)

        results = retriever.search("")
        assert results == []

    def test_top_k_limits_results(self, sample_passages):
        """Results are limited by top_k."""
        retriever = BM25Retriever()
        retriever.build_index(sample_passages)

        results = retriever.search("trial", top_k=2)
        assert len(results) <= 2

    def test_min_score_filters_results(self, sample_passages):
        """Results below min_score are filtered."""
        retriever = BM25Retriever()
        retriever.build_index(sample_passages)

        # Very high threshold should return few/no results
        results = retriever.search("trial", min_score=100.0)
        for r in results:
            assert r.score >= 100.0

    def test_get_passage_ids(self, sample_passages):
        """Get all indexed passage IDs."""
        retriever = BM25Retriever()
        retriever.build_index(sample_passages)

        ids = retriever.get_passage_ids()
        expected = {p.id for p in sample_passages}
        assert ids == expected


class TestBuildEvidencePack:
    """Tests for build_evidence_pack function."""

    def test_no_limit_returns_all(self, sample_passages):
        """Without token limit, all passages returned."""
        retriever = BM25Retriever()
        retriever.build_index(sample_passages)
        results = retriever.search("trial", top_k=10)

        evidence = build_evidence_pack(results, max_tokens=None)
        assert len(evidence) == len(results)

    def test_token_limit_respected(self, sample_passages):
        """Token limit is respected."""
        retriever = BM25Retriever()
        retriever.build_index(sample_passages)
        results = retriever.search("trial", top_k=10)

        # Set very low token limit
        evidence = build_evidence_pack(results, max_tokens=20)

        total_tokens = sum(e.token_count for e in evidence)
        assert total_tokens <= 20

    def test_preserves_score_order(self, sample_passages):
        """Evidence pack preserves score order."""
        retriever = BM25Retriever()
        retriever.build_index(sample_passages)
        results = retriever.search("diabetes efficacy", top_k=10)

        evidence = build_evidence_pack(results, max_tokens=1000)

        # Scores should be in descending order
        scores = [e.score for e in evidence]
        assert scores == sorted(scores, reverse=True)
