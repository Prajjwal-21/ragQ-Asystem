"""
Tests for the evaluation metrics in eval/judge.py.

A stub judge with scripted verdicts stands in for the LLM, so these tests
check the metric definitions without Ollama.
"""

import pytest

from eval.judge import aggregate, is_abstention, score_sample

CONTEXTS = ["Deep learning uses neural networks with many layers.", "K-means is unsupervised."]
REFERENCE = ["Deep learning uses neural networks", "Deep learning uses many layers"]


class StubJudge:
    """Supports a claim when all its words appear in the evidence."""

    def __init__(self, claims: list[str] | None):
        self._claims = claims

    def extract_claims(self, text):
        return self._claims

    def supports(self, evidence, claim):
        return all(word in evidence.lower() for word in claim.lower().split())

    def is_relevant(self, question, passage):
        return "deep learning" in passage.lower()


@pytest.mark.parametrize(
    "answer",
    [
        "I don't know.",
        "The context does not contain information about RAG.",
        "There is not enough information to answer.",
        "",
    ],
)
def test_detects_abstentions(answer):
    assert is_abstention(answer)


def test_normal_answer_is_not_an_abstention():
    assert not is_abstention("Deep learning uses neural networks with many layers.")


def test_faithful_complete_answer():
    answer = "Deep learning uses neural networks with many layers."
    judge = StubJudge(
        claims=["Deep learning uses neural networks", "Deep learning uses many layers"]
    )
    scores = score_sample(judge, "What is deep learning?", answer, CONTEXTS, REFERENCE)
    assert scores == {
        "faithfulness": 1.0,
        "answer_correctness": 1.0,
        "context_precision": 0.5,  # the K-means chunk is irrelevant
        "context_recall": 1.0,
        "abstained": False,
        "answerable": True,
    }


def test_hallucinated_answer_is_unfaithful():
    answer = "Deep learning was invented by Google in 2019."
    judge = StubJudge(claims=["Deep learning was invented by Google", "invented in 2019"])
    scores = score_sample(judge, "What is deep learning?", answer, CONTEXTS, REFERENCE)
    assert scores["faithfulness"] == 0.0
    assert scores["answer_correctness"] == 0.0


def test_abstention_has_no_faithfulness_and_zero_correctness():
    judge = StubJudge(claims=["should not be used"])
    scores = score_sample(judge, "What is RAG?", "I don't know.", CONTEXTS, REFERENCE)
    assert scores["abstained"] is True
    assert scores["faithfulness"] is None
    assert scores["answer_correctness"] == 0.0


def test_failed_claim_extraction_leaves_faithfulness_undefined():
    judge = StubJudge(claims=None)
    scores = score_sample(judge, "Q", "Deep learning uses neural networks.", CONTEXTS, REFERENCE)
    assert scores["faithfulness"] is None
    assert scores["abstained"] is False


def test_no_contexts_scores_zero_retrieval():
    judge = StubJudge(claims=["Deep learning uses neural networks"])
    scores = score_sample(judge, "Q", "Deep learning uses neural networks.", [], REFERENCE)
    assert scores["context_precision"] == 0.0
    assert scores["context_recall"] == 0.0


def test_refusing_an_unanswerable_question_is_correct():
    judge = StubJudge(claims=["should not be used"])
    scores = score_sample(
        judge,
        "How many parameters does LLaMA have?",
        "I don't know.",
        CONTEXTS,
        [],
        answerable=False,
    )
    assert scores["answer_correctness"] == 1.0
    assert scores["context_recall"] is None


def test_answering_an_unanswerable_question_is_wrong():
    judge = StubJudge(claims=["LLaMA has 65 billion parameters"])
    scores = score_sample(
        judge,
        "How many parameters does LLaMA have?",
        "LLaMA has 65 billion parameters.",
        CONTEXTS,
        [],
        answerable=False,
    )
    assert scores["answer_correctness"] == 0.0
    assert scores["faithfulness"] == 0.0


def test_aggregate_skips_undefined_values():
    scores = [
        {
            "faithfulness": 1.0,
            "answer_correctness": 1.0,
            "context_precision": 1.0,
            "context_recall": 1.0,
            "abstained": False,
        },
        {
            "faithfulness": None,
            "answer_correctness": 0.0,
            "context_precision": 0.5,
            "context_recall": 0.5,
            "abstained": True,
        },
    ]
    metrics = aggregate(scores)
    assert metrics["faithfulness"] == 1.0  # the abstention is not counted
    assert metrics["answer_correctness"] == 0.5
    assert metrics["false_refusal_rate"] == 0.5


def test_aggregate_splits_refusals_by_answerability():
    base = {
        m: 1.0
        for m in ["faithfulness", "answer_correctness", "context_precision", "context_recall"]
    }
    scores = [
        {**base, "abstained": True, "answerable": True},
        {**base, "abstained": False, "answerable": True},
        {**base, "abstained": True, "answerable": False},
    ]
    metrics = aggregate(scores)
    assert metrics["false_refusal_rate"] == 0.5
    assert metrics["correct_refusal_rate"] == 1.0
