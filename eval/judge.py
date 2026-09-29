"""
LLM-as-judge metrics for the RAG evaluation, run on a local Ollama model.

The metrics follow RAGAS's definitions, but are implemented directly because
RAGAS proved unusable with a small local judge: its free-form JSON prompts
made llama3.2 return unparseable text or generate without stopping.

Three techniques keep a 3B judge reliable:

- **Schema-constrained output.** Ollama compiles the Pydantic schema into a
  grammar, so the model can only emit valid JSON, and length limits in the
  schema bound how much it can generate.
- **Quote first.** Before each verdict the model copies the sentence it bases
  the verdict on. Looking the sentence up grounds the decision; without it,
  llama3.2 rejected claims that appeared word for word in the evidence.
- **Deterministic abstention check.** Refusals ("I don't know") are detected
  with a phrase match; the small model could not classify them reliably.

Every score is the share of yes/no verdicts, so each number in the report
can be traced back to individual decisions.
"""

import logging
import re
from statistics import mean
from typing import Annotated

from langchain_ollama import ChatOllama
from pydantic import BaseModel, Field, StringConstraints

logger = logging.getLogger(__name__)

METRICS = ["faithfulness", "answer_correctness", "context_precision", "context_recall"]

# Bounds on what the judge can generate. Without them a small model can
# extend a list or string forever (observed: 23,000+ tokens for one verdict).
MAX_CLAIMS = 8
ShortText = Annotated[str, StringConstraints(max_length=300)]

# The answer prompt tells the model to say it doesn't know when the context
# is insufficient; these are the phrasings it uses for that.
_ABSTENTION = re.compile(
    r"\b(i )?(don'?t|do not) know\b"
    r"|\bnot (enough|sufficient) (information|context)\b"
    r"|\b(context|text|document)s? (doesn'?t|does not) (contain|provide|mention|say)\b"
    r"|\b(cannot|can'?t) (answer|determine)\b",
    re.IGNORECASE,
)

CLAIMS_PROMPT = """List every statement the text makes, whether or not it is true.
Each statement must stand on its own: repeat the subject instead of writing "it" or "they".

Text:
{text}"""

SUPPORT_PROMPT = """Find the sentence in the evidence that states the claim (it may use \
different words), then decide whether it supports the claim.

Evidence:
{evidence}

Claim: {claim}"""


class Claims(BaseModel):
    """Statements extracted from a text."""

    claims: list[ShortText] = Field(
        max_length=MAX_CLAIMS, description="Short, self-contained statements"
    )


class Verdict(BaseModel):
    """A yes/no judgement grounded in a quoted sentence."""

    quote: ShortText = Field(
        description="The sentence the verdict is based on, copied word for word, "
        "or an empty string if there is none"
    )
    verdict: bool


def is_abstention(answer: str) -> bool:
    """Does the answer decline to answer ("I don't know", ...)?"""
    return not answer.strip() or bool(_ABSTENTION.search(answer))


class Judge:
    """Asks a local Ollama model small, structured yes/no questions."""

    def __init__(self, model: str, base_url: str) -> None:
        # num_predict is a backstop in case the schema limits are not enough.
        llm = ChatOllama(
            model=model, base_url=base_url, temperature=0, num_ctx=8192, num_predict=1024
        )
        self._claims = llm.with_structured_output(Claims, method="json_schema")
        self._verdict = llm.with_structured_output(Verdict, method="json_schema")

    def extract_claims(self, text: str) -> list[str] | None:
        """Split *text* into distinct claims, or ``None`` if the judge failed."""
        try:
            result = self._claims.invoke(CLAIMS_PROMPT.format(text=text))
        except Exception as exc:
            logger.warning("Claim extraction failed: %s", exc)
            return None
        # Small models repeat themselves; keep the first copy of each claim.
        unique: dict[str, str] = {}
        for claim in result.claims:
            claim = claim.strip()
            unique.setdefault(claim.lower().rstrip("."), claim)
        return [c for c in unique.values() if c]

    def supports(self, evidence: str, claim: str) -> bool | None:
        """Is *claim* supported by *evidence*? ``None`` if the judge failed."""
        return self._ask(SUPPORT_PROMPT.format(evidence=evidence, claim=claim))

    def is_relevant(self, question: str, passage: str) -> bool | None:
        """Does *passage* help answer *question*? ``None`` if the judge failed.

        Phrased as a claim for :meth:`supports`: on a labelled check this was
        right 6/6 times, versus 2/5 for a direct "is this relevant?" prompt.
        """
        claim = f"The evidence contains information that answers the question: {question}"
        return self.supports(passage, claim)

    def _ask(self, prompt: str) -> bool | None:
        try:
            return self._verdict.invoke(prompt).verdict
        except Exception as exc:
            # One bad verdict should cost one data point, not the whole run.
            logger.warning("Judge verdict failed: %s", exc)
            return None


def _fraction(verdicts: list[bool | None]) -> float | None:
    """Share of True verdicts, ignoring failed (``None``) ones."""
    valid = [v for v in verdicts if v is not None]
    return round(mean(valid), 4) if valid else None


def score_sample(
    judge: Judge,
    question: str,
    answer: str,
    contexts: list[str],
    reference_claims: list[str],
    answerable: bool = True,
) -> dict:
    """Score one answered question.

    Metrics (each in [0, 1], ``None`` when undefined or the judge failed):

    - ``faithfulness`` – share of the answer's claims supported by the
      retrieved context. Undefined when the answer abstains.
    - ``answer_correctness`` – share of the ground-truth claims the answer
      states. For an unanswerable question, 1 if the answer abstains and 0
      if it answers anyway.
    - ``context_precision`` – share of retrieved chunks relevant to the
      question.
    - ``context_recall`` – share of the ground-truth claims found in the
      retrieved context. Undefined for unanswerable questions.

    Args:
        reference_claims: Claims extracted from the ground-truth answer
            (extracted once per question and reused across strategies).
        answerable: ``False`` when the document does not contain the answer,
            so declining to answer is the correct behaviour.
    """
    context_text = "\n\n".join(contexts)
    abstained = is_abstention(answer)

    if abstained:
        faithfulness = None
    else:
        answer_claims = judge.extract_claims(answer)
        faithfulness = (
            _fraction([judge.supports(context_text, c) for c in answer_claims])
            if answer_claims
            else None
        )

    if not answerable:
        correctness = 1.0 if abstained else 0.0
    elif abstained:
        correctness = 0.0
    else:
        correctness = _fraction([judge.supports(answer, c) for c in reference_claims])

    if not answerable:
        recall = None
    elif contexts:
        recall = _fraction([judge.supports(context_text, c) for c in reference_claims])
    else:
        recall = 0.0

    return {
        "faithfulness": faithfulness,
        "answer_correctness": correctness,
        "context_precision": _fraction([judge.is_relevant(question, c) for c in contexts])
        if contexts
        else 0.0,
        "context_recall": recall,
        "abstained": abstained,
        "answerable": answerable,
    }


def aggregate(scores: list[dict]) -> dict:
    """Average per-question scores, skipping undefined (``None``) values.

    Refusals are split by whether they were right: ``false_refusal_rate`` is
    the share of answerable questions the model declined, and
    ``correct_refusal_rate`` the share of unanswerable ones it declined.
    """
    metrics = {}
    for key in METRICS:
        values = [s[key] for s in scores if s.get(key) is not None]
        metrics[key] = round(mean(values), 4) if values else None

    answerable = [s["abstained"] for s in scores if s.get("answerable", True)]
    unanswerable = [s["abstained"] for s in scores if not s.get("answerable", True)]
    metrics["false_refusal_rate"] = round(mean(answerable), 4) if answerable else None
    metrics["correct_refusal_rate"] = round(mean(unanswerable), 4) if unanswerable else None
    return metrics
