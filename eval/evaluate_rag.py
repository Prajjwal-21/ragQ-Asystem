"""
Retrieval-strategy evaluation for the RAG Q&A System.

Answers the 20 questions in eval_dataset.json with each retrieval strategy
(basic, hybrid, re-ranked) and scores the answers with a local LLM judge
(see eval/judge.py): faithfulness, answer correctness, context precision and
context recall. Fully local — Ollama only, no API keys.

Usage:
    python -m eval.evaluate_rag
    JUDGE_MODEL=qwen2.5:7b python -m eval.evaluate_rag   # stronger judge
"""

import json
import os
import shutil
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from eval.judge import METRICS, Judge, aggregate, is_abstention, score_sample
from src.config import get_settings
from src.rag_chain import RAGChain

SAMPLE_DOC = Path(__file__).resolve().parent.parent / "data" / "sample_docs" / "sample.txt"
PERSIST_DIR = "./chroma_db_eval"

# Settings shared by every strategy. The sample document is short, so small
# chunks are needed for retrieval to actually choose between passages (at the
# default 1000 characters it is only 3 chunks, and every strategy would
# retrieve all of them). Temperature 0 makes answers reproducible.
COMMON_SETTINGS = {
    "CHUNK_SIZE": "300",
    "CHUNK_OVERLAP": "50",
    "LLM_TEMPERATURE": "0",
    "CHROMA_PERSIST_DIR": PERSIST_DIR,
}

# Every strategy hands the LLM 4 chunks, so the comparison is fair. The
# re-ranker picks its 4 from a wider pool of 8 candidates.
STRATEGIES = [
    ("Basic", {"ENABLE_HYBRID_SEARCH": "false", "ENABLE_RERANKING": "false", "RETRIEVER_K": "4"}),
    ("Hybrid", {"ENABLE_HYBRID_SEARCH": "true", "ENABLE_RERANKING": "false", "RETRIEVER_K": "4"}),
    (
        "Re-ranked",
        {
            "ENABLE_HYBRID_SEARCH": "false",
            "ENABLE_RERANKING": "true",
            "RETRIEVER_K": "8",
            "RERANKER_TOP_N": "4",
        },
    ),
]


def load_eval_dataset() -> list[dict]:
    """Load the evaluation dataset from eval_dataset.json."""
    dataset_path = Path(__file__).parent / "eval_dataset.json"
    with open(dataset_path) as f:
        return json.load(f)


def build_chain(strategy_settings: dict) -> RAGChain:
    """Create a RAG chain for one strategy and index the sample document."""
    os.environ.update({**COMMON_SETTINGS, **strategy_settings})
    get_settings.cache_clear()
    chain = RAGChain()
    chain.ingest(str(SAMPLE_DOC))
    return chain


def answer_questions(chain: RAGChain, dataset: list[dict], strategy: str) -> list[dict]:
    """Ask every question and record the answer, contexts and latency."""
    results = []
    for item in dataset:
        start = time.time()
        try:
            response = chain.ask(item["question"])
            error = None
        except Exception as exc:
            # Record the failure so one bad question does not abort the run.
            response, error = {"answer": "", "sources": []}, str(exc)
            print(f"  [{strategy}] ⚠️  Failed: {exc}")
        latency = time.time() - start

        results.append(
            {
                "question": item["question"],
                "ground_truth": item["ground_truth"],
                "answer": response["answer"],
                "contexts": [s["content"] for s in response["sources"]],
                "latency_s": round(latency, 3),
                "error": error,
            }
        )
        print(f"  [{strategy}] {latency:5.2f}s  {item['question'][:60]}")
    return results


def score_results(judge: Judge, results: list[dict], reference_claims: dict) -> dict:
    """Judge every answer in place and return the strategy's averages."""
    scored = []
    for i, r in enumerate(results, 1):
        if r["error"]:
            continue
        r["scores"] = score_sample(
            judge,
            r["question"],
            r["answer"],
            r["contexts"],
            reference_claims[r["question"]],
            # The dataset marks questions the document cannot answer with a
            # ground truth like "The document does not contain information…".
            answerable=not is_abstention(r["ground_truth"]),
        )
        scored.append(r["scores"])
        print(f"  judged {i}/{len(results)}", end="\r")

    metrics = aggregate(scored)
    answered = [r for r in results if not r["error"]]
    # The median, because the first question of a strategy also pays one-time
    # costs such as loading the cross-encoder.
    metrics["median_latency_s"] = (
        round(statistics.median(r["latency_s"] for r in answered), 2) if answered else None
    )
    metrics["errors"] = len(results) - len(answered)
    return metrics


def _fmt(value) -> str:
    if value is None:
        return "–"
    return f"{value:.2f}" if isinstance(value, float) else str(value)


def generate_report(all_results: list[dict], judge_model: str, output_dir: Path) -> None:
    """Write evaluation_results.json and evaluation_results.md."""
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    json_path = output_dir / "evaluation_results.json"
    with open(json_path, "w") as f:
        json.dump(
            {
                "timestamp": timestamp,
                "judge_model": judge_model,
                "settings": {"common": COMMON_SETTINGS, "strategies": dict(STRATEGIES)},
                "strategies": all_results,
            },
            f,
            indent=2,
        )

    names = [r["strategy"] for r in all_results]
    rows = [*METRICS, "false_refusal_rate", "correct_refusal_rate", "median_latency_s", "errors"]
    lines = [
        "# RAG Evaluation Results",
        "",
        f"**Generated:** {timestamp} · **Judge:** `{judge_model}` · "
        f"**Questions:** {len(all_results[0]['results']) if all_results else 0}",
        "",
        "## Strategy comparison",
        "",
        "| Metric | " + " | ".join(names) + " |",
        "|---" * (len(names) + 1) + "|",
    ]
    for key in rows:
        lines.append(
            f"| {key} | " + " | ".join(_fmt(r["metrics"].get(key)) for r in all_results) + " |"
        )

    lines.extend(["", "## Per-question results", ""])
    for sd in all_results:
        lines.extend(
            [
                f"### {sd['strategy']}",
                "",
                "| # | Question | Faithful | Correct | Ctx precision | Ctx recall | Latency (s) |",
                "|---|---|---|---|---|---|---|",
            ]
        )
        for i, r in enumerate(sd["results"], 1):
            s = r.get("scores", {})
            q = r["question"] if len(r["question"]) <= 55 else r["question"][:52] + "…"
            lines.append(
                f"| {i} | {q} | {_fmt(s.get('faithfulness'))} | "
                f"{_fmt(s.get('answer_correctness'))} | {_fmt(s.get('context_precision'))} | "
                f"{_fmt(s.get('context_recall'))} | {r['latency_s']} |"
            )
        lines.append("")

    md_path = output_dir / "evaluation_results.md"
    md_path.write_text("\n".join(lines))
    print(f"\n📄 Reports saved to:\n   JSON: {json_path}\n   Markdown: {md_path}")


def main():
    """Run the full evaluation pipeline."""
    print("=" * 60)
    print("RAG Q&A System — Evaluation Pipeline")
    print("=" * 60)

    dataset = load_eval_dataset()
    print(f"\n📋 Loaded {len(dataset)} evaluation questions")

    settings = get_settings()
    # Defaults to the app's own model; a larger model judges more reliably.
    judge_model = os.environ.get("JUDGE_MODEL", settings.llm_model)
    judge = Judge(judge_model, settings.ollama_base_url)
    print(f"⚖️  Judge model: {judge_model}")

    # Ground-truth claims do not depend on the strategy: extract them once.
    print("🔍 Extracting ground-truth claims…")
    reference_claims = {
        item["question"]: judge.extract_claims(item["ground_truth"]) or [] for item in dataset
    }

    shutil.rmtree(PERSIST_DIR, ignore_errors=True)
    all_results = []
    for name, strategy_settings in STRATEGIES:
        print(f"\n{'─' * 40}\n📊 Evaluating: {name}\n{'─' * 40}")
        chain = build_chain(strategy_settings)
        results = answer_questions(chain, dataset, name)
        metrics = score_results(judge, results, reference_claims)
        all_results.append({"strategy": name, "metrics": metrics, "results": results})

        print(f"\n  Metrics for {name}:")
        for k, v in metrics.items():
            print(f"    {k}: {_fmt(v)}")

    generate_report(all_results, judge_model, Path(__file__).parent / "results")
    shutil.rmtree(PERSIST_DIR, ignore_errors=True)

    print("\n" + "=" * 60)
    print("✅ Evaluation complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()
