"""
RAGAS Evaluation Script for the RAG Q&A System.

Evaluates all three retrieval strategies (basic, hybrid, re-ranked) using
RAGAS metrics: faithfulness, answer_relevancy, context_precision, context_recall.
Uses Ollama (Llama 3.2) as the RAGAS judge — fully local, no API keys.

Usage:
    python -m eval.evaluate_rag
"""

import json
import os
import sys
import time
from pathlib import Path
from datetime import datetime

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import get_settings
from src.rag_chain import RAGChain


def load_eval_dataset() -> list[dict]:
    """Load the evaluation dataset from eval_dataset.json."""
    dataset_path = Path(__file__).parent / "eval_dataset.json"
    with open(dataset_path) as f:
        return json.load(f)


def setup_rag_chain() -> RAGChain:
    """Initialize and ingest the sample document into a fresh RAG chain."""
    os.environ["CHROMA_PERSIST_DIR"] = "./chroma_db_eval"
    get_settings.cache_clear()
    chain = RAGChain()
    sample_doc = Path(__file__).resolve().parent.parent / "data" / "sample_docs" / "sample.txt"
    chain.ingest(str(sample_doc))
    return chain


def evaluate_strategy(
    chain: RAGChain,
    dataset: list[dict],
    strategy: str,
) -> dict:
    """Run all questions through the RAG chain and collect results.

    Args:
        chain: The RAGChain instance.
        dataset: List of {question, ground_truth} dicts.
        strategy: Name of the strategy for labeling.

    Returns:
        Dict with strategy name, individual results, and aggregate metrics.
    """
    results = []

    for item in dataset:
        question = item["question"]
        ground_truth = item["ground_truth"]

        start = time.time()
        response = chain.ask(question)
        latency = time.time() - start

        answer = response.get("answer", "")
        sources = response.get("sources", [])
        contexts = [s.get("content", "") for s in sources]

        results.append({
            "question": question,
            "answer": answer,
            "ground_truth": ground_truth,
            "contexts": contexts,
            "latency_s": round(latency, 3),
        })
        print(f"  [{strategy}] Q: {question[:60]}... -> {latency:.2f}s")

    return {"strategy": strategy, "results": results}


def compute_ragas_metrics(eval_results: list[dict]) -> dict:
    """Compute RAGAS metrics using Ollama as the judge LLM.

    Falls back to manual proxy metrics if RAGAS is not installed.
    """
    try:
        from ragas import evaluate as ragas_evaluate
        from ragas.metrics import (
            faithfulness,
            answer_relevancy,
            context_precision,
            context_recall,
        )
        from ragas import EvaluationDataset, SingleTurnSample
        from langchain_ollama import ChatOllama, OllamaEmbeddings

        settings = get_settings()

        samples = []
        for r in eval_results:
            samples.append(
                SingleTurnSample(
                    user_input=r["question"],
                    response=r["answer"],
                    reference=r["ground_truth"],
                    retrieved_contexts=r["contexts"] if r["contexts"] else ["No context retrieved."],
                )
            )

        eval_dataset = EvaluationDataset(samples=samples)

        judge_llm = ChatOllama(
            model=settings.llm_model,
            base_url=settings.ollama_base_url,
        )
        judge_embeddings = OllamaEmbeddings(
            model=settings.embedding_model,
            base_url=settings.ollama_base_url,
        )

        result = ragas_evaluate(
            dataset=eval_dataset,
            metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
            llm=judge_llm,
            embeddings=judge_embeddings,
        )

        return {
            k: round(result[k], 4)
            for k in ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]
        }
    except ImportError:
        print("\n⚠️  RAGAS not installed. Computing manual proxy metrics...")
        return compute_manual_metrics(eval_results)
    except Exception as e:
        print(f"\n⚠️  RAGAS evaluation failed: {e}. Computing manual metrics...")
        return compute_manual_metrics(eval_results)


def compute_manual_metrics(eval_results: list[dict]) -> dict:
    """Compute proxy metrics when RAGAS is unavailable.

    - answer_rate: fraction of questions that got a non-empty answer
    - has_context_rate: fraction with at least one retrieved context
    - avg_context_count: average number of retrieved contexts
    - avg_latency: average response time in seconds
    """
    n = len(eval_results)
    if n == 0:
        return {"answer_rate": 0, "has_context_rate": 0, "avg_context_count": 0, "avg_latency": 0}

    return {
        "answer_rate": round(sum(1 for r in eval_results if r["answer"].strip()) / n, 4),
        "has_context_rate": round(sum(1 for r in eval_results if r["contexts"]) / n, 4),
        "avg_context_count": round(sum(len(r["contexts"]) for r in eval_results) / n, 2),
        "avg_latency": round(sum(r["latency_s"] for r in eval_results) / n, 3),
    }


def generate_report(
    all_strategy_results: list[dict],
    output_dir: Path,
) -> None:
    """Generate markdown and JSON reports."""
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # --- JSON report ---
    json_path = output_dir / "evaluation_results.json"
    json_data = {
        "timestamp": timestamp,
        "strategies": all_strategy_results,
    }
    with open(json_path, "w") as f:
        json.dump(json_data, f, indent=2)

    # --- Markdown report ---
    md_path = output_dir / "evaluation_results.md"
    lines = [
        "# RAG Evaluation Results",
        "",
        f"**Generated:** {timestamp}",
        "",
        "## Strategy Comparison",
        "",
    ]

    if all_strategy_results:
        metric_keys = list(all_strategy_results[0]["metrics"].keys())
        header = "| Metric | " + " | ".join(r["strategy"] for r in all_strategy_results) + " |"
        separator = "|" + "|".join(["---"] * (len(all_strategy_results) + 1)) + "|"
        lines.extend([header, separator])
        for key in metric_keys:
            row = f"| {key} | "
            row += " | ".join(str(r["metrics"].get(key, "N/A")) for r in all_strategy_results)
            row += " |"
            lines.append(row)

    lines.extend(["", "## Per-Question Results", ""])

    for sd in all_strategy_results:
        lines.extend([
            f"### {sd['strategy']}",
            "",
            "| # | Question | Latency (s) | Contexts |",
            "|---|----------|-------------|----------|",
        ])
        for i, r in enumerate(sd["results"], 1):
            q = r["question"][:50] + "..." if len(r["question"]) > 50 else r["question"]
            lines.append(f"| {i} | {q} | {r['latency_s']} | {len(r['contexts'])} |")
        lines.append("")

    with open(md_path, "w") as f:
        f.write("\n".join(lines))

    print(f"\n📄 Reports saved to:")
    print(f"   JSON: {json_path}")
    print(f"   Markdown: {md_path}")


def main():
    """Run the full evaluation pipeline."""
    print("=" * 60)
    print("RAG Q&A System — Evaluation Pipeline")
    print("=" * 60)

    dataset = load_eval_dataset()
    print(f"\n📋 Loaded {len(dataset)} evaluation questions")

    print("\n🔧 Initializing RAG chain...")
    chain = setup_rag_chain()

    output_dir = Path(__file__).parent / "results"
    all_results = []

    strategies = [
        ("Basic", False, False),
        ("Hybrid", True, False),
        ("Re-ranked", False, True),
    ]

    for name, hybrid, rerank in strategies:
        print(f"\n{'─' * 40}")
        print(f"📊 Evaluating: {name} strategy")
        print(f"{'─' * 40}")

        os.environ["ENABLE_HYBRID_SEARCH"] = str(hybrid).lower()
        os.environ["ENABLE_RERANKING"] = str(rerank).lower()
        get_settings.cache_clear()

        chain = RAGChain()
        sample_doc = Path(__file__).resolve().parent.parent / "data" / "sample_docs" / "sample.txt"
        chain.ingest(str(sample_doc))

        strategy_results = evaluate_strategy(chain, dataset, name)
        metrics = compute_ragas_metrics(strategy_results["results"])
        strategy_results["metrics"] = metrics
        all_results.append(strategy_results)

        print(f"\n  Metrics for {name}:")
        for k, v in metrics.items():
            print(f"    {k}: {v}")

    generate_report(all_results, output_dir)

    print("\n" + "=" * 60)
    print("✅ Evaluation complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()
