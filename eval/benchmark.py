"""
Performance Benchmarking Script for the RAG Q&A System.

Measures ingestion throughput and query latency across all retrieval strategies.
Runs each query 3 times and reports mean ± std.

Usage:
    python -m eval.benchmark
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

from src.config import get_settings
from src.rag_chain import RAGChain

BENCHMARK_QUESTIONS = [
    "What is machine learning?",
    "What are the three paradigms of machine learning?",
    "What is deep learning?",
    "How do CNNs and RNNs differ?",
    "What is RAG?",
]

NUM_RUNS = 3


def benchmark_ingestion(chain: RAGChain) -> dict:
    """Benchmark document ingestion time."""
    sample_doc = Path(__file__).resolve().parent.parent / "data" / "sample_docs" / "sample.txt"

    times = []
    for i in range(NUM_RUNS):
        start = time.time()
        chain.ingest(str(sample_doc))
        elapsed = time.time() - start
        times.append(elapsed * 1000)  # ms
        print(f"  Ingestion run {i + 1}: {elapsed * 1000:.1f} ms")

    return {
        "mean_ms": round(statistics.mean(times), 1),
        "std_ms": round(statistics.stdev(times) if len(times) > 1 else 0, 1),
    }


def benchmark_queries(
    chain: RAGChain,
    questions: list[str],
    strategy_name: str,
) -> dict:
    """Benchmark query latency for a given strategy."""
    latencies = []

    for q in questions:
        run_times = []
        for _ in range(NUM_RUNS):
            start = time.time()
            chain.ask(q)
            elapsed = time.time() - start
            run_times.append(elapsed * 1000)

        avg = statistics.mean(run_times)
        latencies.append(avg)
        print(f"  [{strategy_name}] Q: {q[:40]}... -> {avg:.0f} ms (avg of {NUM_RUNS})")

    return {
        "strategy": strategy_name,
        "avg_latency_ms": round(statistics.mean(latencies), 1),
        "std_latency_ms": round(statistics.stdev(latencies) if len(latencies) > 1 else 0, 1),
        "min_latency_ms": round(min(latencies), 1),
        "max_latency_ms": round(max(latencies), 1),
    }


def generate_benchmark_report(
    ingestion: dict,
    query_results: list[dict],
    output_dir: Path,
) -> None:
    """Generate markdown benchmark report."""
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    lines = [
        "# Performance Benchmark Results",
        "",
        f"**Generated:** {timestamp}",
        f"**Runs per measurement:** {NUM_RUNS}",
        f"**Questions:** {len(BENCHMARK_QUESTIONS)}",
        "",
        "## Ingestion Performance",
        "",
        "| Metric | Value |",
        "|--------|-------|",
        f"| Mean ingestion time | {ingestion['mean_ms']:.1f} ± {ingestion['std_ms']:.1f} ms |",
        "",
        "## Query Latency by Strategy",
        "",
        "| Strategy | Avg Latency (ms) | Std (ms) | Min (ms) | Max (ms) |",
        "|----------|-----------------|----------|----------|----------|",
    ]

    for r in query_results:
        lines.append(
            f"| {r['strategy']} | {r['avg_latency_ms']:.1f} | "
            f"{r['std_latency_ms']:.1f} | {r['min_latency_ms']:.1f} | "
            f"{r['max_latency_ms']:.1f} |"
        )

    lines.append("")

    md_path = output_dir / "benchmark_results.md"
    with open(md_path, "w") as f:
        f.write("\n".join(lines))

    json_path = output_dir / "benchmark_results.json"
    with open(json_path, "w") as f:
        json.dump(
            {"timestamp": timestamp, "ingestion": ingestion, "queries": query_results},
            f,
            indent=2,
        )

    print(f"\n📄 Benchmark reports saved to: {output_dir}")


def main():
    """Run the full benchmark suite."""
    print("=" * 60)
    print("RAG Q&A System — Performance Benchmark")
    print("=" * 60)

    os.environ["CHROMA_PERSIST_DIR"] = "./chroma_db_bench"
    get_settings.cache_clear()

    output_dir = Path(__file__).parent / "results"

    # Benchmark ingestion
    print("\n📥 Benchmarking ingestion...")
    chain = RAGChain()
    ingestion_results = benchmark_ingestion(chain)
    print(f"  Mean: {ingestion_results['mean_ms']:.1f} ± {ingestion_results['std_ms']:.1f} ms")

    # Benchmark queries per strategy
    strategies = [
        ("Basic", False, False),
        ("Hybrid", True, False),
        ("Re-ranked", False, True),
    ]

    query_results = []
    for name, hybrid, rerank in strategies:
        print(f"\n{'─' * 40}")
        print(f"⏱️  Benchmarking: {name}")
        print(f"{'─' * 40}")

        os.environ["ENABLE_HYBRID_SEARCH"] = str(hybrid).lower()
        os.environ["ENABLE_RERANKING"] = str(rerank).lower()
        get_settings.cache_clear()

        chain = RAGChain()
        sample_doc = Path(__file__).resolve().parent.parent / "data" / "sample_docs" / "sample.txt"
        chain.ingest(str(sample_doc))

        result = benchmark_queries(chain, BENCHMARK_QUESTIONS, name)
        query_results.append(result)

    generate_benchmark_report(ingestion_results, query_results, output_dir)
    shutil.rmtree("./chroma_db_bench", ignore_errors=True)

    print("\n" + "=" * 60)
    print("✅ Benchmark complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()
