"""
Chunking Strategy Analysis for the RAG Q&A System.

Tests multiple chunk_size/chunk_overlap configurations and measures
their impact on retrieval quality and latency.

Usage:
    python -m eval.chunking_analysis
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
from src.document_processor import DocumentProcessor
from src.rag_chain import RAGChain

CHUNKING_CONFIGS = [
    {"chunk_size": 500, "chunk_overlap": 50},
    {"chunk_size": 500, "chunk_overlap": 100},
    {"chunk_size": 1000, "chunk_overlap": 200},
    {"chunk_size": 2000, "chunk_overlap": 400},
]

TEST_QUESTIONS = [
    "What is machine learning?",
    "What are the three primary paradigms in machine learning?",
    "What is deep learning?",
    "What are CNNs used for?",
    "What is RAG?",
]


def analyze_config(chunk_size: int, chunk_overlap: int, config_idx: int) -> dict:
    """Analyze a single chunking configuration."""
    persist_dir = f"./chroma_db_chunk_{config_idx}"

    # Set environment
    os.environ["CHUNK_SIZE"] = str(chunk_size)
    os.environ["CHUNK_OVERLAP"] = str(chunk_overlap)
    os.environ["CHROMA_PERSIST_DIR"] = persist_dir
    os.environ["ENABLE_HYBRID_SEARCH"] = "false"
    os.environ["ENABLE_RERANKING"] = "false"
    get_settings.cache_clear()

    # Process document to count chunks
    processor = DocumentProcessor(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    sample_doc = Path(__file__).resolve().parent.parent / "data" / "sample_docs" / "sample.txt"
    chunks = processor.process(str(sample_doc))
    num_chunks = len(chunks)

    # Create chain and ingest
    chain = RAGChain()
    chain.ingest(str(sample_doc))

    # Run test questions
    latencies = []
    context_counts = []
    for q in TEST_QUESTIONS:
        start = time.time()
        result = chain.ask(q)
        elapsed = (time.time() - start) * 1000
        latencies.append(elapsed)
        context_counts.append(len(result.get("sources", [])))

    avg_latency = statistics.mean(latencies)
    avg_contexts = statistics.mean(context_counts)

    # Cleanup
    shutil.rmtree(persist_dir, ignore_errors=True)

    return {
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
        "num_chunks": num_chunks,
        "avg_latency_ms": round(avg_latency, 1),
        "avg_contexts": round(avg_contexts, 1),
    }


def generate_chunking_report(results: list[dict], output_dir: Path) -> None:
    """Generate markdown report for chunking analysis."""
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    lines = [
        "# Chunking Strategy Analysis",
        "",
        f"**Generated:** {timestamp}",
        f"**Test questions:** {len(TEST_QUESTIONS)}",
        "",
        "## Results",
        "",
        "| Chunk Size | Overlap | Chunks | Avg Latency (ms) | Avg Contexts |",
        "|-----------|---------|--------|------------------|-------------|",
    ]

    for r in results:
        lines.append(
            f"| {r['chunk_size']} | {r['chunk_overlap']} | {r['num_chunks']} | "
            f"{r['avg_latency_ms']:.1f} | {r['avg_contexts']:.1f} |"
        )

    lines.extend(
        [
            "",
            "## Analysis",
            "",
            "- **Smaller chunks** (500) produce more granular retrieval but increase index size",
            "- **Larger chunks** (2000) preserve more context per chunk but may retrieve irrelevant content",
            "- **Overlap** helps maintain context continuity at chunk boundaries",
            "- The optimal configuration depends on your specific document structure and query patterns",
        ]
    )

    md_path = output_dir / "chunking_analysis.md"
    with open(md_path, "w") as f:
        f.write("\n".join(lines))

    json_path = output_dir / "chunking_analysis.json"
    with open(json_path, "w") as f:
        json.dump({"timestamp": timestamp, "results": results}, f, indent=2)

    print(f"\n📄 Chunking analysis saved to: {output_dir}")


def main():
    """Run the full chunking analysis."""
    print("=" * 60)
    print("RAG Q&A System — Chunking Strategy Analysis")
    print("=" * 60)

    results = []
    for i, config in enumerate(CHUNKING_CONFIGS):
        print(f"\n{'─' * 40}")
        print(
            f"📐 Config {i + 1}/{len(CHUNKING_CONFIGS)}: "
            f"size={config['chunk_size']}, overlap={config['chunk_overlap']}"
        )
        print(f"{'─' * 40}")

        result = analyze_config(config["chunk_size"], config["chunk_overlap"], i)
        results.append(result)
        print(f"  Chunks: {result['num_chunks']}, Avg latency: {result['avg_latency_ms']:.1f} ms")

    output_dir = Path(__file__).parent / "results"
    generate_chunking_report(results, output_dir)

    print("\n" + "=" * 60)
    print("✅ Chunking analysis complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()
