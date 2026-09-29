# Chunking Strategy Analysis

**Generated:** 2026-09-29 23:28:02
**Test questions:** 5

## Results

| Chunk Size | Overlap | Chunks | Avg Latency (ms) | Avg Contexts |
|-----------|---------|--------|------------------|-------------|
| 500 | 50 | 7 | 3854.6 | 5.0 |
| 500 | 100 | 8 | 4366.4 | 5.0 |
| 1000 | 200 | 3 | 3668.4 | 3.0 |
| 2000 | 400 | 2 | 4591.3 | 2.0 |

## Analysis

- **Smaller chunks** (500) produce more granular retrieval but increase index size
- **Larger chunks** (2000) preserve more context per chunk but may retrieve irrelevant content
- **Overlap** helps maintain context continuity at chunk boundaries
- The optimal configuration depends on your specific document structure and query patterns