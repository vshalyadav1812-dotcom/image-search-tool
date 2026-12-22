# Benchmark Results (Phases 1 & 7)

## Environment

- OS: Windows, 12 CPU cores
- Runtime: Python 3.13.3, PyTorch `2.8.0+cpu` (CUDA unavailable; VRAM = `N/A`), ChromaDB `1.5.9`, SQLite `3.49.1` (FTS5 enabled)
- Dataset: 60 deterministic synthetic images (semantic scenes, wide off-center panoramas, light-mode receipts, dark-mode screenshots, descriptive wildlife filenames, distractors)
- Queries: 10 graded-relevance queries (visual, negation `-screenshot`, filename, OCR, regional off-center)

Raw JSON outputs:
- Baseline: `benchmarks/results/baseline.json`
- Comparison suite: `benchmarks/results/comparison.json`

## Summary Table

| Configuration | P@5 | P@10 | R@50 | MRR | nDCG@10 | p50 (ms) | p95 (ms) | Throughput | DB Size (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `clip_vit_b32_baseline` (pre-upgrade) | 0.840 | 0.570 | 1.000 | 1.000 | 1.000 | 31.17 | 39.55 | 8.69 img/s | 0.678 |
| `clip_1view_vector_only` | 0.760 | 0.560 | 1.000 | 0.783 | 0.844 | 31.67 | 50.10 | 28.53 img/s | 3.518 |
| `clip_2view_max_vector` | 0.760 | 0.560 | 1.000 | 0.850 | 0.897 | 30.61 | 40.25 | 16.24 img/s | 3.835 |
| **`clip_2view_max_rrf` (default)** | **0.820** | **0.570** | **1.000** | **1.000** | **0.995** | **32.92** | **44.76** | **16.39 img/s** | 3.835 |
| `clip_2view_weighted_rrf` | 0.820 | 0.570 | 1.000 | 0.950 | 0.980 | 34.43 | 40.88 | 16.24 img/s | 3.831 |
| `clip_4view_max_rrf` | 0.840 | 0.570 | 1.000 | 1.000 | 1.000 | 38.05 | 53.23 | 9.26 img/s | 4.261 |
| `clip_2view_max_weighted` | 0.820 | 0.570 | 1.000 | 1.000 | 0.991 | 33.00 | 43.60 | 15.43 img/s | 3.835 |
| `clip_2view_max_rrf_rerank` | 0.700 | 0.550 | 1.000 | 0.867 | 0.895 | 39.98 | 47.99 | 15.60 img/s | 3.831 |

> Baseline RAM: 438.1 MB before / 1058.7 MB after loading `clip-ViT-B-32`. VRAM: `N/A` (CPU-only).

## Decisions Backed by Measurements

1. **Accepted — Prefetched bounded-queue pipeline:** Indexing throughput improved from **8.69 img/s** to **16.39 img/s** (1.89x) with `num_views=2`, and **9.26 img/s** even with `num_views=4`.
2. **Accepted — Independent multi-view embeddings with `max` aggregation:** `2view` max improved MRR (`0.783 -> 0.850`) and nDCG@10 (`0.844 -> 0.897`) over `1view`. Max-similarity outperformed weighted aggregation (`MRR 1.000` vs `0.950`, `nDCG@10 0.995` vs `0.980`).
3. **Accepted — SQLite FTS5 + RRF hybrid retrieval:** Eliminates full-collection lexical metadata scanning while improving nDCG@10 from `0.897` (vector-only) to `0.995` and MRR from `0.850` to `1.000`. RRF slightly outperformed rank-weighted fusion (`0.995` vs `0.991`).
4. **Configurable — `IMAGE_SEARCH_NUM_VIEWS=2` default (`4` optional):** 4-view RRF reached `P@5=0.840, nDCG@10=1.000`, at 1.77x slower indexing and +0.43 MB DB size on 60 images.
5. **Disabled by default — Visual-only second-stage reranker (`IMAGE_SEARCH_RERANK=0`):** Re-sorting hybrid candidates solely by visual cosine similarity regressed `P@5` (`0.820 -> 0.700`) and `nDCG@10` (`0.995 -> 0.895`) by overriding FTS5 lexical ranks. Retained as an opt-in experimental flag only.

## Unexecuted Experimental Models

- **`google/siglip2-so400m-patch14-384`:** Backend implemented in `model_registry.py` (separate 1152-dim collection), not executed in this offline CPU-only sandbox because the weights are not cached locally. Run online with:
  ```bash
  IMAGE_SEARCH_MODEL=google/siglip2-so400m-patch14-384 python benchmarks/benchmark.py --mode suite
  ```
- **`google/embeddinggemma-2`:** Intentionally separated from visual CLIP/SigLIP collections (`IncompatibleModelError` guard) and reserved for separate text/caption evaluation.
