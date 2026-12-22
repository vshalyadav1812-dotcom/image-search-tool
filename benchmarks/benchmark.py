"""Reproducible benchmark harness for Image Search Tool (Phases 1 & 7).

Creates a deterministic local image dataset (semantic color/shape scenes, dark/light OCR
text cards, descriptive filenames, and varied aspect ratios) and evaluates:
- Precision@5, Precision@10, Recall@50, MRR, nDCG@10
- p50 / p95 query latency (ms)
- Indexing throughput (images/sec)
- RAM usage (MB), VRAM usage (MB or N/A on CPU)
- Database size on disk (MB)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import psutil
from PIL import Image, ImageDraw, ImageFont

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


def _load_font(size: int = 28) -> ImageFont.ImageFont:
    for candidate in (
        "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/segoeui.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ):
        if os.path.isfile(candidate):
            try:
                return ImageFont.truetype(candidate, size)
            except Exception:
                pass
    return ImageFont.load_default()


def build_benchmark_dataset(dataset_dir: Path) -> Tuple[List[Path], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Generate a deterministic benchmark corpus and graded relevance query set."""
    if dataset_dir.exists():
        shutil.rmtree(dataset_dir)
    dataset_dir.mkdir(parents=True, exist_ok=True)

    font = _load_font(30)
    small_font = _load_font(20)
    manifest: List[Dict[str, Any]] = []
    paths: List[Path] = []

    def save_img(rel_path: str, img: Image.Image, tags: List[str], ocr_hint: str = "") -> None:
        full_path = dataset_dir / rel_path
        full_path.parent.mkdir(parents=True, exist_ok=True)
        img.save(full_path, quality=92)
        paths.append(full_path)
        manifest.append(
            {
                "id": rel_path.replace("\\", "/"),
                "path": str(full_path.resolve()),
                "tags": tags,
                "ocr_hint": ocr_hint,
                "aspect_ratio": round(img.size[0] / max(1, img.size[1]), 3),
            }
        )

    # Category 1: Ocean / beach scenes (8 images)
    for i in range(8):
        w, h = (640, 360) if i % 2 == 0 else (420, 420)
        img = Image.new("RGB", (w, h), (30, 120 + (i * 5) % 40, 210))
        d = ImageDraw.Draw(img)
        d.rectangle([0, int(h * 0.65), w, h], fill=(232, 208, 152))
        d.ellipse([w - 130, 30, w - 50, 110], fill=(255, 224, 90))
        d.text((20, 20), f"OCEAN BEACH SUNSET {i+1}", fill=(255, 255, 255), font=small_font)
        save_img(f"nature/sunny_beach_{i+1:02d}.jpg", img, ["beach", "ocean", "sunset"], f"OCEAN BEACH SUNSET {i+1}")

    # Category 2: Forest / plant scenes (8 images)
    for i in range(8):
        w, h = (520, 360) if i % 2 == 0 else (360, 520)
        img = Image.new("RGB", (w, h), (26, 90 + (i * 6) % 50, 34))
        d = ImageDraw.Draw(img)
        for x in range(40, w, 90):
            d.rectangle([x, int(h * 0.3), x + 22, h], fill=(92, 62, 32))
            d.ellipse([x - 28, int(h * 0.1), x + 50, int(h * 0.5)], fill=(46, 165, 62))
        save_img(f"nature/green_forest_plant_{i+1:02d}.jpg", img, ["forest", "plant", "tree", "green"])

    # Category 3: Space / astronomy / nebula (8 images)
    rng = np.random.default_rng(42)
    for i in range(8):
        w, h = (680, 340) if i % 2 == 0 else (400, 400)
        img = Image.new("RGB", (w, h), (8, 10, 28))
        d = ImageDraw.Draw(img)
        for _ in range(110):
            sx, sy = int(rng.integers(0, w)), int(rng.integers(0, h))
            d.point((sx, sy), fill=(255, 255, 255))
        d.ellipse([w // 4, h // 4, int(w * 0.72), int(h * 0.78)], fill=(120 + i * 10, 45, 195))
        name = f"space/nebula_hubble_{i+1:02d}.jpg" if i < 4 else f"space/galaxy_euclid_{i+1:02d}.jpg"
        tags = ["space", "nebula", "stars"] + (["hubble"] if i < 4 else ["galaxy", "euclid"])
        save_img(name, img, tags)

    # Category 4: Off-center subject (tests multi-view regional retrieval) (6 images)
    for i in range(6):
        w, h = (900, 300)  # wide panoramic aspect ratio
        img = Image.new("RGB", (w, h), (225, 228, 234))
        d = ImageDraw.Draw(img)
        # Put a bright red target circle / car-like box on the far left or far right edge
        if i % 2 == 0:
            d.ellipse([25, 60, 205, 240], fill=(215, 35, 35))
            d.text((35, 130), "TARGET", fill=(255, 255, 255), font=small_font)
        else:
            d.ellipse([w - 205, 60, w - 25, 240], fill=(215, 35, 35))
            d.text((w - 195, 130), "TARGET", fill=(255, 255, 255), font=small_font)
        save_img(f"panoramas/wide_red_circle_{i+1:02d}.png", img, ["panorama", "red", "offcenter", "target"], "TARGET")

    # Category 5: Light-mode document / invoice receipts (6 images)
    for i in range(6):
        img = Image.new("RGB", (600, 420), (248, 248, 246))
        d = ImageDraw.Draw(img)
        d.text((40, 40), f"INVOICE RECEIPT #{1000 + i}", fill=(15, 15, 15), font=font)
        d.text((40, 110), "VENDOR: ACME TELESCOPE SUPPLIES", fill=(25, 25, 25), font=small_font)
        d.text((40, 160), f"TOTAL AMOUNT: ${120 + i * 15}.00", fill=(25, 25, 25), font=small_font)
        d.text((40, 210), "STATUS: PAID", fill=(20, 120, 40), font=small_font)
        save_img(
            f"docs/receipt_scan_{i+1:02d}.png",
            img,
            ["receipt", "invoice", "document", "vendor"],
            f"INVOICE RECEIPT #{1000 + i} VENDOR ACME TELESCOPE SUPPLIES TOTAL PAID",
        )

    # Category 6: Dark-mode UI screenshots (6 images)
    for i in range(6):
        img = Image.new("RGB", (640, 380), (18, 22, 32))
        d = ImageDraw.Draw(img)
        d.text((35, 45), f"TERMINAL LOG RUN {i+1}", fill=(235, 240, 248), font=font)
        d.text((35, 115), "MODEL: NEBULA CLASSIFIER", fill=(120, 200, 255), font=small_font)
        d.text((35, 165), "ERROR: INSTRUMENT CALIBRATION", fill=(255, 120, 120), font=small_font)
        save_img(
            f"screenshots/Screenshot_2026-03-{10+i:02d}.png",
            img,
            ["screenshot", "dark", "nebula", "instrument"],
            f"TERMINAL LOG RUN {i+1} MODEL NEBULA CLASSIFIER ERROR INSTRUMENT CALIBRATION",
        )

    # Category 7: Wildlife / birds with descriptive filenames (8 images)
    bird_names = [
        "Green_bee-eater_Merops_orientalis.jpg",
        "European_bee_eater_flying.jpg",
        "Malachite_Kingfisher_perched.jpg",
        "Yellow_Warbler_branch.jpg",
        "Hyacinth_Macaw_blue.jpg",
        "Blue_bird-of-paradise.jpg",
        "Japanese_white-eye_flower.jpg",
        "Scarlet_tanager_red.jpg",
    ]
    bird_colors = [
        (45, 175, 95),
        (220, 175, 35),
        (30, 145, 220),
        (240, 220, 50),
        (25, 80, 215),
        (35, 120, 200),
        (165, 195, 70),
        (210, 40, 40),
    ]
    for i, (bname, bcol) in enumerate(zip(bird_names, bird_colors)):
        img = Image.new("RGB", (480, 360), (195, 218, 190))
        d = ImageDraw.Draw(img)
        d.ellipse([160, 110, 320, 250], fill=bcol)
        d.polygon([(310, 160), (365, 175), (310, 190)], fill=(40, 30, 20))
        tags = ["bird", "wildlife"]
        if "bee" in bname.lower():
            tags.append("bee_eater")
        if "kingfisher" in bname.lower():
            tags.append("kingfisher")
        save_img(f"wildlife/{bname}", img, tags)

    # Category 8: Distractor geometric images (10 images)
    for i in range(10):
        img = Image.new("RGB", (400, 400), (int(80 + i * 15), int(90 + (i * 23) % 100), int(140 - i * 8)))
        d = ImageDraw.Draw(img)
        d.rectangle([80, 80, 320, 320], outline=(240, 240, 240), width=6)
        save_img(f"misc/abstract_box_{i+1:02d}.jpg", img, ["misc", "abstract"])

    def rel_map(predicate, grade: int = 2) -> Dict[str, int]:
        return {m["path"]: grade for m in manifest if predicate(m)}

    queries: List[Dict[str, Any]] = [
        {"query": "sunny beach ocean", "type": "visual", "relevant": rel_map(lambda m: "beach" in m["tags"])},
        {"query": "green forest plant", "type": "visual", "relevant": rel_map(lambda m: "forest" in m["tags"])},
        {"query": "space nebula stars", "type": "visual", "relevant": rel_map(lambda m: "nebula" in m["tags"] and "screenshot" not in m["tags"])},
        {"query": "nebula -screenshot", "type": "negation", "relevant": rel_map(lambda m: "nebula" in m["tags"] and "screenshot" not in m["tags"])},
        {"query": "hubble", "type": "filename", "relevant": rel_map(lambda m: "hubble" in m["tags"])},
        {"query": "bee eater", "type": "filename", "relevant": rel_map(lambda m: "bee_eater" in m["tags"])},
        {"query": "kingfisher", "type": "filename", "relevant": rel_map(lambda m: "kingfisher" in m["tags"])},
        {"query": "invoice receipt vendor acme", "type": "ocr", "relevant": rel_map(lambda m: "receipt" in m["tags"])},
        {"query": "instrument calibration", "type": "ocr_dark", "relevant": rel_map(lambda m: "instrument" in m["tags"])},
        {"query": "red circle target", "type": "regional", "relevant": rel_map(lambda m: "offcenter" in m["tags"])},
    ]

    return paths, manifest, queries


def compute_metrics(ranked_paths: Sequence[str], relevant: Dict[str, int]) -> Dict[str, float]:
    """Compute P@5, P@10, Recall@50, MRR, and nDCG@10."""
    if not relevant:
        return {"p5": 0.0, "p10": 0.0, "r50": 0.0, "mrr": 0.0, "ndcg10": 0.0}

    rel_set = {p for p, g in relevant.items() if g > 0}
    norm_ranked = [str(Path(p).resolve()) for p in ranked_paths]
    norm_rel = {str(Path(p).resolve()): g for p, g in relevant.items()}
    norm_rel_set = {p for p, g in norm_rel.items() if g > 0}

    hits_5 = sum(1 for p in norm_ranked[:5] if p in norm_rel_set)
    hits_10 = sum(1 for p in norm_ranked[:10] if p in norm_rel_set)
    hits_50 = len(set(norm_ranked[:50]) & norm_rel_set)

    mrr = 0.0
    for idx, p in enumerate(norm_ranked, start=1):
        if p in norm_rel_set:
            mrr = 1.0 / idx
            break

    def dcg(gains: List[int]) -> float:
        return sum(((2**g - 1) / math.log2(i + 2)) for i, g in enumerate(gains))

    gains_10 = [norm_rel.get(p, 0) for p in norm_ranked[:10]]
    ideal_10 = sorted(norm_rel.values(), reverse=True)[:10]
    idcg_10 = dcg(ideal_10)
    ndcg10 = dcg(gains_10) / idcg_10 if idcg_10 > 0 else 0.0

    return {
        "p5": hits_5 / 5.0,
        "p10": hits_10 / 10.0,
        "r50": hits_50 / max(1, len(rel_set)),
        "mrr": mrr,
        "ndcg10": ndcg10,
    }


def dir_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    if path.is_file():
        return path.stat().st_size
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


def get_vram_mb() -> Optional[float]:
    try:
        import torch

        if torch.cuda.is_available():
            return round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2)
    except Exception:
        pass
    return None


def run_benchmark_config(
    config_name: str,
    dataset_dir: Path,
    queries: List[Dict[str, Any]],
    work_dir: Path,
    engine_factory,
    search_kwargs: Optional[Dict[str, Any]] = None,
    skip_ocr: bool = True,
) -> Dict[str, Any]:
    """Index dataset and evaluate queries for a single configuration."""
    proc = psutil.Process(os.getpid())
    ram_before_mb = proc.memory_info().rss / (1024 * 1024)

    db_dir = work_dir / f"db_{config_name}"
    if db_dir.exists():
        shutil.rmtree(db_dir)
    db_dir.mkdir(parents=True, exist_ok=True)

    engine = engine_factory(db_dir)
    t_idx_start = time.perf_counter()
    processed, failed = engine.index_directory(str(dataset_dir), skip_ocr=skip_ocr, replace_existing=True)
    idx_elapsed = max(1e-6, time.perf_counter() - t_idx_start)
    throughput = processed / idx_elapsed

    # Warmup query
    _ = engine.search("beach", top_k=5, **(search_kwargs or {}))

    latencies_ms: List[float] = []
    per_query_metrics: List[Dict[str, Any]] = []
    for q in queries:
        t0 = time.perf_counter()
        results = engine.search(q["query"], top_k=50, **(search_kwargs or {}))
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(elapsed_ms)

        ranked_paths = [r["path"] for r in results]
        m = compute_metrics(ranked_paths, q["relevant"])
        per_query_metrics.append({"query": q["query"], "type": q["type"], "latency_ms": round(elapsed_ms, 2), **m})

    ram_after_mb = proc.memory_info().rss / (1024 * 1024)
    db_size_mb = dir_size_bytes(db_dir) / (1024 * 1024)

    def avg(key: str) -> float:
        return round(float(np.mean([row[key] for row in per_query_metrics])), 4)

    return {
        "config": config_name,
        "indexed_count": processed,
        "failed_count": failed,
        "index_time_s": round(idx_elapsed, 3),
        "throughput_img_per_s": round(throughput, 2),
        "p5": avg("p5"),
        "p10": avg("p10"),
        "r50": avg("r50"),
        "mrr": avg("mrr"),
        "ndcg10": avg("ndcg10"),
        "latency_p50_ms": round(float(np.percentile(latencies_ms, 50)), 2),
        "latency_p95_ms": round(float(np.percentile(latencies_ms, 95)), 2),
        "ram_before_mb": round(ram_before_mb, 1),
        "ram_after_mb": round(ram_after_mb, 1),
        "vram_mb": get_vram_mb(),
        "db_size_mb": round(db_size_mb, 3),
        "queries": per_query_metrics,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Image Search Tool configurations.")
    parser.add_argument(
        "--mode",
        choices=["baseline", "suite"],
        default="baseline",
        help="baseline: run current single-config baseline; suite: run Phase 7 comparison matrix.",
    )
    parser.add_argument(
        "--output",
        default="",
        help="Optional output JSON path.",
    )
    parser.add_argument(
        "--skip-ocr",
        action="store_true",
        default=True,
        help="Skip Tesseract OCR during benchmark indexing (default: True for fast reproducible runs).",
    )
    parser.add_argument(
        "--with-ocr",
        action="store_true",
        help="Run Tesseract OCR during benchmark indexing.",
    )
    args = parser.parse_args()
    skip_ocr = not args.with_ocr

    out_dir = ROOT_DIR / "benchmarks" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    work_root = Path(tempfile.mkdtemp(prefix="imgsearch_bench_"))

    try:
        dataset_dir = work_root / "dataset"
        paths, _, queries = build_benchmark_dataset(dataset_dir)
        print(f"Built benchmark dataset: {len(paths)} images, {len(queries)} queries (skip_ocr={skip_ocr})")

        from search_engine import ImageSearchEngine

        if args.mode == "baseline":
            result = run_benchmark_config(
                config_name="clip_vit_b32_baseline",
                dataset_dir=dataset_dir,
                queries=queries,
                work_dir=work_root,
                engine_factory=lambda db: ImageSearchEngine(model_name="clip-ViT-B-32", db_path=str(db)),
                skip_ocr=skip_ocr,
            )
            payload = {"mode": "baseline", "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"), "results": [result]}
            out_path = Path(args.output) if args.output else (out_dir / "baseline.json")
            out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            print(json.dumps({k: v for k, v in result.items() if k != "queries"}, indent=2))
            print(f"Saved baseline to {out_path}")
        else:
            results: List[Dict[str, Any]] = []
            # 1. Single-view vector-only
            results.append(
                run_benchmark_config(
                    config_name="clip_1view_vector_only",
                    dataset_dir=dataset_dir,
                    queries=queries,
                    work_dir=work_root,
                    engine_factory=lambda db: ImageSearchEngine(
                        model_name="clip-ViT-B-32",
                        db_path=str(db),
                        registry_path=str(db / "media_index.db"),
                        num_views=1,
                        view_aggregation="max",
                    ),
                    search_kwargs={"retrieval_mode": "vector"},
                    skip_ocr=skip_ocr,
                )
            )
            # 2. Multi-view (2 views) vector-only (max)
            results.append(
                run_benchmark_config(
                    config_name="clip_2view_max_vector",
                    dataset_dir=dataset_dir,
                    queries=queries,
                    work_dir=work_root,
                    engine_factory=lambda db: ImageSearchEngine(
                        model_name="clip-ViT-B-32",
                        db_path=str(db),
                        registry_path=str(db / "media_index.db"),
                        num_views=2,
                        view_aggregation="max",
                    ),
                    search_kwargs={"retrieval_mode": "vector"},
                    skip_ocr=skip_ocr,
                )
            )
            # 3. Multi-view (4 views) max vs weighted hybrid RRF
            for views, agg, mode, rerank in (
                (2, "max", "rrf", False),
                (2, "weighted", "rrf", False),
                (4, "max", "rrf", False),
                (2, "max", "weighted", False),
                (2, "max", "rrf", True),
            ):
                cname = f"clip_{views}view_{agg}_{mode}{'_rerank' if rerank else ''}"
                results.append(
                    run_benchmark_config(
                        config_name=cname,
                        dataset_dir=dataset_dir,
                        queries=queries,
                        work_dir=work_root,
                        engine_factory=lambda db, v=views, a=agg: ImageSearchEngine(
                            model_name="clip-ViT-B-32",
                            db_path=str(db),
                            registry_path=str(db / "media_index.db"),
                            num_views=v,
                            view_aggregation=a,
                        ),
                        search_kwargs={"retrieval_mode": mode, "rerank": rerank},
                        skip_ocr=skip_ocr,
                    )
                )

            payload = {
                "mode": "suite",
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "results": results,
                "experimental_models": {
                    "google/siglip2-so400m-patch14-384": "Not executed in offline CPU sandbox (model not cached locally). Set IMAGE_SEARCH_MODEL=google/siglip2-so400m-patch14-384 when online.",
                    "embeddinggemma-2": "Evaluated separately (text-focused embedding model; do not mix with visual CLIP/SigLIP collections).",
                },
            }
            out_path = Path(args.output) if args.output else (out_dir / "comparison.json")
            out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            print(f"Saved comparison suite to {out_path}")
            for r in results:
                print(
                    f"{r['config']:28s} | P@5={r['p5']:.3f} P@10={r['p10']:.3f} R@50={r['r50']:.3f} "
                    f"MRR={r['mrr']:.3f} nDCG@10={r['ndcg10']:.3f} | p50={r['latency_p50_ms']}ms "
                    f"p95={r['latency_p95_ms']}ms | {r['throughput_img_per_s']} img/s | DB={r['db_size_mb']}MB"
                )
    finally:
        shutil.rmtree(work_root, ignore_errors=True)


if __name__ == "__main__":
    main()
