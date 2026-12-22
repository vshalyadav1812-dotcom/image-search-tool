import threading
import time
from pathlib import Path

import chromadb
from fastapi.testclient import TestClient
import numpy as np
from PIL import Image
import pytest

import main
from media_store import MediaStore, compute_content_hash, stable_media_id
from model_registry import (
    EmbeddingModelSpec,
    IncompatibleModelError,
    create_backend,
    get_model_spec,
    list_supported_models,
    validate_collection_compatibility,
)
from pipeline import PipelineProgress, PreparedItem, choose_batch_size, run_prefetched_pipeline
from search_engine import ImageSearchEngine


def _make_fake_upgraded_engine(tmp_path: Path, name: str, encode_fn, num_views: int = 2, agg: str = "max"):
    class FakeBackend:
        def __init__(self, spec):
            self.spec = spec

        @property
        def dimension(self):
            return self.spec.dimension

        def encode_texts(self, texts):
            return encode_fn(texts)

        def encode_images(self, images):
            return encode_fn(images)

    spec = EmbeddingModelSpec(
        model_id="fake-clip-3d",
        backend="fake",
        revision="v1",
        preprocessing_version="2",
        dimension=3,
    )
    engine = object.__new__(ImageSearchEngine)
    engine.backend = FakeBackend(spec)
    engine.spec = spec
    engine.model_name = spec.model_id
    engine.model = None
    engine.num_views = num_views
    engine.view_aggregation = agg
    engine.retrieval_mode = "rrf"
    engine.rrf_k = 60
    engine.default_rerank = False
    engine.db_path = str(tmp_path / f"chroma_{name}")
    engine.chroma_client = chromadb.PersistentClient(path=engine.db_path)
    engine.collection_name = spec.collection_name
    engine.collection = engine.chroma_client.get_or_create_collection(
        name=spec.collection_name,
        metadata=spec.to_metadata(),
    )
    engine.store = MediaStore(str(tmp_path / f"registry_{name}.db"))
    engine.ocr_service = type(
        "FakeOCR",
        (),
        {"calls": 0, "extract_text": lambda self, p: (setattr(self, "calls", self.calls + 1) or f"OCR text for {Path(p).stem}")},
    )()
    engine.indexing_count = 0
    engine.indexing_total = 0
    engine.indexing_failed = 0
    engine.indexing_skipped = 0
    engine.indexing_deleted = 0
    engine.last_throughput = 0.0
    engine.last_cancelled = False
    engine._cancel_event = threading.Event()
    return engine


def test_model_registry_separate_collections_and_compatibility():
    clip_spec = get_model_spec("clip-ViT-B-32")
    siglip_spec = get_model_spec("google/siglip2-so400m-patch14-384")
    assert clip_spec.dimension == 512
    assert siglip_spec.dimension == 1152
    assert clip_spec.collection_name != siglip_spec.collection_name

    # Compatible metadata passes
    validate_collection_compatibility(clip_spec.to_metadata(), clip_spec)

    # Incompatible model, dimension, or preprocessing version raises
    with pytest.raises(IncompatibleModelError):
        validate_collection_compatibility(siglip_spec.to_metadata(), clip_spec)

    bad_preproc = {**clip_spec.to_metadata(), "preprocessing_version": "99"}
    with pytest.raises(IncompatibleModelError):
        validate_collection_compatibility(bad_preproc, clip_spec)

    # EmbeddingGemma 2 is kept separate from visual backends
    with pytest.raises(IncompatibleModelError):
        create_backend("google/embeddinggemma-2")

    ids = {m["model_id"] for m in list_supported_models()}
    assert "clip-ViT-B-32" in ids
    assert "google/siglip2-so400m-patch14-384" in ids


def test_media_store_fts5_ocr_cache_and_consistency(tmp_path):
    store = MediaStore(str(tmp_path / "media.db"))
    p1 = str((tmp_path / "Green_bee-eater.jpg").resolve())
    p2 = str((tmp_path / "Screenshot_01.png").resolve())
    m1, m2 = stable_media_id(p1), stable_media_id(p2)

    store.set_ocr_cache("hash1", "beautiful green bird perched")
    assert store.get_ocr_cache("hash1") == "beautiful green bird perched"

    store.upsert_media(
        media_id=m1,
        canonical_path=p1,
        file_size=100,
        mtime_ns=1,
        content_hash="hash1",
        width=640,
        height=480,
        aspect_ratio=1.333,
        year="2025",
        model_id="clip-ViT-B-32",
        model_revision="v1",
        preprocessing_version="2",
        embedding_dim=512,
        view_count=2,
        ocr_text="beautiful green bird perched",
        ocr_status="done",
    )
    store.upsert_media(
        media_id=m2,
        canonical_path=p2,
        file_size=200,
        mtime_ns=2,
        content_hash="hash2",
        width=800,
        height=600,
        aspect_ratio=1.333,
        year="2026",
        model_id="clip-ViT-B-32",
        model_revision="v1",
        preprocessing_version="2",
        embedding_dim=512,
        view_count=2,
        ocr_text="bee eater terminal screenshot",
        ocr_status="done",
    )

    hits = store.search_fts(["bee", "eater"], neg_tokens=["screenshot"])
    assert [h["media_id"] for h in hits] == [m1]

    # Year filter
    year_hits = store.search_fts(["bee"], year_filter="2026")
    assert [h["media_id"] for h in year_hits] == [m2]

    # Consistency check detects orphaned vector media ID
    clean = store.check_consistency({m1, m2})
    assert clean["is_consistent"] is True
    drift = store.check_consistency({m1, "orphan_id"})
    assert drift["is_consistent"] is False
    assert drift["missing_in_vectors"] == 1
    assert drift["orphaned_in_vectors"] == 1
    store.close()


def test_incremental_indexing_skips_unchanged_reuses_ocr_and_prunes_deleted(tmp_path):
    photos = tmp_path / "photos"
    photos.mkdir()
    img_a = photos / "nebula_hubble.png"
    img_b = photos / "solar_flare.png"
    Image.new("RGB", (120, 80), (10, 20, 120)).save(img_a)
    Image.new("RGB", (100, 100), (200, 80, 20)).save(img_b)

    def encode_fn(items):
        return np.tile(np.array([1.0, 0.0, 0.0], dtype=np.float32), (len(items), 1))

    engine = _make_fake_upgraded_engine(tmp_path, "inc", encode_fn, num_views=2)

    # Initial index: 2 images -> 4 view vectors (2 views per image)
    processed, failed = engine.index_directory(str(photos), skip_ocr=False)
    assert processed == 2 and failed == 0
    assert engine.collection.count() == 4
    assert engine.store.count() == 2
    ocr_calls_after_first = engine.ocr_service.calls
    assert ocr_calls_after_first == 2

    # Second run with no changes: skips both images
    processed, failed = engine.index_directory(str(photos), skip_ocr=False)
    assert processed == 0 and failed == 0
    assert engine.indexing_skipped == 2
    assert engine.ocr_service.calls == ocr_calls_after_first

    # Delete img_b and copy img_a to img_c (same content hash -> OCR cache hit!)
    img_c = photos / "nebula_copy.png"
    img_c.write_bytes(img_a.read_bytes())
    img_b.unlink()
    processed, failed = engine.index_directory(str(photos), skip_ocr=False)
    assert processed == 1 and failed == 0
    assert engine.indexing_deleted == 1
    assert engine.store.count() == 2
    assert engine.collection.count() == 4
    # OCR was cached by content_hash so img_c did not invoke Tesseract again
    assert engine.ocr_service.calls == ocr_calls_after_first

    # Consistency check is clean
    assert engine.check_consistency()["is_consistent"] is True
    engine.store.close()


def test_multiview_deduplication_and_rrf_hybrid_search(tmp_path):
    photos = tmp_path / "gallery"
    photos.mkdir()
    img_bird = photos / "Green_bee-eater.png"
    img_shot = photos / "Screenshot_bee_eater.png"
    Image.new("RGB", (240, 120), (40, 180, 60)).save(img_bird)
    Image.new("RGB", (240, 120), (20, 20, 30)).save(img_shot)

    def encode_fn(items):
        out = []
        for item in items:
            if isinstance(item, str):
                out.append([1.0, 0.0, 0.0])
            else:
                out.append([0.85, 0.526, 0.0])
        return np.asarray(out, dtype=np.float32)

    engine = _make_fake_upgraded_engine(tmp_path, "rrf", encode_fn, num_views=2, agg="max")
    engine.index_directory(str(photos), skip_ocr=True)

    # Deduplicated: only 1 result per image even though 2 views are stored each
    res_all = engine.search("bee eater", top_k=10, retrieval_mode="rrf")
    assert len(res_all) == 2
    assert len({r["path"] for r in res_all}) == 2
    assert "score_details" in res_all[0]
    assert res_all[0]["score_details"]["fusion_mode"] == "rrf"

    # Negative filter excludes Screenshot via FTS5
    res_neg = engine.search("bee eater -screenshot", top_k=10, retrieval_mode="rrf")
    assert [Path(r["path"]).name for r in res_neg] == ["Green_bee-eater.png"]

    # Rerank mode works cleanly
    res_rerank = engine.search("bee eater", top_k=10, retrieval_mode="rrf", rerank=True)
    assert len(res_rerank) == 2
    engine.store.close()


def test_pipeline_handles_corrupt_file_and_cancellation(tmp_path):
    good = tmp_path / "good.png"
    bad = tmp_path / "corrupt.png"
    Image.new("RGB", (40, 40), (90, 90, 90)).save(good)
    bad.write_bytes(b"not an image")

    assert choose_batch_size(view_count=2, has_cuda=False) >= 2

    import pipeline as pipeline_mod
    orig_psutil = pipeline_mod.psutil
    try:
        pipeline_mod.psutil = None
        assert choose_batch_size(view_count=2, has_cuda=False) == 16
    finally:
        pipeline_mod.psutil = orig_psutil

    def prepare_fn(path: str) -> PreparedItem:
        with Image.open(path) as im:
            im.load()
            w, h = im.size
        return PreparedItem(
            canonical_path=path,
            media_id=stable_media_id(path),
            file_size=10,
            mtime_ns=1,
            content_hash=compute_content_hash(path),
            width=w,
            height=h,
            aspect_ratio=1.0,
            year="",
            views=[("global", 1.0, Image.new("RGB", (8, 8)))],
        )

    stored = []
    progress = PipelineProgress(total=2, started_at=time.perf_counter())
    run_prefetched_pipeline(
        [str(good), str(bad)],
        batch_size=2,
        queue_size=2,
        decode_workers=2,
        ocr_workers=1,
        skip_ocr=True,
        prepare_fn=prepare_fn,
        ocr_fn=lambda p, h: ("", "skipped"),
        embed_and_store_fn=lambda items, wait_ocr: (wait_ocr(), stored.extend(items)),
        cancel_event=threading.Event(),
        progress=progress,
    )
    assert progress.processed == 1
    assert progress.failed == 1
    assert len(stored) == 1

    # Cancellation stops processing promptly
    cancel_evt = threading.Event()
    cancel_evt.set()
    prog_cancel = PipelineProgress(total=1, started_at=time.perf_counter())
    run_prefetched_pipeline(
        [str(good)],
        batch_size=1,
        queue_size=1,
        decode_workers=1,
        ocr_workers=1,
        skip_ocr=True,
        prepare_fn=prepare_fn,
        ocr_fn=lambda p, h: ("", "skipped"),
        embed_and_store_fn=lambda items, wait_ocr: None,
        cancel_event=cancel_evt,
        progress=prog_cancel,
    )
    assert prog_cancel.cancelled is True


def test_new_api_endpoints_require_key_and_respond(monkeypatch):
    monkeypatch.setenv("IMAGE_SEARCH_API_KEY", "test-secret-key")
    client = TestClient(main.app)

    assert client.get("/models").status_code == 401
    assert client.post("/index/cancel").status_code == 401
    assert client.get("/registry/check").status_code == 401

    models_resp = client.get("/models", headers={"X-API-Key": "test-secret-key"})
    assert models_resp.status_code == 200
    assert any(m["model_id"] == "clip-ViT-B-32" for m in models_resp.json()["models"])

    cancel_resp = client.post("/index/cancel", headers={"X-API-Key": "test-secret-key"})
    assert cancel_resp.status_code == 200
    assert cancel_resp.json()["cancelled"] is False
