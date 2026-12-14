import chromadb
import numpy as np
from PIL import Image

from ocr_service import OCRService
from search_engine import ImageSearchEngine, _parse_query, _tokenize


def _make_fake_engine(collection_name: str, encode_fn) -> ImageSearchEngine:
    class FakeModel:
        def encode(self, items, normalize_embeddings=True):
            return encode_fn(items)

    engine = object.__new__(ImageSearchEngine)
    engine.model_name = "fake-clip"
    engine.model = FakeModel()
    engine.chroma_client = chromadb.EphemeralClient()
    engine.collection = engine.chroma_client.create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )
    engine.ocr_service = OCRService()
    engine.indexing_count = 0
    engine.indexing_total = 0
    engine.indexing_failed = 0
    return engine


def test_parse_query_handles_camel_case_and_exclusions():
    phrase, pos_tokens, neg_tokens = _parse_query("GreenBeeEater -screenshot -ui")
    assert phrase == "GreenBeeEater"
    assert pos_tokens == ["green", "bee", "eater"]
    assert neg_tokens == ["screenshot", "ui"]
    assert _tokenize("etacarinae_hubble_900") == ["etacarinae", "hubble", "900"]


def test_prompt_ensembling_and_multiview_produce_unit_vectors():
    seen_prompts = []

    def encode_fn(items):
        if items and isinstance(items[0], str):
            seen_prompts.extend(items)
            return np.tile(np.array([1.0, 2.0, 0.0], dtype=np.float32), (len(items), 1))
        return np.tile(np.array([0.0, 1.0, 1.0], dtype=np.float32), (len(items), 1))

    engine = _make_fake_engine("unit_vec_test", encode_fn)
    q_vec, pos_phrase, pos_tokens, neg_tokens = engine._encode_text_query("nebula")
    assert pos_phrase == "nebula"
    assert pos_tokens == ["nebula"]
    assert neg_tokens == []
    assert len(seen_prompts) >= 5
    assert any("a photo of nebula" in p for p in seen_prompts)
    assert np.isclose(np.linalg.norm(q_vec), 1.0, atol=1e-5)

    wide = Image.new("RGB", (400, 100), color="navy")
    views_wide, _ = engine._build_image_views(wide, include_flip=False)
    assert len(views_wide) == 4  # global padded + center + left + right

    square = Image.new("RGB", (200, 200), color="navy")
    views_sq_flip, _ = engine._build_image_views(square, include_flip=True)
    assert len(views_sq_flip) == 3  # global padded + center + mirrored flip

    img_vecs = engine._encode_images_multiview([wide, square])
    assert img_vecs.shape == (2, 3)
    assert np.allclose(np.linalg.norm(img_vecs, axis=1), 1.0, atol=1e-5)


def test_hybrid_search_injects_and_promotes_filename_and_ocr_matches():
    def encode_fn(items):
        # Return fixed vector along axis 0 for text queries
        return np.tile(np.array([1.0, 0.0, 0.0], dtype=np.float32), (len(items), 1))

    engine = _make_fake_engine("hybrid_rank_test", encode_fn)
    engine.collection.add(
        ids=["p1", "p2", "p3"],
        embeddings=[
            [0.88, 0.475, 0.0],  # higher pure-CLIP score, no lexical match
            [0.80, 0.60, 0.0],   # lower CLIP score, exact phrase filename match across '-'
            [0.78, 0.62, 0.0],   # lower CLIP score, OCR match + excluded term
        ],
        metadatas=[
            {"path": r"D:\Photos\random_sky.jpg", "ocr_text": "", "year": ""},
            {"path": r"D:\Photos\Green_bee-eater_photo.jpg", "ocr_text": "", "year": ""},
            {"path": r"D:\Photos\Screenshot_01.png", "ocr_text": "bee eater bird", "year": ""},
        ],
    )

    results = engine.search("bee eater -screenshot", top_k=3)
    assert [r["path"] for r in results] == [
        r"D:\Photos\Green_bee-eater_photo.jpg",
        r"D:\Photos\random_sky.jpg",
        r"D:\Photos\Screenshot_01.png",
    ]
    assert "Filename" in results[0]["match_reasons"]


def test_reverse_image_search_prefers_matching_aspect_ratio():
    def encode_fn(items):
        return np.tile(np.array([1.0, 0.0, 0.0], dtype=np.float32), (len(items), 1))

    engine = _make_fake_engine("aspect_test", encode_fn)
    engine.collection.add(
        ids=["portrait", "landscape"],
        embeddings=[
            [0.90, 0.4359, 0.0],
            [0.90, 0.4359, 0.0],
        ],
        metadatas=[
            {"path": r"D:\Photos\tall.jpg", "ocr_text": "", "year": "", "aspect_ratio": 0.5},
            {"path": r"D:\Photos\wide.jpg", "ocr_text": "", "year": "", "aspect_ratio": 2.0},
        ],
    )

    query_wide = Image.new("RGB", (400, 200), color="teal")
    results = engine.search_by_image(query_wide, top_k=2)
    assert results[0]["path"] == r"D:\Photos\wide.jpg"
    assert results[0]["score"] > results[1]["score"]


def test_ocr_preprocess_inverts_dark_backgrounds():
    dark_img = Image.new("RGB", (300, 120), color=(15, 20, 30))
    processed = OCRService()._preprocess_for_ocr(dark_img)
    arr = np.array(processed)
    # Dark background should be inverted to light (> 180 median) for Tesseract
    assert float(np.median(arr)) > 180.0
