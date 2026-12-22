import threading
from pathlib import Path

import chromadb
from fastapi.testclient import TestClient
import numpy as np
from PIL import Image
import pytest

import main
import media_store
from media_store import MediaStore, stable_media_id
from model_registry import EmbeddingModelSpec, LEGACY_COLLECTION_NAME
from search_engine import ImageSearchEngine


def _make_engine(tmp_path: Path, name: str, num_views: int = 2) -> ImageSearchEngine:
    class FakeBackend:
        def __init__(self, spec):
            self.spec = spec

        @property
        def dimension(self):
            return self.spec.dimension

        def encode_texts(self, texts):
            return np.tile(np.array([1.0, 0.0, 0.0], dtype=np.float32), (len(texts), 1))

        def encode_images(self, images):
            return np.tile(np.array([0.9, 0.435, 0.0], dtype=np.float32), (len(images), 1))

    spec = EmbeddingModelSpec(
        model_id="fake-phase8-3d",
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
    engine.view_aggregation = "max"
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
    engine.store = MediaStore(str(tmp_path / f"reg_{name}.db"))
    engine.ocr_service = type(
        "FakeOCR", (), {"extract_text": lambda self, p: f"ocr {Path(p).stem}"}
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


@pytest.fixture()
def client(monkeypatch):
    monkeypatch.setenv("IMAGE_SEARCH_API_KEY", "test-secret-key")
    monkeypatch.setattr(main, "is_indexing", False)
    monkeypatch.setattr(main, "is_clearing", False)
    monkeypatch.setattr(main, "indexing_error", "")
    monkeypatch.setattr(main, "last_index_summary", "")
    return TestClient(main.app)


def test_normalize_user_path_does_not_expand_env_vars(client, monkeypatch):
    secret = "SUPER_SECRET_TOKEN_XYZ_987"
    monkeypatch.setenv("MY_SECRET_ENV_VAR", secret)

    assert main.normalize_user_path("%MY_SECRET_ENV_VAR%") == "%MY_SECRET_ENV_VAR%"
    assert main.normalize_user_path("$MY_SECRET_ENV_VAR") == "$MY_SECRET_ENV_VAR"

    for payload in ("%MY_SECRET_ENV_VAR%", "$MY_SECRET_ENV_VAR"):
        resp = client.post(
            "/index",
            headers={"X-API-Key": "test-secret-key"},
            json={"directory": payload},
        )
        assert resp.status_code == 400
        assert secret not in resp.text


def test_windows_traversal_and_symlink_outside_allowed_root_rejected(client, tmp_path, monkeypatch):
    allowed = tmp_path / "allowed"
    outside = tmp_path / "outside"
    allowed.mkdir()
    outside.mkdir()
    secret_img = outside / "secret.png"
    Image.new("RGB", (8, 8), "red").save(secret_img)

    monkeypatch.setenv("IMAGE_SEARCH_ALLOWED_ROOTS", str(allowed))
    traversal = str(allowed / ".." / "outside")
    resp = client.post(
        "/index",
        headers={"X-API-Key": "test-secret-key"},
        json={"directory": traversal},
    )
    assert resp.status_code == 403
    assert str(outside) not in resp.text

    # Also test symlink escaping allowed root if permitted by OS
    link_path = allowed / "escape_link.png"
    try:
        link_path.symlink_to(secret_img)
    except OSError:
        pytest.skip("OS does not permit creating symlinks without elevated privilege")

    resp_img = client.get(
        f"/image?path={link_path}",
        headers={"X-API-Key": "test-secret-key"},
    )
    assert resp_img.status_code == 403


def test_get_image_includes_nosniff_and_rejects_missing_index_entry(client, tmp_path, monkeypatch):
    allowed = tmp_path / "pics"
    allowed.mkdir()
    indexed_img = allowed / "indexed.png"
    unindexed_img = allowed / "unindexed.png"
    Image.new("RGB", (8, 8), "blue").save(indexed_img)
    Image.new("RGB", (8, 8), "green").save(unindexed_img)

    engine = _make_engine(tmp_path, "serve")
    engine.index_directory(str(allowed), skip_ocr=True)
    # Remove unindexed_img from registry/vectors after adding it to disk only
    engine.store.delete_media([stable_media_id(str(unindexed_img))])
    monkeypatch.setenv("IMAGE_SEARCH_ALLOWED_ROOTS", str(allowed))
    monkeypatch.setattr(main, "_engine", engine)

    ok_resp = client.get(f"/image?path={indexed_img}", headers={"X-API-Key": "test-secret-key"})
    assert ok_resp.status_code == 200
    assert ok_resp.headers.get("x-content-type-options") == "nosniff"

    miss_resp = client.get(f"/image?path={unindexed_img}", headers={"X-API-Key": "test-secret-key"})
    assert miss_resp.status_code == 404
    engine.store.close()


def test_concurrent_clear_and_index_returns_409_and_cancel_not_lost(client, tmp_path, monkeypatch):
    allowed = tmp_path / "work"
    allowed.mkdir()
    monkeypatch.setenv("IMAGE_SEARCH_ALLOWED_ROOTS", str(allowed))

    engine = _make_engine(tmp_path, "conc")
    monkeypatch.setattr(main, "_engine", engine)

    # When is_indexing is True, /clear returns 409
    monkeypatch.setattr(main, "is_indexing", True)
    assert client.post("/clear", headers={"X-API-Key": "test-secret-key"}).status_code == 409
    assert client.post("/registry/repair", headers={"X-API-Key": "test-secret-key"}).status_code == 409

    # When is_clearing is True, /index returns 409
    monkeypatch.setattr(main, "is_indexing", False)
    monkeypatch.setattr(main, "is_clearing", True)
    assert (
        client.post(
            "/index",
            headers={"X-API-Key": "test-secret-key"},
            json={"directory": str(allowed)},
        ).status_code
        == 409
    )

    # Verify reset_cancel=False preserves a pre-set cancellation event
    engine.cancel_indexing()
    img = allowed / "a.png"
    Image.new("RGB", (16, 16), "black").save(img)
    processed, _ = engine.index_directory(str(allowed), skip_ocr=True, reset_cancel=False)
    assert engine.last_cancelled is True
    assert processed == 0
    engine.store.close()


def test_status_does_not_leak_internal_exception_paths(client, monkeypatch):
    class BoomEngine:
        def index_directory(self, *args, **kwargs):
            raise RuntimeError(r"Secret path C:\Users\Private\db.sqlite failed")

    monkeypatch.setattr(main, "_engine", BoomEngine())
    main.background_index_task(r"C:\Users\Private", True, False)
    resp = client.get("/status", headers={"X-API-Key": "test-secret-key"})
    assert resp.status_code == 200
    body = resp.json()
    assert r"C:\Users\Private" not in body["last_error"]
    assert "Check server logs" in body["last_error"]


def test_stable_media_id_preserves_case_on_posix(monkeypatch):
    # Monkeypatch normcase to POSIX identity behavior without altering os.name (Windows pathlib)
    monkeypatch.setattr(media_store.os.path, "normcase", lambda p: p)
    id_upper = stable_media_id(r"C:\Temp\Photo.JPG")
    id_lower = stable_media_id(r"C:\Temp\photo.jpg")
    assert id_upper != id_lower


def test_repair_consistency_cleans_orphaned_vectors_and_fts_rows(tmp_path):
    photos = tmp_path / "repair_pics"
    photos.mkdir()
    img = photos / "valid.png"
    Image.new("RGB", (20, 20), "navy").save(img)

    engine = _make_engine(tmp_path, "repair")
    engine.index_directory(str(photos), skip_ocr=True)

    # Inject orphaned vector and orphaned FTS row
    engine.collection.add(
        ids=["orphan_vec::global"],
        embeddings=[[1.0, 0.0, 0.0]],
        metadatas=[{"media_id": "orphan_vec", "path": "x.png", "view_type": "global", "view_weight": 1.0}],
    )
    engine.store._conn.execute(
        "INSERT INTO media_fts (media_id, filename, folder_path, ocr_text) VALUES (?, ?, ?, ?)",
        ("orphan_fts", "ghost", "folder", "text"),
    )
    engine.store._conn.commit()

    before = engine.check_consistency()
    assert before["is_consistent"] is False
    assert before["orphaned_in_vectors"] == 1
    assert before["orphaned_in_fts"] == 1

    repaired = engine.repair_consistency()
    assert repaired["removed_orphaned_vectors"] == 1
    assert repaired["removed_orphaned_fts"] == 1
    assert repaired["post_check"]["is_consistent"] is True
    engine.store.close()


def test_legacy_collection_untouched_during_new_collection_index(tmp_path):
    photos = tmp_path / "legacy_test"
    photos.mkdir()
    img = photos / "new_item.png"
    Image.new("RGB", (20, 20), "orange").save(img)

    engine = _make_engine(tmp_path, "legacy")
    legacy = engine.chroma_client.create_collection(name=LEGACY_COLLECTION_NAME)
    legacy.add(
        ids=["old_1"],
        embeddings=[[0.5, 0.5, 0.0]],
        metadatas=[{"path": r"D:\OLD\old.jpg", "ocr_text": "", "year": ""}],
    )

    engine.index_directory(str(photos), skip_ocr=True, replace_existing=True)
    # Legacy collection must remain completely untouched
    assert engine.chroma_client.get_collection(LEGACY_COLLECTION_NAME).count() == 1
    engine.store.close()


def test_incremental_rename_modify_move_and_interrupted_restart(tmp_path):
    root = tmp_path / "inc_root"
    sub = root / "moved_sub"
    root.mkdir()
    sub.mkdir()

    img = root / "original.png"
    Image.new("RGB", (32, 32), "blue").save(img)
    engine = _make_engine(tmp_path, "inc_edge")

    # Initial index
    p1, f1 = engine.index_directory(str(root), skip_ocr=False)
    assert p1 == 1 and f1 == 0
    assert engine.store.count() == 1

    # Modify image contents in place -> re-embeds
    Image.new("RGB", (48, 32), "red").save(img)
    p2, _ = engine.index_directory(str(root), skip_ocr=False)
    assert p2 == 1
    assert engine.store.count() == 1

    # Rename file -> old ID pruned, new ID indexed
    renamed = root / "renamed.png"
    img.rename(renamed)
    p3, _ = engine.index_directory(str(root), skip_ocr=False)
    assert p3 == 1
    assert engine.indexing_deleted == 1
    assert engine.store.count() == 1

    # Move into subfolder -> old ID pruned, new ID indexed
    moved = sub / "renamed.png"
    renamed.rename(moved)
    p4, _ = engine.index_directory(str(root), skip_ocr=False)
    assert p4 == 1
    assert engine.indexing_deleted == 1
    assert engine.store.count() == 1

    # Simulate an interrupted run left in 'running' status, then restart
    engine.store.start_run(str(root), engine.spec.model_id)
    assert len(engine.check_consistency()["interrupted_runs"]) == 1
    engine.repair_consistency()
    assert len(engine.check_consistency()["interrupted_runs"]) == 0
    assert engine.check_consistency()["is_consistent"] is True
    engine.store.close()
