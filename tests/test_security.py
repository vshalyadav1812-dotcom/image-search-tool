from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import main


@pytest.fixture()
def client(monkeypatch):
    monkeypatch.setenv("IMAGE_SEARCH_API_KEY", "test-secret-key")
    monkeypatch.setenv("IMAGE_SEARCH_ALLOWED_ROOTS", str(Path.home()))
    return TestClient(main.app)


def test_api_requires_key(client):
    assert client.get("/status").status_code == 401


def test_api_rejects_wrong_key(client):
    assert client.get("/status", headers={"X-API-Key": "wrong"}).status_code == 401


def test_api_accepts_configured_key(client):
    response = client.get("/status", headers={"X-API-Key": "test-secret-key"})
    assert response.status_code == 200
    assert "image_count" in response.json()


def test_missing_server_key_fails_closed(client, monkeypatch):
    monkeypatch.delenv("IMAGE_SEARCH_API_KEY")
    response = client.get("/status", headers={"X-API-Key": "test-secret-key"})
    assert response.status_code == 503


def test_search_rejects_excessive_top_k(client):
    response = client.get(
        "/search?query=tree&top_k=1000",
        headers={"X-API-Key": "test-secret-key"},
    )
    assert response.status_code == 422


def test_index_path_outside_allowed_roots_is_rejected(client, tmp_path, monkeypatch):
    outside = tmp_path / "outside"
    outside.mkdir()
    allowed = Path.home() / "image-search-test-allowed"
    monkeypatch.setenv("IMAGE_SEARCH_ALLOWED_ROOTS", str(allowed))
    response = client.post(
        "/index",
        headers={"X-API-Key": "test-secret-key"},
        json={"directory": str(outside)},
    )
    assert response.status_code == 403


def test_image_outside_allowed_roots_is_rejected(client, tmp_path, monkeypatch):
    outside_dir = tmp_path / "outside"
    outside_dir.mkdir()
    img_file = outside_dir / "sample.png"
    img_file.write_bytes(b"fake-png")

    allowed = Path.home() / "image-search-test-allowed"
    monkeypatch.setenv("IMAGE_SEARCH_ALLOWED_ROOTS", str(allowed))
    response = client.get(
        f"/image?path={img_file}",
        headers={"X-API-Key": "test-secret-key"},
    )
    assert response.status_code == 403
    assert "IMAGE_SEARCH_ALLOWED_ROOTS" in response.json()["detail"]


def test_image_served_when_inside_allowed_root_and_indexed(client, tmp_path, monkeypatch):
    from PIL import Image

    img_dir = tmp_path / "photos"
    img_dir.mkdir()
    img_file = img_dir / "sample.png"
    Image.new("RGB", (8, 8), color="blue").save(img_file)

    monkeypatch.setenv("IMAGE_SEARCH_ALLOWED_ROOTS", str(img_dir))

    class FakeCollection:
        def get(self, where=None, include=None):
            if where is not None:
                # Simulate exact-match miss (e.g., casing/symlink difference)
                return {"metadatas": []}
            return {"metadatas": [{"path": str(img_file)}]}

    class FakeEngine:
        collection = FakeCollection()

    monkeypatch.setattr(main, "_engine", FakeEngine())
    response = client.get(
        f"/image?path={img_file}",
        headers={"X-API-Key": "test-secret-key"},
    )
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("image/")


def test_status_reads_persisted_count_without_engine(client, monkeypatch):
    monkeypatch.setattr(main, "_engine", None)
    monkeypatch.setattr(main, "get_persisted_record_count", lambda: 42)
    response = client.get("/status", headers={"X-API-Key": "test-secret-key"})
    assert response.status_code == 200
    assert response.json()["image_count"] == 42


def test_unset_or_wildcard_allowed_roots_permits_available_directories(client, tmp_path, monkeypatch):
    from PIL import Image

    img_dir = tmp_path / "any_drive_folder"
    img_dir.mkdir()
    img_file = img_dir / "sample.png"
    Image.new("RGB", (8, 8), color="green").save(img_file)

    class FakeCollection:
        def get(self, where=None, include=None):
            return {"metadatas": [{"path": str(img_file)}]}

    class FakeEngine:
        collection = FakeCollection()

    monkeypatch.setattr(main, "_engine", FakeEngine())

    for value in ("", "*"):
        monkeypatch.setenv("IMAGE_SEARCH_ALLOWED_ROOTS", value)
        assert main.is_within_allowed_root(img_dir.resolve())
        response = client.get(
            f"/image?path={img_file}",
            headers={"X-API-Key": "test-secret-key"},
        )
        assert response.status_code == 200


def test_index_html_cache_busts_auth_js(client):
    response = client.get("/")
    assert response.status_code == 200
    assert response.headers.get("cache-control") == "no-store"
    assert '/auth.js?v=' in response.text


def test_clear_database_requires_key_and_clears_engine(client, monkeypatch):
    assert client.post("/clear").status_code == 401

    cleared_calls = []

    class FakeEngine:
        def clear_database(self):
            cleared_calls.append(True)
            return 12

    monkeypatch.setattr(main, "_engine", FakeEngine())
    response = client.post("/clear", headers={"X-API-Key": "test-secret-key"})
    assert response.status_code == 200
    assert response.json()["cleared"] == 12
    assert cleared_calls == [True]


def test_search_passes_folder_filter(client, monkeypatch):
    seen = {}

    class FakeEngine:
        def search(self, query, top_k=5, year_filter="", folder_filter=""):
            seen["args"] = (query, top_k, year_filter, folder_filter)
            return []

    monkeypatch.setattr(main, "_engine", FakeEngine())
    response = client.get(
        '/search?query=nebula&top_k=10&folder="D:\\VISHAL FILES\\SPACEYIMG_"',
        headers={"X-API-Key": "test-secret-key"},
    )
    assert response.status_code == 200
    assert seen["args"] == ("nebula", 10, "", "D:\\VISHAL FILES\\SPACEYIMG_")


def test_matching_ids_for_folder_filters_by_directory(tmp_path):
    import chromadb
    from search_engine import ImageSearchEngine

    dir_a = tmp_path / "space"
    dir_b = tmp_path / "screenshots"
    dir_a.mkdir()
    dir_b.mkdir()
    file_a = dir_a / "nebula.jpg"
    file_b = dir_b / "shot.png"

    engine = object.__new__(ImageSearchEngine)
    engine.chroma_client = chromadb.EphemeralClient()
    engine.collection = engine.chroma_client.create_collection("folder_filter_test")
    engine.collection.add(
        ids=[str(file_a), str(file_b)],
        embeddings=[[1.0, 0.0], [0.9, 0.1]],
        metadatas=[
            {"path": str(file_a), "ocr_text": "", "year": ""},
            {"path": str(file_b), "ocr_text": "", "year": ""},
        ],
    )

    matched = engine._matching_ids_for_folder(str(dir_a), None)
    assert matched == [str(file_a)]
