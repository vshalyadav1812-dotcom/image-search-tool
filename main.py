import hashlib
import hmac
import io
import logging
import os
import sqlite3
import threading
from collections import Counter
from pathlib import Path
from typing import Optional
from urllib.parse import unquote, urlparse

from fastapi import BackgroundTasks, Depends, FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from fastapi.security import APIKeyHeader
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps
from pydantic import BaseModel

from media_store import stable_media_id
from model_registry import list_supported_models
from search_engine import ImageSearchEngine

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
logger = logging.getLogger(__name__)
app = FastAPI(title="Image Search Tool")
api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)
MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_BYTES", str(10 * 1024 * 1024)))
MAX_RESULTS = 100
IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".gif",
    ".tif",
    ".tiff",
    ".webp",
    ".heic",
    ".heif",
}

_engine: Optional[ImageSearchEngine] = None
_engine_lock = threading.Lock()
_index_lock = threading.Lock()
is_indexing = False
is_clearing = False
indexing_error = ""
last_index_summary = ""


def get_engine() -> ImageSearchEngine:
    global _engine
    if _engine is None:
        with _engine_lock:
            if _engine is None:
                _engine = ImageSearchEngine()
    return _engine


async def require_api_key(api_key: Optional[str] = Depends(api_key_header)) -> None:
    expected = os.getenv("IMAGE_SEARCH_API_KEY", "")
    if not expected:
        raise HTTPException(
            status_code=503,
            detail="Server authentication is not configured. Set IMAGE_SEARCH_API_KEY.",
        )
    if not api_key or not hmac.compare_digest(api_key, expected):
        raise HTTPException(status_code=401, detail="Invalid or missing API key")


def normalize_user_path(raw_path: str) -> str:
    """Clean pasted paths (handles Windows quotes, whitespace, file:// URIs, ~).

    Does NOT call os.path.expandvars() so user input cannot expand or leak server secrets.
    """
    cleaned = (raw_path or "").strip()

    while len(cleaned) >= 2 and cleaned[0] == cleaned[-1] and cleaned[0] in ('"', "'"):
        cleaned = cleaned[1:-1].strip()

    if cleaned.lower().startswith("file://"):
        parsed = urlparse(cleaned)
        uri_path = unquote(parsed.path)
        if os.name == "nt" and len(uri_path) >= 3 and uri_path[0] == "/" and uri_path[2] == ":":
            uri_path = uri_path[1:]
        cleaned = uri_path

    if not cleaned:
        return ""

    if os.name == "nt" and len(cleaned) == 2 and cleaned[1] == ":":
        cleaned += os.sep

    return cleaned


def _all_available_roots():
    if os.name == "nt":
        drives = (
            os.listdrives()
            if hasattr(os, "listdrives")
            else [f"{letter}:\\" for letter in "ABCDEFGHIJKLMNOPQRSTUVWXYZ" if os.path.exists(f"{letter}:\\")]
        )
        roots = []
        for drive in drives:
            try:
                roots.append(Path(drive).resolve())
            except OSError:
                continue
        return roots or [Path.home().resolve()]
    return [Path("/")]


def allowed_roots():
    configured = os.getenv("IMAGE_SEARCH_ALLOWED_ROOTS", "").strip()
    if configured == "*":
        return _all_available_roots()
    if not configured:
        # On Windows desktop, default to mounted local drives; on POSIX/cloud, restrict to home.
        if os.name == "nt":
            return _all_available_roots()
        return [Path.home().resolve()]
    raw_roots = configured.split(os.pathsep)
    return [Path(root).expanduser().resolve() for root in raw_roots if root.strip()]


def is_within_allowed_root(path: Path) -> bool:
    return any(path == root or root in path.parents for root in allowed_roots())


def resolve_allowed_directory(raw_path: str) -> Path:
    cleaned = normalize_user_path(raw_path)
    if not cleaned:
        raise HTTPException(status_code=400, detail="Please enter a directory path.")
    try:
        candidate = Path(cleaned).expanduser().resolve(strict=True)
    except (OSError, RuntimeError):
        raise HTTPException(status_code=400, detail="Directory not found.")
    if not is_within_allowed_root(candidate):
        raise HTTPException(
            status_code=403,
            detail="Directory is outside configured image roots (IMAGE_SEARCH_ALLOWED_ROOTS).",
        )
    if not candidate.is_dir():
        raise HTTPException(status_code=400, detail="Path must point to a directory.")
    return candidate


class IndexRequest(BaseModel):
    directory: str
    skip_ocr: bool = False
    replace_existing: bool = False


def background_index_task(directory: str, skip_ocr: bool, replace_existing: bool = False):
    global is_indexing, indexing_error, last_index_summary
    try:
        engine = get_engine()
        try:
            processed, failed = engine.index_directory(
                directory, skip_ocr, replace_existing=replace_existing, reset_cancel=False
            )
        except TypeError:
            processed, failed = engine.index_directory(
                directory, skip_ocr, replace_existing=replace_existing
            )
        with _index_lock:
            if getattr(engine, "last_cancelled", False):
                last_index_summary = f"Indexing cancelled after {processed} images."
            elif processed == 0 and failed == 0:
                last_index_summary = "No supported images found in the selected directory."
            elif failed > 0:
                last_index_summary = f"Indexed {processed} images ({failed} failed)."
            else:
                last_index_summary = f"Indexed {processed} images."
    except Exception:
        with _index_lock:
            indexing_error = "Indexing failed. Check server logs for details."
        logger.exception("Image indexing failed")
    finally:
        with _index_lock:
            is_indexing = False


@app.get("/", include_in_schema=False)
async def serve_index():
    static_root = Path(__file__).resolve().parent / "static"
    index_path = static_root / "index.html"
    if not index_path.is_file():
        raise HTTPException(status_code=404, detail="Frontend not found")
    html = index_path.read_text(encoding="utf-8")
    auth_path = static_root / "auth.js"
    auth_version = hashlib.sha256(auth_path.read_bytes()).hexdigest()[:12] if auth_path.is_file() else "1"
    html = html.replace("</body>", f'<script src="/auth.js?v={auth_version}"></script></body>')
    return HTMLResponse(
        content=html,
        headers={
            "Cache-Control": "no-store",
            "X-Content-Type-Options": "nosniff",
            "X-Frame-Options": "DENY",
        },
    )


@app.post("/index", dependencies=[Depends(require_api_key)])
async def index_images(request: IndexRequest, background_tasks: BackgroundTasks):
    global is_indexing, indexing_error, last_index_summary
    directory = resolve_allowed_directory(request.directory)
    with _index_lock:
        if is_indexing or is_clearing:
            raise HTTPException(status_code=409, detail="Indexing or clearing is already in progress")
        indexing_error = ""
        last_index_summary = ""
        if _engine is not None and hasattr(_engine, "reset_cancel"):
            _engine.reset_cancel()
        is_indexing = True
    background_tasks.add_task(
        background_index_task,
        str(directory),
        request.skip_ocr,
        request.replace_existing,
    )
    return {"message": f"Indexing started for: {directory}", "directory": str(directory)}


@app.post("/clear", dependencies=[Depends(require_api_key)])
async def clear_database():
    global is_clearing, indexing_error, last_index_summary
    with _index_lock:
        if is_indexing or is_clearing:
            raise HTTPException(status_code=409, detail="Cannot clear database while indexing is in progress")
        is_clearing = True
    try:
        removed = get_engine().clear_database()
        with _index_lock:
            indexing_error = ""
            last_index_summary = f"Cleared {removed} records from database."
        return {"cleared": removed, "message": last_index_summary}
    except Exception:
        logger.exception("Failed to clear database")
        raise HTTPException(status_code=500, detail="Failed to clear database")
    finally:
        with _index_lock:
            is_clearing = False


@app.post("/index/cancel", dependencies=[Depends(require_api_key)])
async def cancel_indexing():
    with _index_lock:
        if not is_indexing or _engine is None:
            return {"message": "No indexing job is currently running.", "cancelled": False}
        _engine.cancel_indexing()
        return {"message": "Cancellation requested.", "cancelled": True}


@app.get("/models", dependencies=[Depends(require_api_key)])
async def get_models():
    active = None
    if _engine is not None:
        active = {
            "model_id": _engine.model_name,
            "collection_name": _engine.collection.name,
            "dimension": _engine.spec.dimension,
            "num_views": _engine.num_views,
            "view_aggregation": _engine.view_aggregation,
            "retrieval_mode": _engine.retrieval_mode,
        }
    return {"active": active, "models": list_supported_models()}


@app.get("/registry/check", dependencies=[Depends(require_api_key)])
async def registry_check():
    try:
        return get_engine().check_consistency()
    except Exception:
        logger.exception("Consistency check failed")
        raise HTTPException(status_code=500, detail="Consistency check failed")


@app.post("/registry/repair", dependencies=[Depends(require_api_key)])
async def registry_repair():
    with _index_lock:
        if is_indexing or is_clearing:
            raise HTTPException(status_code=409, detail="Cannot repair registry while indexing or clearing")
    try:
        return get_engine().repair_consistency()
    except Exception:
        logger.exception("Consistency repair failed")
        raise HTTPException(status_code=500, detail="Consistency repair failed")


def get_legacy_record_count(db_path: str = "./chroma_db") -> int:
    """Read-only check for pre-migration legacy images_collection record count."""
    sqlite_path = Path(db_path) / "chroma.sqlite3"
    if not sqlite_path.is_file():
        return 0
    conn: Optional[sqlite3.Connection] = None
    try:
        conn = sqlite3.connect(f"file:{sqlite_path.resolve()}?mode=ro", uri=True)
        row = conn.execute(
            "SELECT COUNT(*) FROM embeddings e "
            "JOIN segments s ON e.segment_id = s.id "
            "JOIN collections c ON s.collection = c.id "
            "WHERE c.name = ?",
            ("images_collection",),
        ).fetchone()
        return int(row[0]) if row else 0
    except Exception:
        return 0
    finally:
        if conn is not None:
            conn.close()


def get_persisted_record_count(db_path: str = "./chroma_db") -> int:
    """Read persisted unique media count (registry first, legacy ChromaDB fallback)."""
    reg_path = Path(os.getenv("MEDIA_INDEX_DB_PATH", str(Path(db_path).parent / "media_index.db")))
    if reg_path.is_file():
        conn: Optional[sqlite3.Connection] = None
        try:
            conn = sqlite3.connect(f"file:{reg_path.resolve()}?mode=ro", uri=True)
            row = conn.execute(
                "SELECT COUNT(*) FROM media_registry WHERE index_status='indexed'"
            ).fetchone()
            if row and int(row[0]) > 0:
                return int(row[0])
        except Exception:
            pass
        finally:
            if conn is not None:
                conn.close()

    sqlite_path = Path(db_path) / "chroma.sqlite3"
    if not sqlite_path.is_file():
        return 0
    conn: Optional[sqlite3.Connection] = None
    try:
        conn = sqlite3.connect(f"file:{sqlite_path.resolve()}?mode=ro", uri=True)
        row = conn.execute(
            "SELECT COUNT(*) FROM embeddings e "
            "JOIN segments s ON e.segment_id = s.id "
            "JOIN collections c ON s.collection = c.id "
            "WHERE c.name = ?",
            ("images_collection",),
        ).fetchone()
        return int(row[0]) if row else 0
    except Exception:
        return 0
    finally:
        if conn is not None:
            conn.close()


def get_persisted_folders(db_path: str = "./chroma_db"):
    """Read indexed folder counts (registry first, legacy ChromaDB fallback)."""
    reg_path = Path(os.getenv("MEDIA_INDEX_DB_PATH", str(Path(db_path).parent / "media_index.db")))
    if reg_path.is_file():
        conn: Optional[sqlite3.Connection] = None
        try:
            conn = sqlite3.connect(f"file:{reg_path.resolve()}?mode=ro", uri=True)
            rows = conn.execute(
                "SELECT parent_folder, COUNT(*) FROM media_registry "
                "WHERE index_status='indexed' GROUP BY parent_folder"
            ).fetchall()
            if rows:
                items = [{"folder": str(f), "count": int(c)} for f, c in rows if f]
                items.sort(key=lambda x: (-x["count"], x["folder"].lower()))
                return items
        except Exception:
            pass
        finally:
            if conn is not None:
                conn.close()

    sqlite_path = Path(db_path) / "chroma.sqlite3"
    if not sqlite_path.is_file():
        return []
    conn: Optional[sqlite3.Connection] = None
    try:
        conn = sqlite3.connect(f"file:{sqlite_path.resolve()}?mode=ro", uri=True)
        rows = conn.execute(
            "SELECT em.string_value FROM embedding_metadata em "
            "JOIN embeddings e ON em.id = e.id "
            "JOIN segments s ON e.segment_id = s.id "
            "JOIN collections c ON s.collection = c.id "
            "WHERE c.name = ? AND em.key = ?",
            ("images_collection", "path"),
        ).fetchall()
        counts: Counter[str] = Counter()
        for (raw_path,) in rows:
            if raw_path:
                counts[str(Path(raw_path).parent)] += 1
        return [
            {"folder": folder, "count": cnt}
            for folder, cnt in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0].lower()))
        ]
    except Exception:
        return []
    finally:
        if conn is not None:
            conn.close()


@app.get("/status", dependencies=[Depends(require_api_key)])
async def get_status():
    count = 0
    processed = 0
    total_files = 0
    failed = 0
    skipped = 0
    deleted = 0
    cancelled = False
    throughput = 0.0
    model_id = os.getenv("IMAGE_SEARCH_MODEL", "clip-ViT-B-32")
    collection_name = ""
    folders = []
    if _engine is not None:
        try:
            processed = _engine.indexing_count
            total_files = _engine.indexing_total
            failed = _engine.indexing_failed
            skipped = getattr(_engine, "indexing_skipped", 0)
            deleted = getattr(_engine, "indexing_deleted", 0)
            cancelled = getattr(_engine, "last_cancelled", False)
            throughput = getattr(_engine, "last_throughput", 0.0)
            model_id = getattr(_engine, "model_name", model_id)
            collection_name = getattr(_engine, "collection_name", "")
            store = getattr(_engine, "store", None)
            if is_indexing:
                count = processed
            elif store is not None:
                count = store.count()
            else:
                count = _engine.collection.count()
            if not is_indexing and count > 0:
                folders = _engine.get_indexed_folders()
        except Exception:
            logger.exception("Unable to read index status")
    elif not is_indexing:
        count = get_persisted_record_count()
        if count > 0:
            folders = get_persisted_folders()
    legacy_count = get_legacy_record_count()
    return {
        "is_indexing": is_indexing,
        "image_count": count,
        "processed_count": processed,
        "total_files": total_files,
        "failed_count": failed,
        "skipped_count": skipped,
        "deleted_count": deleted,
        "cancelled": cancelled,
        "throughput_img_per_s": throughput,
        "model_id": model_id,
        "collection_name": collection_name,
        "legacy_collection_detected": legacy_count > 0,
        "legacy_record_count": legacy_count,
        "last_error": indexing_error,
        "last_message": last_index_summary,
        "folders": folders,
    }


@app.get("/search", dependencies=[Depends(require_api_key)])
async def search(
    query: str = Query(..., min_length=1, max_length=500),
    top_k: int = Query(5, ge=1, le=MAX_RESULTS),
    year: str = Query("", max_length=4),
    folder: str = Query("", max_length=4096),
):
    try:
        clean_folder = normalize_user_path(folder) if folder else ""
        return {
            "results": get_engine().search(
                query, top_k=top_k, year_filter=year, folder_filter=clean_folder
            )
        }
    except Exception:
        logger.exception("Text image search failed")
        raise HTTPException(status_code=500, detail="Image search failed")


@app.post("/search_image", dependencies=[Depends(require_api_key)])
async def search_image(
    file: UploadFile = File(...),
    top_k: int = Query(5, ge=1, le=MAX_RESULTS),
    year: str = Query("", max_length=4),
    folder: str = Query("", max_length=4096),
):
    try:
        contents = await file.read(MAX_UPLOAD_BYTES + 1)
        if len(contents) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="Image upload exceeds the size limit")
        try:
            with Image.open(io.BytesIO(contents)) as source:
                source.load()
                image = ImageOps.exif_transpose(source).convert("RGB")
        except (OSError, ValueError, Image.DecompressionBombError):
            raise HTTPException(status_code=400, detail="Uploaded file is not a valid supported image")
        clean_folder = normalize_user_path(folder) if folder else ""
        return {
            "results": get_engine().search_by_image(
                image, top_k=top_k, year_filter=year, folder_filter=clean_folder
            )
        }
    except HTTPException:
        raise
    except Exception:
        logger.exception("Reverse image search failed")
        raise HTTPException(status_code=500, detail="Image search failed")
    finally:
        await file.close()


@app.get("/image", dependencies=[Depends(require_api_key)])
async def get_image(path: str = Query(..., min_length=1, max_length=4096)):
    cleaned = normalize_user_path(path)
    try:
        image_path = Path(cleaned).expanduser().resolve(strict=True)
    except (OSError, RuntimeError):
        raise HTTPException(status_code=404, detail="Image not found")
    if not image_path.is_file() or image_path.suffix.lower() not in IMAGE_EXTENSIONS:
        raise HTTPException(status_code=404, detail="Image not found")
    if not is_within_allowed_root(image_path):
        raise HTTPException(
            status_code=403,
            detail="Image is outside configured image roots (IMAGE_SEARCH_ALLOWED_ROOTS)",
        )
    try:
        engine = get_engine()
        indexed_paths = set()
        store = getattr(engine, "store", None)
        if store is not None:
            rec = store.get_media(stable_media_id(str(image_path)))
            if rec and rec.get("index_status") == "indexed":
                indexed_paths.add(image_path)
        else:
            collection = engine.collection
            indexed = collection.get(where={"path": str(image_path)}, include=["metadatas"])
            for item in indexed.get("metadatas") or []:
                if item and item.get("path"):
                    try:
                        indexed_paths.add(Path(item["path"]).resolve())
                    except (OSError, RuntimeError):
                        continue
            if image_path not in indexed_paths:
                all_indexed = collection.get(include=["metadatas"])
                for item in all_indexed.get("metadatas") or []:
                    if item and item.get("path"):
                        try:
                            if Path(item["path"]).resolve() == image_path:
                                indexed_paths.add(image_path)
                                break
                        except (OSError, RuntimeError):
                            continue
    except Exception:
        logger.exception("Unable to verify image index membership")
        raise HTTPException(status_code=500, detail="Unable to retrieve image")
    if image_path not in indexed_paths:
        raise HTTPException(status_code=404, detail="Image not found in index")

    if image_path.suffix.lower() in {".tif", ".tiff", ".bmp", ".heic", ".heif"}:
        try:
            with Image.open(image_path) as source:
                img = ImageOps.exif_transpose(source)
                if img.mode in ("RGBA", "LA", "P"):
                    bg = Image.new("RGB", img.size, (15, 23, 42))
                    rgba = img.convert("RGBA")
                    bg.paste(rgba, mask=rgba.split()[-1])
                    img = bg
                elif img.mode != "RGB":
                    img = img.convert("RGB")
                img_io = io.BytesIO()
                img.save(img_io, "JPEG", quality=88)
                img_io.seek(0)
            return StreamingResponse(
                img_io,
                media_type="image/jpeg",
                headers={"X-Content-Type-Options": "nosniff"},
            )
        except Exception:
            logger.exception("Image conversion failed")
            raise HTTPException(status_code=415, detail="Image format could not be converted")
    return FileResponse(image_path, headers={"X-Content-Type-Options": "nosniff"})


static_dir = Path(__file__).resolve().parent / "static"
app.mount("/", StaticFiles(directory=str(static_dir), html=True), name="static")
