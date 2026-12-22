"""Persistent SQLite media registry, independent OCR cache, and FTS5 lexical index."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import hashlib
from pathlib import Path
import os
import re
import sqlite3
import threading
import time
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple


OCR_ENGINE_VERSION = "tesseract_clahe_v2"


def stable_media_id(canonical_path: str) -> str:
    """Generate a stable deterministic media ID from a canonical file path."""
    normalized = os.path.normcase(str(Path(canonical_path).resolve()))
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:32]


def compute_content_hash(file_path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute SHA-256 content hash for change detection and OCR deduplication."""
    digest = hashlib.sha256()
    with open(file_path, "rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def tokenize_for_fts(text: str) -> str:
    """Normalize camelCase/punctuation into space-separated alphanumeric tokens for FTS5."""
    if not text:
        return ""
    split_camel = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text)
    return " ".join(re.findall(r"[a-z0-9]+", split_camel.lower()))


def _escape_fts_token(token: str) -> str:
    clean = re.sub(r"[^a-z0-9]", "", token.lower())
    return f'"{clean}"' if clean else ""


@dataclass
class IncrementalPlan:
    unchanged: List[str]
    to_index: List[str]
    deleted_ids: List[str]
    deleted_paths: List[str]


class MediaStore:
    """Thread-safe SQLite store for media registry, OCR cache, run log, and FTS5 search."""

    def __init__(self, db_path: str = "./media_index.db"):
        self.db_path = str(Path(db_path))
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA foreign_keys=ON;")
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS media_registry (
                    media_id TEXT PRIMARY KEY,
                    canonical_path TEXT UNIQUE NOT NULL,
                    file_size INTEGER NOT NULL,
                    mtime_ns INTEGER NOT NULL,
                    content_hash TEXT NOT NULL,
                    width INTEGER DEFAULT 0,
                    height INTEGER DEFAULT 0,
                    aspect_ratio REAL DEFAULT 1.0,
                    year TEXT DEFAULT '',
                    filename TEXT DEFAULT '',
                    parent_folder TEXT DEFAULT '',
                    model_id TEXT DEFAULT '',
                    model_revision TEXT DEFAULT '',
                    preprocessing_version TEXT DEFAULT '',
                    embedding_dim INTEGER DEFAULT 0,
                    view_count INTEGER DEFAULT 1,
                    ocr_status TEXT DEFAULT 'pending',
                    index_status TEXT DEFAULT 'pending',
                    last_indexed_at REAL DEFAULT 0.0,
                    error_message TEXT DEFAULT ''
                );

                CREATE INDEX IF NOT EXISTS idx_media_folder ON media_registry(parent_folder);
                CREATE INDEX IF NOT EXISTS idx_media_year ON media_registry(year);
                CREATE INDEX IF NOT EXISTS idx_media_hash ON media_registry(content_hash);

                CREATE TABLE IF NOT EXISTS ocr_cache (
                    content_hash TEXT PRIMARY KEY,
                    ocr_text TEXT NOT NULL DEFAULT '',
                    ocr_engine_version TEXT NOT NULL,
                    updated_at REAL NOT NULL
                );

                CREATE VIRTUAL TABLE IF NOT EXISTS media_fts USING fts5(
                    media_id UNINDEXED,
                    filename,
                    folder_path,
                    ocr_text,
                    tokenize='unicode61 remove_diacritics 2'
                );

                CREATE TABLE IF NOT EXISTS index_runs (
                    run_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    directory TEXT NOT NULL,
                    model_id TEXT NOT NULL,
                    started_at REAL NOT NULL,
                    finished_at REAL,
                    status TEXT NOT NULL,
                    processed INTEGER DEFAULT 0,
                    skipped INTEGER DEFAULT 0,
                    failed INTEGER DEFAULT 0,
                    deleted INTEGER DEFAULT 0
                );
                """
            )
            self._conn.commit()

    def start_run(self, directory: str, model_id: str) -> int:
        with self._lock:
            # Mark any previously orphaned 'running' runs as interrupted
            self._conn.execute(
                "UPDATE index_runs SET status='interrupted', finished_at=? WHERE status='running'",
                (time.time(),),
            )
            cur = self._conn.execute(
                "INSERT INTO index_runs (directory, model_id, started_at, status) VALUES (?, ?, ?, 'running')",
                (directory, model_id, time.time()),
            )
            self._conn.commit()
            return int(cur.lastrowid)

    def finish_run(
        self,
        run_id: int,
        status: str,
        processed: int = 0,
        skipped: int = 0,
        failed: int = 0,
        deleted: int = 0,
    ) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE index_runs SET finished_at=?, status=?, processed=?, skipped=?, failed=?, deleted=? "
                "WHERE run_id=?",
                (time.time(), status, processed, skipped, failed, deleted, run_id),
            )
            self._conn.commit()

    def get_media(self, media_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM media_registry WHERE media_id=?", (media_id,)
            ).fetchone()
            return dict(row) if row else None

    def get_ocr_cache(self, content_hash: str) -> Optional[str]:
        if not content_hash:
            return None
        with self._lock:
            row = self._conn.execute(
                "SELECT ocr_text FROM ocr_cache WHERE content_hash=? AND ocr_engine_version=?",
                (content_hash, OCR_ENGINE_VERSION),
            ).fetchone()
            return str(row["ocr_text"]) if row else None

    def set_ocr_cache(self, content_hash: str, ocr_text: str) -> None:
        if not content_hash:
            return
        with self._lock:
            self._conn.execute(
                "INSERT INTO ocr_cache (content_hash, ocr_text, ocr_engine_version, updated_at) "
                "VALUES (?, ?, ?, ?) "
                "ON CONFLICT(content_hash) DO UPDATE SET "
                "ocr_text=excluded.ocr_text, ocr_engine_version=excluded.ocr_engine_version, "
                "updated_at=excluded.updated_at",
                (content_hash, ocr_text or "", OCR_ENGINE_VERSION, time.time()),
            )
            self._conn.commit()

    def plan_incremental_sync(
        self,
        directory: str,
        discovered_paths: Sequence[str],
        model_id: str,
        model_revision: str,
        preprocessing_version: str,
        view_count: int,
        skip_ocr: bool,
        detect_deletions: bool = True,
    ) -> IncrementalPlan:
        """Compare discovered files against registry to skip unchanged and prune deleted."""
        root = Path(directory).expanduser().resolve()
        discovered_map: Dict[str, str] = {}
        for p in discovered_paths:
            canon = str(Path(p).resolve())
            discovered_map[stable_media_id(canon)] = canon

        with self._lock:
            rows = self._conn.execute(
                "SELECT media_id, canonical_path, file_size, mtime_ns, model_id, model_revision, "
                "preprocessing_version, view_count, ocr_status, index_status FROM media_registry"
            ).fetchall()
        existing = {row["media_id"]: dict(row) for row in rows}

        unchanged: List[str] = []
        to_index: List[str] = []

        for mid, canon_path in discovered_map.items():
            rec = existing.get(mid)
            if not rec or rec["index_status"] != "indexed":
                to_index.append(canon_path)
                continue
            try:
                st = os.stat(canon_path)
            except OSError:
                continue

            same_stat = st.st_size == rec["file_size"] and st.st_mtime_ns == rec["mtime_ns"]
            same_model = (
                rec["model_id"] == model_id
                and rec["model_revision"] == model_revision
                and str(rec["preprocessing_version"]) == str(preprocessing_version)
                and int(rec["view_count"]) == int(view_count)
            )
            ocr_ok = skip_ocr or rec["ocr_status"] == "done"

            if same_stat and same_model and ocr_ok:
                unchanged.append(canon_path)
            else:
                to_index.append(canon_path)

        deleted_ids: List[str] = []
        deleted_paths: List[str] = []
        if detect_deletions:
            for mid, rec in existing.items():
                if mid in discovered_map:
                    continue
                rec_path = Path(rec["canonical_path"])
                try:
                    resolved = rec_path.resolve()
                except (OSError, RuntimeError):
                    resolved = rec_path
                if resolved == root or root in resolved.parents:
                    deleted_ids.append(mid)
                    deleted_paths.append(rec["canonical_path"])

        return IncrementalPlan(
            unchanged=unchanged,
            to_index=to_index,
            deleted_ids=deleted_ids,
            deleted_paths=deleted_paths,
        )

    def upsert_media(
        self,
        *,
        media_id: str,
        canonical_path: str,
        file_size: int,
        mtime_ns: int,
        content_hash: str,
        width: int,
        height: int,
        aspect_ratio: float,
        year: str,
        model_id: str,
        model_revision: str,
        preprocessing_version: str,
        embedding_dim: int,
        view_count: int,
        ocr_text: str,
        ocr_status: str,
        index_status: str = "indexed",
        error_message: str = "",
    ) -> None:
        path_obj = Path(canonical_path)
        filename = path_obj.name
        parent_folder = str(path_obj.parent)
        fts_filename = tokenize_for_fts(path_obj.stem)
        fts_folder = tokenize_for_fts(parent_folder)
        fts_ocr = tokenize_for_fts(ocr_text)

        with self._lock:
            self._conn.execute(
                """
                INSERT INTO media_registry (
                    media_id, canonical_path, file_size, mtime_ns, content_hash,
                    width, height, aspect_ratio, year, filename, parent_folder,
                    model_id, model_revision, preprocessing_version, embedding_dim,
                    view_count, ocr_status, index_status, last_indexed_at, error_message
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(media_id) DO UPDATE SET
                    canonical_path=excluded.canonical_path,
                    file_size=excluded.file_size,
                    mtime_ns=excluded.mtime_ns,
                    content_hash=excluded.content_hash,
                    width=excluded.width,
                    height=excluded.height,
                    aspect_ratio=excluded.aspect_ratio,
                    year=excluded.year,
                    filename=excluded.filename,
                    parent_folder=excluded.parent_folder,
                    model_id=excluded.model_id,
                    model_revision=excluded.model_revision,
                    preprocessing_version=excluded.preprocessing_version,
                    embedding_dim=excluded.embedding_dim,
                    view_count=excluded.view_count,
                    ocr_status=excluded.ocr_status,
                    index_status=excluded.index_status,
                    last_indexed_at=excluded.last_indexed_at,
                    error_message=excluded.error_message
                """,
                (
                    media_id,
                    canonical_path,
                    int(file_size),
                    int(mtime_ns),
                    content_hash,
                    int(width),
                    int(height),
                    float(aspect_ratio),
                    year or "",
                    filename,
                    parent_folder,
                    model_id,
                    model_revision,
                    str(preprocessing_version),
                    int(embedding_dim),
                    int(view_count),
                    ocr_status,
                    index_status,
                    time.time(),
                    error_message,
                ),
            )
            self._conn.execute("DELETE FROM media_fts WHERE media_id=?", (media_id,))
            self._conn.execute(
                "INSERT INTO media_fts (media_id, filename, folder_path, ocr_text) VALUES (?, ?, ?, ?)",
                (media_id, fts_filename, fts_folder, fts_ocr),
            )
            self._conn.commit()

    def delete_media(self, media_ids: Iterable[str]) -> int:
        ids = list(media_ids)
        if not ids:
            return 0
        with self._lock:
            placeholders = ",".join("?" for _ in ids)
            self._conn.execute(f"DELETE FROM media_registry WHERE media_id IN ({placeholders})", ids)
            self._conn.execute(f"DELETE FROM media_fts WHERE media_id IN ({placeholders})", ids)
            self._conn.commit()
        return len(ids)

    def clear_all(self, clear_ocr_cache: bool = False) -> int:
        with self._lock:
            row = self._conn.execute("SELECT COUNT(*) AS cnt FROM media_registry").fetchone()
            prev = int(row["cnt"]) if row else 0
            self._conn.execute("DELETE FROM media_registry")
            self._conn.execute("DELETE FROM media_fts")
            if clear_ocr_cache:
                self._conn.execute("DELETE FROM ocr_cache")
            self._conn.commit()
            return prev

    def count(self) -> int:
        with self._lock:
            row = self._conn.execute(
                "SELECT COUNT(*) AS cnt FROM media_registry WHERE index_status='indexed'"
            ).fetchone()
            return int(row["cnt"]) if row else 0

    def get_indexed_folders(self) -> List[Dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT parent_folder, COUNT(*) AS cnt FROM media_registry "
                "WHERE index_status='indexed' GROUP BY parent_folder"
            ).fetchall()
        items = [{"folder": row["parent_folder"], "count": int(row["cnt"])} for row in rows if row["parent_folder"]]
        items.sort(key=lambda x: (-x["count"], x["folder"].lower()))
        return items

    def get_media_by_ids(self, media_ids: Sequence[str]) -> Dict[str, Dict[str, Any]]:
        if not media_ids:
            return {}
        with self._lock:
            placeholders = ",".join("?" for _ in media_ids)
            rows = self._conn.execute(
                f"""
                SELECT r.*, COALESCE(c.ocr_text, '') AS ocr_text
                FROM media_registry r
                LEFT JOIN ocr_cache c ON r.content_hash = c.content_hash
                WHERE r.media_id IN ({placeholders})
                """,
                list(media_ids),
            ).fetchall()
        return {row["media_id"]: dict(row) for row in rows}

    def get_excluded_media_ids(self, neg_tokens: Sequence[str]) -> Set[str]:
        """Return media_ids matching any excluded negative token via FTS5."""
        escaped = [_escape_fts_token(t) for t in neg_tokens if _escape_fts_token(t)]
        if not escaped:
            return set()
        match_expr = " OR ".join(escaped)
        with self._lock:
            rows = self._conn.execute(
                "SELECT media_id FROM media_fts WHERE media_fts MATCH ?", (match_expr,)
            ).fetchall()
        return {str(row["media_id"]) for row in rows}

    def get_eligible_media_ids(self, year_filter: str = "", folder_filter: str = "") -> Optional[List[str]]:
        clean_year = year_filter.strip() if year_filter else ""
        clean_folder = str(Path(folder_filter).expanduser().resolve()) if folder_filter and folder_filter.strip() else ""
        if not clean_year and not clean_folder:
            return None

        clauses = ["index_status='indexed'"]
        params: List[Any] = []
        if clean_year:
            clauses.append("year=?")
            params.append(clean_year)

        with self._lock:
            rows = self._conn.execute(
                f"SELECT media_id, canonical_path FROM media_registry WHERE {' AND '.join(clauses)}",
                params,
            ).fetchall()

        if not clean_folder:
            return [str(r["media_id"]) for r in rows]

        target = Path(clean_folder).resolve()
        matched: List[str] = []
        for row in rows:
            try:
                resolved = Path(row["canonical_path"]).resolve()
            except (OSError, RuntimeError):
                continue
            if resolved == target or target in resolved.parents:
                matched.append(str(row["media_id"]))
        return matched

    def search_fts(
        self,
        pos_tokens: Sequence[str],
        neg_tokens: Sequence[str] = (),
        year_filter: str = "",
        folder_filter: str = "",
        limit: int = 80,
    ) -> List[Dict[str, Any]]:
        """Run indexed SQLite FTS5 BM25 search across filenames, folder paths, and OCR text."""
        pos_escaped = [_escape_fts_token(t) for t in pos_tokens if _escape_fts_token(t)]
        if not pos_escaped:
            return []

        match_expr = " OR ".join(pos_escaped)
        neg_escaped = [_escape_fts_token(t) for t in neg_tokens if _escape_fts_token(t)]

        sql = (
            "SELECT f.media_id, bm25(media_fts, 2.5, 0.8, 2.0) AS rank_score, "
            "r.canonical_path, r.year, r.aspect_ratio, COALESCE(c.ocr_text, '') AS ocr_text "
            "FROM media_fts f "
            "JOIN media_registry r ON r.media_id = f.media_id "
            "LEFT JOIN ocr_cache c ON c.content_hash = r.content_hash "
            "WHERE media_fts MATCH ? AND r.index_status='indexed'"
        )
        params: List[Any] = [match_expr]
        if year_filter and year_filter.strip():
            sql += " AND r.year=?"
            params.append(year_filter.strip())

        sql += " ORDER BY rank_score ASC LIMIT ?"
        fetch_limit = max(limit * 3, 120)
        params.append(fetch_limit)

        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()

        excluded_ids = self.get_excluded_media_ids(neg_tokens) if neg_escaped else set()
        folder_target = Path(folder_filter).expanduser().resolve() if folder_filter and folder_filter.strip() else None

        results: List[Dict[str, Any]] = []
        for row in rows:
            mid = str(row["media_id"])
            if mid in excluded_ids:
                continue
            if folder_target is not None:
                try:
                    resolved = Path(row["canonical_path"]).resolve()
                except (OSError, RuntimeError):
                    continue
                if resolved != folder_target and folder_target not in resolved.parents:
                    continue
            results.append(
                {
                    "media_id": mid,
                    "path": row["canonical_path"],
                    "year": row["year"] or "",
                    "aspect_ratio": row["aspect_ratio"],
                    "ocr_text": row["ocr_text"] or "",
                    "bm25_score": float(-row["rank_score"]),  # SQLite bm25() is lower=better
                }
            )
            if len(results) >= limit:
                break
        return results

    def check_consistency(self, vector_media_ids: Set[str]) -> Dict[str, Any]:
        """Compare registry, FTS5 table, and vector collection for drift or interrupted runs."""
        with self._lock:
            reg_ids = {
                str(r["media_id"])
                for r in self._conn.execute(
                    "SELECT media_id FROM media_registry WHERE index_status='indexed'"
                ).fetchall()
            }
            fts_ids = {
                str(r["media_id"]) for r in self._conn.execute("SELECT media_id FROM media_fts").fetchall()
            }
            interrupted = self._conn.execute(
                "SELECT run_id, directory, model_id, started_at FROM index_runs WHERE status='running' OR status='interrupted'"
            ).fetchall()

        missing_in_vectors = sorted(reg_ids - vector_media_ids)
        orphaned_in_vectors = sorted(vector_media_ids - reg_ids)
        missing_in_fts = sorted(reg_ids - fts_ids)
        orphaned_in_fts = sorted(fts_ids - reg_ids)
        is_clean = not (missing_in_vectors or orphaned_in_vectors or missing_in_fts or orphaned_in_fts)

        return {
            "is_consistent": is_clean,
            "registry_count": len(reg_ids),
            "vector_media_count": len(vector_media_ids),
            "fts_count": len(fts_ids),
            "missing_in_vectors": len(missing_in_vectors),
            "orphaned_in_vectors": len(orphaned_in_vectors),
            "missing_in_fts": len(missing_in_fts),
            "orphaned_in_fts": len(orphaned_in_fts),
            "interrupted_runs": [dict(r) for r in interrupted],
        }

    def repair_consistency(self, vector_media_ids: Set[str]) -> Dict[str, Any]:
        """Repair drift between registry, FTS5, and vectors.

        - Deletes orphaned FTS5 rows whose media_id is missing from media_registry.
        - Marks indexed registry rows missing from vectors as 'pending' for re-indexing.
        - Returns orphaned vector media_ids so the caller can remove them from ChromaDB.
        """
        with self._lock:
            reg_rows = self._conn.execute(
                "SELECT media_id, canonical_path, content_hash FROM media_registry WHERE index_status='indexed'"
            ).fetchall()
            reg_ids = {str(r["media_id"]) for r in reg_rows}
            fts_ids = {
                str(r["media_id"]) for r in self._conn.execute("SELECT media_id FROM media_fts").fetchall()
            }

            missing_in_vectors = sorted(reg_ids - vector_media_ids)
            orphaned_in_vectors = sorted(vector_media_ids - reg_ids)
            orphaned_in_fts = sorted(fts_ids - reg_ids)
            missing_in_fts = sorted(reg_ids - fts_ids)

            if orphaned_in_fts:
                placeholders = ",".join("?" for _ in orphaned_in_fts)
                self._conn.execute(
                    f"DELETE FROM media_fts WHERE media_id IN ({placeholders})", orphaned_in_fts
                )

            if missing_in_vectors:
                placeholders = ",".join("?" for _ in missing_in_vectors)
                self._conn.execute(
                    f"UPDATE media_registry SET index_status='pending' WHERE media_id IN ({placeholders})",
                    missing_in_vectors,
                )

            rebuilt_fts = 0
            if missing_in_fts:
                missing_set = set(missing_in_fts)
                for row in reg_rows:
                    mid = str(row["media_id"])
                    if mid not in missing_set:
                        continue
                    ocr_row = self._conn.execute(
                        "SELECT ocr_text FROM ocr_cache WHERE content_hash=?",
                        (row["content_hash"],),
                    ).fetchone()
                    path_obj = Path(row["canonical_path"])
                    self._conn.execute(
                        "INSERT INTO media_fts (media_id, filename, folder_path, ocr_text) VALUES (?, ?, ?, ?)",
                        (
                            mid,
                            tokenize_for_fts(path_obj.stem),
                            tokenize_for_fts(str(path_obj.parent)),
                            tokenize_for_fts(ocr_row["ocr_text"] if ocr_row else ""),
                        ),
                    )
                    rebuilt_fts += 1

            self._conn.execute(
                "UPDATE index_runs SET status='recovered', finished_at=? "
                "WHERE status='running' OR status='interrupted'",
                (time.time(),),
            )
            self._conn.commit()

        return {
            "orphaned_vector_ids": orphaned_in_vectors,
            "removed_orphaned_fts": len(orphaned_in_fts),
            "rebuilt_missing_fts": rebuilt_fts,
            "marked_pending_for_reindex": len(missing_in_vectors),
        }
