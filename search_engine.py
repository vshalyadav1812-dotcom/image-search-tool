from collections import Counter
import math
import os
from pathlib import Path
import re
import threading
import time
from typing import Any, Dict, List, Optional, Set, Tuple

import chromadb
import numpy as np
from PIL import Image, ImageOps
from pillow_heif import register_heif_opener

from media_store import MediaStore, compute_content_hash, stable_media_id
from model_registry import (
    EmbeddingBackend,
    EmbeddingModelSpec,
    LEGACY_COLLECTION_NAME,
    create_backend,
    get_model_spec,
    validate_collection_compatibility,
)
from ocr_service import OCRService
from pipeline import (
    PipelineProgress,
    PreparedItem,
    choose_batch_size,
    extract_exif_year,
    run_prefetched_pipeline,
)

# Register HEIF opener to support Apple .heic/.heif images natively
register_heif_opener()

SUPPORTED_EXTENSIONS = {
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

_STOPWORDS = {
    "a",
    "an",
    "and",
    "at",
    "by",
    "for",
    "from",
    "in",
    "of",
    "on",
    "or",
    "the",
    "to",
    "with",
}

_PROMPT_TEMPLATES = (
    ("{q}", 1.5),
    ("a photo of {q}", 1.0),
    ("an image of {q}", 1.0),
    ("a clear photograph of {q}", 0.8),
    ("a close-up of {q}", 0.7),
    ("a picture or screenshot showing {q}", 0.6),
)


def _l2_normalize(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    if norm <= 1e-12:
        return vec
    return vec / norm


def _tokenize(text: str, drop_stopwords: bool = True) -> List[str]:
    if not text:
        return []
    split_camel = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text)
    tokens = re.findall(r"[a-z0-9]+", split_camel.lower())
    if not drop_stopwords:
        return tokens
    filtered = [tok for tok in tokens if tok not in _STOPWORDS and len(tok) > 1]
    return filtered or [tok for tok in tokens if len(tok) > 1] or tokens


def _parse_query(raw_query: str) -> Tuple[str, List[str], List[str]]:
    """Split a search query into positive phrase, positive tokens, and negative tokens."""
    parts = raw_query.strip().split()
    pos_parts: List[str] = []
    neg_tokens: List[str] = []
    for part in parts:
        if part.startswith("-") and len(part) > 1:
            neg_tokens.extend(_tokenize(part[1:], drop_stopwords=False))
        else:
            pos_parts.append(part)

    pos_phrase = " ".join(pos_parts).strip()
    if not pos_phrase:
        pos_phrase = raw_query.strip()
        neg_tokens = []

    pos_tokens = _tokenize(pos_phrase, drop_stopwords=True)
    return pos_phrase, pos_tokens, list(dict.fromkeys(neg_tokens))


def _has_cuda() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


class ImageSearchEngine:
    def __init__(
        self,
        model_name: Optional[str] = None,
        db_path: str = "./chroma_db",
        registry_path: Optional[str] = None,
        num_views: Optional[int] = None,
        view_aggregation: Optional[str] = None,
        retrieval_mode: Optional[str] = None,
    ):
        resolved_model = model_name or os.getenv("IMAGE_SEARCH_MODEL", "clip-ViT-B-32")
        self.backend: EmbeddingBackend = create_backend(resolved_model)
        self.spec: EmbeddingModelSpec = self.backend.spec
        self.model_name = self.spec.model_id
        # Backward-compat attribute for code inspecting self.model directly
        self.model = getattr(self.backend, "model", None)

        env_views = int(os.getenv("IMAGE_SEARCH_NUM_VIEWS", "2"))
        self.num_views = int(num_views if num_views is not None else env_views)
        self.num_views = 1 if self.num_views <= 1 else (2 if self.num_views <= 2 else 4)

        self.view_aggregation = (
            (view_aggregation or os.getenv("IMAGE_SEARCH_VIEW_AGG", "max")).strip().lower()
        )
        if self.view_aggregation not in ("max", "weighted"):
            self.view_aggregation = "max"

        self.retrieval_mode = (
            (retrieval_mode or os.getenv("IMAGE_SEARCH_RETRIEVAL_MODE", "rrf")).strip().lower()
        )
        if self.retrieval_mode not in ("rrf", "weighted", "vector"):
            self.retrieval_mode = "rrf"

        self.rrf_k = int(os.getenv("IMAGE_SEARCH_RRF_K", "60"))
        self.default_rerank = os.getenv("IMAGE_SEARCH_RERANK", "0").strip().lower() in ("1", "true", "yes")

        # Initialize persistent vector database using a versioned model-specific collection
        # (never deletes or overwrites legacy images_collection)
        self.db_path = db_path
        self.chroma_client = chromadb.PersistentClient(path=db_path)
        self.collection_name = self.spec.collection_name
        self.collection = self.chroma_client.get_or_create_collection(
            name=self.collection_name,
            metadata=self.spec.to_metadata(),
        )
        validate_collection_compatibility(self.collection.metadata, self.spec)

        # Initialize persistent SQLite media registry, OCR cache, and FTS5 index
        resolved_registry = registry_path or os.getenv(
            "MEDIA_INDEX_DB_PATH", str(Path(db_path).parent / "media_index.db")
        )
        self.store = MediaStore(resolved_registry)
        self.ocr_service = OCRService()

        # Progress & cancellation state
        self.indexing_count = 0
        self.indexing_total = 0
        self.indexing_failed = 0
        self.indexing_skipped = 0
        self.indexing_deleted = 0
        self.last_throughput = 0.0
        self.last_cancelled = False
        self._cancel_event = threading.Event()

    def reset_cancel(self) -> None:
        """Clear any prior cancellation flag before starting a new indexing job."""
        self._cancel_event.clear()
        self.last_cancelled = False

    def cancel_indexing(self) -> None:
        """Signal the running indexing pipeline to stop gracefully."""
        self._cancel_event.set()

    def _get_spec(self) -> EmbeddingModelSpec:
        spec = getattr(self, "spec", None)
        if spec is not None:
            return spec
        return get_model_spec(getattr(self, "model_name", "clip-ViT-B-32"))

    def _encode_batch(self, items: List[Any]) -> np.ndarray:
        """Encode text or image items using the active backend (or fallback self.model)."""
        backend = getattr(self, "backend", None)
        if backend is not None and items:
            if isinstance(items[0], str):
                return backend.encode_texts(items)
            return backend.encode_images(items)

        try:
            vecs = self.model.encode(items, normalize_embeddings=True)
        except TypeError:
            vecs = self.model.encode(items)
        arr = np.asarray(vecs, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[np.newaxis, :]
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms = np.where(norms > 1e-12, norms, 1.0)
        return arr / norms

    def _encode_text_query(
        self, raw_query: str
    ) -> Tuple[np.ndarray, str, List[str], List[str]]:
        """Build a prompt-ensembled (and negation-aware) query vector."""
        pos_phrase, pos_tokens, neg_tokens = _parse_query(raw_query)

        prompts = [tmpl.format(q=pos_phrase) for tmpl, _ in _PROMPT_TEMPLATES]
        weights = np.array([w for _, w in _PROMPT_TEMPLATES], dtype=np.float32)

        prompt_vecs = self._encode_batch(prompts)
        pos_vec = _l2_normalize((prompt_vecs * weights[:, np.newaxis]).sum(axis=0))

        if neg_tokens:
            neg_phrase = " ".join(neg_tokens)
            neg_prompts = [tmpl.format(q=neg_phrase) for tmpl, _ in _PROMPT_TEMPLATES[:3]]
            neg_vecs = self._encode_batch(neg_prompts)
            neg_vec = _l2_normalize(neg_vecs.mean(axis=0))
            pos_vec = _l2_normalize(pos_vec - 0.35 * neg_vec)

        return pos_vec, pos_phrase, pos_tokens, neg_tokens

    def _build_named_views(
        self,
        img: Image.Image,
        num_views: Optional[int] = None,
        include_flip: bool = False,
    ) -> List[Tuple[str, float, Image.Image]]:
        """Generate named global + regional crop views with weights."""
        target_views = int(num_views if num_views is not None else getattr(self, "num_views", 4))
        w, h = img.size
        max_side = min(max(w, h, 1), 512)
        min_side = min(max(min(w, h), 1), 512)

        global_view = ImageOps.pad(
            img,
            (max_side, max_side),
            method=Image.Resampling.BICUBIC,
            color=(128, 128, 128),
        )
        if target_views <= 1:
            views: List[Tuple[str, float, Image.Image]] = [("global", 1.0, global_view)]
        else:
            center_view = ImageOps.fit(
                img,
                (min_side, min_side),
                method=Image.Resampling.BICUBIC,
                centering=(0.5, 0.5),
            )
            if target_views == 2:
                views = [("global", 0.65, global_view), ("center", 0.35, center_view)]
            else:
                views = [("global", 0.55, global_view), ("center", 0.30, center_view)]
                ratio = max(w, h) / max(1, min(w, h))
                if ratio > 1.25:
                    if w >= h:
                        views.append(
                            (
                                "left",
                                0.15,
                                ImageOps.fit(
                                    img, (min_side, min_side), method=Image.Resampling.BICUBIC, centering=(0.0, 0.5)
                                ),
                            )
                        )
                        views.append(
                            (
                                "right",
                                0.15,
                                ImageOps.fit(
                                    img, (min_side, min_side), method=Image.Resampling.BICUBIC, centering=(1.0, 0.5)
                                ),
                            )
                        )
                    else:
                        views.append(
                            (
                                "top",
                                0.15,
                                ImageOps.fit(
                                    img, (min_side, min_side), method=Image.Resampling.BICUBIC, centering=(0.5, 0.0)
                                ),
                            )
                        )
                        views.append(
                            (
                                "bottom",
                                0.15,
                                ImageOps.fit(
                                    img, (min_side, min_side), method=Image.Resampling.BICUBIC, centering=(0.5, 1.0)
                                ),
                            )
                        )

        if include_flip:
            views.append(("flip", 0.25, ImageOps.mirror(global_view)))

        return views

    def _build_image_views(
        self, img: Image.Image, include_flip: bool = False
    ) -> Tuple[List[Image.Image], List[float]]:
        """Backward-compatible wrapper returning (images, weights)."""
        named = self._build_named_views(img, num_views=4, include_flip=include_flip)
        return [im for _, _, im in named], [w for _, w, _ in named]

    def _encode_images_multiview(
        self, images: List[Image.Image], include_flip: bool = False
    ) -> np.ndarray:
        """Batch-encode multi-view pooled embeddings (used for reverse-search queries)."""
        all_views: List[Image.Image] = []
        slices: List[Tuple[int, int, List[float]]] = []
        for img in images:
            views, weights = self._build_image_views(img, include_flip=include_flip)
            start = len(all_views)
            all_views.extend(views)
            slices.append((start, len(all_views), weights))

        encoded_views = self._encode_batch(all_views)
        pooled = []
        for start, end, weights in slices:
            w_arr = np.asarray(weights, dtype=np.float32)[:, np.newaxis]
            combined = (encoded_views[start:end] * w_arr).sum(axis=0)
            pooled.append(_l2_normalize(combined))
        return np.vstack(pooled)

    def _extract_exif_year(self, img: Image.Image) -> str:
        return extract_exif_year(img)

    def _delete_vectors_for_media(self, media_ids: List[str]) -> None:
        if not media_ids:
            return
        for mid in media_ids:
            try:
                self.collection.delete(where={"media_id": mid})
            except Exception:
                pass
        # Also remove any legacy IDs keyed by exact media_id
        try:
            self.collection.delete(ids=media_ids)
        except Exception:
            pass

    def clear_database(self) -> int:
        """Delete and recreate the active versioned collection and SQLite registry/FTS5."""
        store = getattr(self, "store", None)
        previous = store.count() if store is not None else self.collection.count()
        self.chroma_client.delete_collection(name=self.collection.name)
        self.collection = self.chroma_client.get_or_create_collection(
            name=self.collection.name,
            metadata=self._get_spec().to_metadata(),
        )
        if store is not None:
            store.clear_all(clear_ocr_cache=False)
        self.indexing_count = 0
        self.indexing_total = 0
        self.indexing_failed = 0
        self.indexing_skipped = 0
        self.indexing_deleted = 0
        return previous

    def get_indexed_folders(self) -> List[Dict[str, Any]]:
        """Summarize indexed parent directories and unique media counts."""
        store = getattr(self, "store", None)
        if store is not None:
            return store.get_indexed_folders()
        if self.collection.count() == 0:
            return []
        data = self.collection.get(include=["metadatas"])
        counts: Counter[str] = Counter()
        seen: Set[str] = set()
        for meta in data.get("metadatas") or []:
            raw_path = (meta or {}).get("path")
            mid = (meta or {}).get("media_id") or raw_path
            if raw_path and mid not in seen:
                seen.add(mid)
                counts[str(Path(raw_path).parent)] += 1
        return [
            {"folder": folder, "count": count}
            for folder, count in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0].lower()))
        ]

    def check_consistency(self) -> Dict[str, Any]:
        """Run consistency check across registry, FTS5 index, and vector collection."""
        data = self.collection.get(include=["metadatas"])
        vector_media_ids: Set[str] = set()
        for item_id, meta in zip(data.get("ids") or [], data.get("metadatas") or []):
            mid = (meta or {}).get("media_id")
            vector_media_ids.add(str(mid) if mid else str(item_id).split("::", 1)[0])
        return self.store.check_consistency(vector_media_ids)

    def repair_consistency(self) -> Dict[str, Any]:
        """Repair drift across registry, FTS5 index, and active versioned vector collection.

        Never touches legacy collections (e.g. images_collection).
        """
        data = self.collection.get(include=["metadatas"])
        vector_media_ids: Set[str] = set()
        for item_id, meta in zip(data.get("ids") or [], data.get("metadatas") or []):
            mid = (meta or {}).get("media_id")
            vector_media_ids.add(str(mid) if mid else str(item_id).split("::", 1)[0])

        report = self.store.repair_consistency(vector_media_ids)
        orphaned_vec_ids = report.pop("orphaned_vector_ids", [])
        if orphaned_vec_ids:
            self._delete_vectors_for_media(orphaned_vec_ids)
        report["removed_orphaned_vectors"] = len(orphaned_vec_ids)
        report["post_check"] = self.check_consistency()
        return report

    def list_legacy_collections(self) -> List[str]:
        """List any pre-existing legacy collections left untouched during migration."""
        names = [c.name if hasattr(c, "name") else str(c) for c in self.chroma_client.list_collections()]
        return [n for n in names if n == LEGACY_COLLECTION_NAME or n != self.collection.name]

    def index_directory(
        self,
        directory_path: str,
        skip_ocr: bool = False,
        replace_existing: bool = False,
        reset_cancel: bool = True,
    ) -> Tuple[int, int]:
        """
        Incrementally scan a directory, storing independent global/regional view embeddings,
        persistent registry metadata, independent OCR cache, and FTS5 index entries.
        Returns (processed_count, failed_count).
        """
        if reset_cancel:
            self._cancel_event.clear()
            self.last_cancelled = False
        spec = self._get_spec()

        if replace_existing:
            self.clear_database()

        raw_paths: List[str] = []

        def _on_walk_error(err: Exception) -> None:
            print(f"Skipping unreadable path during scan: {err}")

        for root, _, files in os.walk(directory_path, onerror=_on_walk_error):
            for file in files:
                if os.path.splitext(file)[1].lower() in SUPPORTED_EXTENSIONS:
                    raw_paths.append(os.path.join(root, file))

        plan = self.store.plan_incremental_sync(
            directory=directory_path,
            discovered_paths=raw_paths,
            model_id=spec.model_id,
            model_revision=spec.revision,
            preprocessing_version=spec.preprocessing_version,
            view_count=self.num_views,
            skip_ocr=skip_ocr,
            detect_deletions=not replace_existing,
        )

        run_id = self.store.start_run(str(Path(directory_path).resolve()), spec.model_id)
        progress = PipelineProgress(
            phase="planning",
            total=len(plan.to_index),
            skipped=len(plan.unchanged),
            deleted=len(plan.deleted_ids),
            started_at=time.perf_counter(),
        )
        self.indexing_total = len(plan.to_index)
        self.indexing_count = 0
        self.indexing_failed = 0
        self.indexing_skipped = len(plan.unchanged)
        self.indexing_deleted = len(plan.deleted_ids)

        if plan.deleted_ids:
            self._delete_vectors_for_media(plan.deleted_ids)
            self.store.delete_media(plan.deleted_ids)

        def _prepare(path: str) -> PreparedItem:
            canon = str(Path(path).resolve())
            st = os.stat(canon)
            content_hash = compute_content_hash(canon)
            media_id = stable_media_id(canon)
            with Image.open(canon) as raw_img:
                year = extract_exif_year(raw_img)
                img = ImageOps.exif_transpose(raw_img).convert("RGB")
                img.load()
            w, h = img.size
            views = self._build_named_views(img, num_views=self.num_views, include_flip=False)
            return PreparedItem(
                canonical_path=canon,
                media_id=media_id,
                file_size=int(st.st_size),
                mtime_ns=int(st.st_mtime_ns),
                content_hash=content_hash,
                width=int(w),
                height=int(h),
                aspect_ratio=round(w / max(1, h), 3),
                year=year,
                views=views,
            )

        def _ocr(canon_path: str, content_hash: str) -> Tuple[str, str]:
            cached = self.store.get_ocr_cache(content_hash)
            if cached is not None:
                return cached, "done"
            text = self.ocr_service.extract_text(canon_path)
            self.store.set_ocr_cache(content_hash, text)
            return text, "done"

        def _embed_and_store(batch_items: List[PreparedItem], wait_ocr) -> None:
            flat_images: List[Image.Image] = []
            view_records: List[Tuple[PreparedItem, str, float]] = []
            for item in batch_items:
                for view_name, weight, view_img in item.views:
                    flat_images.append(view_img)
                    view_records.append((item, view_name, weight))

            embeddings = self._encode_batch(flat_images)
            wait_ocr()

            # Remove stale views for re-indexed media IDs so view counts never drift
            self._delete_vectors_for_media([item.media_id for item in batch_items])

            ids: List[str] = []
            metadatas: List[Dict[str, Any]] = []
            for (item, view_name, weight), emb in zip(view_records, embeddings):
                ids.append(f"{item.media_id}::{view_name}")
                metadatas.append(
                    {
                        "media_id": item.media_id,
                        "view_type": view_name,
                        "view_weight": float(weight),
                        "path": item.canonical_path,
                        "year": item.year,
                        "aspect_ratio": float(item.aspect_ratio),
                        "model_id": spec.model_id,
                        "model_revision": spec.revision,
                        "preprocessing_version": str(spec.preprocessing_version),
                        "embedding_dim": int(spec.dimension),
                    }
                )

            self.collection.upsert(
                ids=ids,
                embeddings=embeddings.tolist(),
                metadatas=metadatas,
            )

            for item in batch_items:
                self.store.upsert_media(
                    media_id=item.media_id,
                    canonical_path=item.canonical_path,
                    file_size=item.file_size,
                    mtime_ns=item.mtime_ns,
                    content_hash=item.content_hash,
                    width=item.width,
                    height=item.height,
                    aspect_ratio=item.aspect_ratio,
                    year=item.year,
                    model_id=spec.model_id,
                    model_revision=spec.revision,
                    preprocessing_version=spec.preprocessing_version,
                    embedding_dim=spec.dimension,
                    view_count=self.num_views,
                    ocr_text=item.ocr_text,
                    ocr_status=item.ocr_status if not skip_ocr else "skipped",
                    index_status="indexed",
                )

            self.indexing_count += len(batch_items)

        batch_size = choose_batch_size(view_count=self.num_views, has_cuda=_has_cuda())
        try:
            run_prefetched_pipeline(
                plan.to_index,
                batch_size=batch_size,
                queue_size=2,
                decode_workers=min(4, os.cpu_count() or 2),
                ocr_workers=min(2, os.cpu_count() or 2),
                skip_ocr=skip_ocr,
                prepare_fn=_prepare,
                ocr_fn=_ocr,
                embed_and_store_fn=_embed_and_store,
                cancel_event=self._cancel_event,
                progress=progress,
            )
            progress.finished_at = time.perf_counter()
            self.indexing_failed = progress.failed
            self.last_throughput = progress.throughput_img_per_s
            self.last_cancelled = progress.cancelled
            status = "cancelled" if progress.cancelled else "completed"
            self.store.finish_run(
                run_id,
                status=status,
                processed=progress.processed,
                skipped=progress.skipped,
                failed=progress.failed,
                deleted=progress.deleted,
            )
        except Exception:
            progress.finished_at = time.perf_counter()
            self.store.finish_run(
                run_id,
                status="failed",
                processed=progress.processed,
                skipped=progress.skipped,
                failed=progress.failed,
                deleted=progress.deleted,
            )
            raise

        return progress.processed, progress.failed

    def _matching_ids_for_folder(
        self, folder_filter: str, where_clause: Optional[Dict[str, Any]]
    ) -> List[str]:
        target = Path(folder_filter).expanduser().resolve()
        matched = self.collection.get(where=where_clause, include=["metadatas"])
        ids = matched.get("ids") or []
        metadatas = matched.get("metadatas") or []
        matching_ids: List[str] = []
        for item_id, meta in zip(ids, metadatas):
            raw_path = (meta or {}).get("path")
            if not raw_path:
                continue
            try:
                resolved = Path(raw_path).resolve()
            except (OSError, RuntimeError):
                continue
            if resolved == target or target in resolved.parents:
                matching_ids.append(item_id)
        return matching_ids

    def _query_views(
        self,
        query_vec: np.ndarray,
        candidate_views_k: int,
        year_filter: str,
        folder_filter: str,
        excluded_media_ids: Set[str],
    ) -> List[Dict[str, Any]]:
        """Retrieve vector candidates across views and aggregate/deduplicate at media level."""
        total = self.collection.count()
        if total == 0:
            return []

        clean_year = year_filter.strip() if year_filter else ""
        where_clause: Optional[Dict[str, Any]] = {"year": clean_year} if clean_year else None
        clean_folder = folder_filter.strip() if folder_filter else ""

        store = getattr(self, "store", None)
        eligible_media_ids: Optional[List[str]] = None
        if store is not None and (clean_folder or clean_year):
            eligible_media_ids = store.get_eligible_media_ids(clean_year, clean_folder)
            if not eligible_media_ids:
                return []
            if len(eligible_media_ids) == 1:
                where_clause = {"media_id": eligible_media_ids[0]}
            else:
                where_clause = {"media_id": {"$in": eligible_media_ids}}
        elif clean_folder:
            folder_ids = self._matching_ids_for_folder(clean_folder, where_clause)
            if not folder_ids:
                return []
            query_kwargs = {
                "query_embeddings": [query_vec.tolist()],
                "n_results": min(candidate_views_k, len(folder_ids)),
                "ids": folder_ids,
                "include": ["metadatas", "distances"],
            }
            raw = self.collection.query(**query_kwargs)
            return self._aggregate_views(raw, excluded_media_ids)

        n_results = min(max(1, candidate_views_k), total)
        if eligible_media_ids is not None:
            n_results = min(total, max(1, min(candidate_views_k, len(eligible_media_ids) * max(1, getattr(self, "num_views", 2)))))
        elif where_clause is not None:
            matched = self.collection.get(where=where_clause, include=[])
            matched_count = len(matched.get("ids") or [])
            if matched_count == 0:
                return []
            n_results = min(n_results, matched_count)

        raw = self.collection.query(
            query_embeddings=[query_vec.tolist()],
            n_results=n_results,
            where=where_clause,
            include=["metadatas", "distances"],
        )
        return self._aggregate_views(raw, excluded_media_ids)

    def _aggregate_views(
        self, raw: Dict[str, Any], excluded_media_ids: Set[str]
    ) -> List[Dict[str, Any]]:
        ids_list = raw.get("ids") or []
        if not ids_list or not ids_list[0]:
            return []

        agg_mode = getattr(self, "view_aggregation", "max")
        grouped: Dict[str, Dict[str, Any]] = {}

        for i in range(len(ids_list[0])):
            meta = raw["metadatas"][0][i] or {}
            media_id = str(meta.get("media_id") or meta.get("path") or ids_list[0][i])
            if media_id in excluded_media_ids:
                continue
            sim = max(0.0, 1.0 - float(raw["distances"][0][i]))
            weight = float(meta.get("view_weight") or 1.0)
            entry = grouped.get(media_id)
            if entry is None:
                grouped[media_id] = {
                    "media_id": media_id,
                    "path": meta.get("path", ""),
                    "year": meta.get("year", ""),
                    "aspect_ratio": meta.get("aspect_ratio"),
                    "ocr_text": meta.get("ocr_text", "") or "",
                    "max_sim": sim,
                    "weighted_sum": sim * weight,
                    "weight_total": weight,
                    "best_view": meta.get("view_type", "global"),
                    "view_hits": 1,
                }
            else:
                if sim > entry["max_sim"]:
                    entry["max_sim"] = sim
                    entry["best_view"] = meta.get("view_type", "global")
                entry["weighted_sum"] += sim * weight
                entry["weight_total"] += weight
                entry["view_hits"] += 1

        results: List[Dict[str, Any]] = []
        for entry in grouped.values():
            if agg_mode == "weighted" and entry["weight_total"] > 0:
                score = entry["weighted_sum"] / entry["weight_total"]
            else:
                score = entry["max_sim"]
            entry["vector_sim"] = float(score)
            results.append(entry)

        results.sort(key=lambda x: x["vector_sim"], reverse=True)
        return results

    def _rerank_candidates(
        self,
        candidates: List[Dict[str, Any]],
        query_vec: np.ndarray,
        query_aspect: Optional[float] = None,
        limit: int = 40,
    ) -> List[Dict[str, Any]]:
        """Optional second-stage exact multi-view visual reranker over top 30-50 candidates."""
        head = candidates[:limit]
        tail = candidates[limit:]
        if not head:
            return candidates

        media_ids = [c["media_id"] for c in head]
        fetched = self.collection.get(
            where={"media_id": {"$in": media_ids}} if len(media_ids) > 1 else {"media_id": media_ids[0]},
            include=["embeddings", "metadatas"],
        )
        embs = fetched.get("embeddings")
        metas = fetched.get("metadatas") or []
        per_media_sims: Dict[str, List[float]] = {}
        if embs is not None:
            for meta, emb in zip(metas, embs):
                if not meta:
                    continue
                mid = str(meta.get("media_id") or "")
                vec = np.asarray(emb, dtype=np.float32)
                if vec.shape == query_vec.shape:
                    sim = float(np.dot(query_vec, _l2_normalize(vec)))
                    per_media_sims.setdefault(mid, []).append(max(0.0, sim))

        for item in head:
            sims = per_media_sims.get(item["media_id"])
            if sims:
                # Blend max view similarity with mean view agreement for higher top-rank precision
                exact_score = 0.7 * max(sims) + 0.3 * float(np.mean(sims))
                item["rerank_sim"] = exact_score
            else:
                item["rerank_sim"] = item.get("vector_sim", 0.0)
            if query_aspect and isinstance(item.get("aspect_ratio"), (int, float)) and item["aspect_ratio"] > 0:
                diff = abs(math.log(max(query_aspect, 1e-3) / max(float(item["aspect_ratio"]), 1e-3)))
                item["rerank_sim"] += max(0.0, 0.03 * (1.0 - min(1.0, diff / 0.7)))

        head.sort(key=lambda x: (x["rerank_sim"], x["score"]), reverse=True)
        return head + tail

    def _lexical_scores(
        self,
        pos_phrase: str,
        pos_tokens: List[str],
        neg_tokens: List[str],
        meta: Dict[str, Any],
        folder_filter: str = "",
    ) -> Tuple[float, float, float]:
        """Compute normalized OCR match, filename/path match, and negation penalty (legacy helper)."""
        ocr_text = meta.get("ocr_text", "") or ""
        path_str = meta.get("path", "") or ""
        phrase_lower = pos_phrase.lower()

        ocr_score = 0.0
        ocr_lower = ocr_text.lower()
        ocr_token_list = _tokenize(ocr_text, drop_stopwords=False)
        ocr_tokens = set(ocr_token_list)
        ocr_norm_phrase = " ".join(ocr_token_list)
        query_norm_phrase = " ".join(_tokenize(pos_phrase, drop_stopwords=False))
        if pos_phrase and (
            phrase_lower in ocr_lower or (query_norm_phrase and query_norm_phrase in ocr_norm_phrase)
        ):
            ocr_score = 1.0
        elif pos_tokens and ocr_tokens:
            hits = sum(1 for tok in pos_tokens if tok in ocr_tokens)
            if hits > 0:
                coverage = hits / len(pos_tokens)
                length_damp = 1.0 / (1.0 + 0.15 * max(0.0, math.log1p(len(ocr_tokens)) - 3.0))
                ocr_score = min(0.85, coverage * length_damp)

        path_score = 0.0
        path_obj = Path(path_str) if path_str else None
        stem_token_list = _tokenize(path_obj.stem, drop_stopwords=False) if path_obj else []
        stem_tokens = set(stem_token_list)
        parent_name = path_obj.parent.name if path_obj else ""
        if folder_filter and Path(folder_filter).name.lower() == parent_name.lower():
            parent_tokens: Set[str] = set()
        else:
            parent_tokens = set(_tokenize(parent_name, drop_stopwords=False))

        stem_lower = path_obj.stem.lower() if path_obj else ""
        stem_norm_phrase = " ".join(stem_token_list)
        if pos_phrase and stem_lower and (
            phrase_lower in stem_lower or (query_norm_phrase and query_norm_phrase in stem_norm_phrase)
        ):
            path_score = 1.0
        elif pos_tokens:
            stem_hits = sum(1 for tok in pos_tokens if tok in stem_tokens)
            parent_hits = sum(1 for tok in pos_tokens if tok in parent_tokens and tok not in stem_tokens)
            weighted_hits = stem_hits + 0.4 * parent_hits
            if weighted_hits > 0:
                path_score = min(0.9, weighted_hits / len(pos_tokens))

        neg_penalty = 0.0
        if neg_tokens:
            combined_tokens = ocr_tokens | stem_tokens | parent_tokens
            if any(tok in combined_tokens for tok in neg_tokens):
                neg_penalty = 0.25

        return ocr_score, path_score, neg_penalty

    def _legacy_hybrid_search(
        self,
        query_vec: np.ndarray,
        pos_phrase: str,
        pos_tokens: List[str],
        neg_tokens: List[str],
        top_k: int,
        year_filter: str,
        folder_filter: str,
    ) -> List[Dict[str, Any]]:
        """Fallback path only for tests instantiating ImageSearchEngine without MediaStore."""
        vec_cands = self._query_views(
            query_vec, max(top_k * 5, 80), year_filter, folder_filter, set()
        )
        output: List[Dict[str, Any]] = []
        for entry in vec_cands:
            ocr_score, path_score, neg_penalty = self._lexical_scores(
                pos_phrase, pos_tokens, neg_tokens, entry, folder_filter
            )
            reasons = ["Visual"]
            if ocr_score > 0:
                reasons.append("OCR")
            if path_score > 0:
                reasons.append("Filename")
            score = entry["vector_sim"] + 0.18 * ocr_score + 0.14 * path_score - neg_penalty
            output.append(
                {
                    "path": entry["path"],
                    "score": float(max(0.0, min(1.0, score))),
                    "ocr_text": entry.get("ocr_text", ""),
                    "year": entry.get("year", ""),
                    "match_reasons": reasons,
                }
            )
        output.sort(key=lambda x: x["score"], reverse=True)
        return output[:top_k]

    def search(
        self,
        query: str,
        top_k: int = 5,
        year_filter: str = "",
        folder_filter: str = "",
        retrieval_mode: Optional[str] = None,
        rerank: Optional[bool] = None,
    ) -> List[Dict[str, Any]]:
        """
        Scalable hybrid retrieval: independent ChromaDB multi-view vector search +
        SQLite FTS5 BM25 lexical search fused with Reciprocal Rank Fusion (RRF).
        """
        clean_query = query.strip()
        if not clean_query or self.collection.count() == 0:
            return []

        query_vec, pos_phrase, pos_tokens, neg_tokens = self._encode_text_query(clean_query)
        store = getattr(self, "store", None)
        if store is None:
            return self._legacy_hybrid_search(
                query_vec, pos_phrase, pos_tokens, neg_tokens, top_k, year_filter, folder_filter
            )

        mode = (retrieval_mode or getattr(self, "retrieval_mode", "rrf")).strip().lower()
        do_rerank = getattr(self, "default_rerank", False) if rerank is None else bool(rerank)
        rrf_k = int(getattr(self, "rrf_k", 60))

        # Exclude negated terms via SQLite FTS5 (no full-collection metadata scan)
        excluded_ids = store.get_excluded_media_ids(neg_tokens) if neg_tokens else set()

        # 1a. Independent vector candidate retrieval (across views, aggregated per media_id)
        num_views = max(1, int(getattr(self, "num_views", 2)))
        vec_cands = self._query_views(
            query_vec=query_vec,
            candidate_views_k=max(top_k * num_views * 4, 80),
            year_filter=year_filter,
            folder_filter=folder_filter,
            excluded_media_ids=excluded_ids,
        )

        # 1b. Independent SQLite FTS5 BM25 lexical candidate retrieval
        lex_cands: List[Dict[str, Any]] = []
        if mode != "vector" and pos_tokens:
            lex_cands = store.search_fts(
                pos_tokens=pos_tokens,
                neg_tokens=neg_tokens,
                year_filter=year_filter,
                folder_filter=folder_filter,
                limit=max(top_k * 3, 60),
            )

        vec_rank_map = {c["media_id"]: (idx + 1, c) for idx, c in enumerate(vec_cands)}
        lex_rank_map = {c["media_id"]: (idx + 1, c) for idx, c in enumerate(lex_cands)}
        all_ids = list(dict.fromkeys([*vec_rank_map.keys(), *lex_rank_map.keys()]))
        if not all_ids:
            return []

        registry_meta = store.get_media_by_ids(all_ids)
        w_vec, w_lex = 1.0, 0.85
        max_rrf = (w_vec / (rrf_k + 1)) + (w_lex / (rrf_k + 1))

        fused: List[Dict[str, Any]] = []
        for mid in all_ids:
            if mid in excluded_ids:
                continue
            v_info = vec_rank_map.get(mid)
            l_info = lex_rank_map.get(mid)
            rmeta = registry_meta.get(mid, {})
            path_str = rmeta.get("canonical_path") or (v_info[1]["path"] if v_info else l_info[1]["path"])
            ocr_text = rmeta.get("ocr_text") if mid in registry_meta else (l_info[1]["ocr_text"] if l_info else "")
            year = rmeta.get("year", "") if mid in registry_meta else (v_info[1]["year"] if v_info else l_info[1]["year"])
            aspect = rmeta.get("aspect_ratio") if mid in registry_meta else (v_info[1].get("aspect_ratio") if v_info else None)

            reasons: List[str] = []
            vec_rank = v_info[0] if v_info else None
            lex_rank = l_info[0] if l_info else None
            vec_sim = float(v_info[1]["vector_sim"]) if v_info else 0.0
            if v_info:
                reasons.append("Visual")
            if l_info:
                stem_toks = set(_tokenize(Path(path_str).stem, drop_stopwords=False))
                if any(t in stem_toks for t in pos_tokens):
                    reasons.append("Filename")
                if ocr_text and any(t in set(_tokenize(ocr_text, drop_stopwords=False)) for t in pos_tokens):
                    reasons.append("OCR")
                if len(reasons) == (1 if v_info else 0):
                    reasons.append("Text")

            if mode == "vector":
                score = max(0.0, min(1.0, vec_sim))
            elif mode == "weighted":
                v_norm = 1.0 / (1.0 + 0.08 * (vec_rank - 1)) if vec_rank is not None else 0.0
                l_norm = 1.0 / (1.0 + 0.08 * (lex_rank - 1)) if lex_rank is not None else 0.0
                score = (w_vec * v_norm + w_lex * l_norm) / (w_vec + w_lex)
            else:
                rrf_val = 0.0
                if vec_rank is not None:
                    rrf_val += w_vec / (rrf_k + vec_rank)
                if lex_rank is not None:
                    rrf_val += w_lex / (rrf_k + lex_rank)
                score = rrf_val / max_rrf

            fused.append(
                {
                    "media_id": mid,
                    "path": path_str,
                    "score": float(max(0.0, min(1.0, score))),
                    "ocr_text": ocr_text or "",
                    "year": year or "",
                    "aspect_ratio": aspect,
                    "vector_sim": round(vec_sim, 4),
                    "match_reasons": reasons,
                    "score_details": {
                        "fusion_mode": mode,
                        "vector_rank": vec_rank,
                        "lexical_rank": lex_rank,
                        "vector_sim": round(vec_sim, 4),
                        "best_view": v_info[1].get("best_view") if v_info else None,
                    },
                }
            )

        fused.sort(key=lambda x: x["score"], reverse=True)
        if do_rerank:
            fused = self._rerank_candidates(fused, query_vec=query_vec, limit=40)

        return [
            {
                "path": item["path"],
                "score": item["score"],
                "ocr_text": item["ocr_text"],
                "year": item["year"],
                "match_reasons": item["match_reasons"],
                "score_details": item["score_details"],
            }
            for item in fused[:top_k]
        ]

    def search_by_image(
        self,
        image: Image.Image,
        top_k: int = 5,
        year_filter: str = "",
        folder_filter: str = "",
        rerank: Optional[bool] = None,
    ) -> List[Dict[str, Any]]:
        """Search for visually similar images using multi-view + flip TTA embeddings."""
        if self.collection.count() == 0:
            return []

        w, h = image.size
        query_aspect = w / max(1, h)
        query_vec = self._encode_images_multiview([image], include_flip=True)[0]
        num_views = max(1, int(getattr(self, "num_views", 2)))
        cands = self._query_views(
            query_vec=query_vec,
            candidate_views_k=max(top_k * num_views * 4, 60),
            year_filter=year_filter,
            folder_filter=folder_filter,
            excluded_media_ids=set(),
        )

        store = getattr(self, "store", None)
        reg_meta = store.get_media_by_ids([c["media_id"] for c in cands]) if (store and cands) else {}
        for item in cands:
            rmeta = reg_meta.get(item["media_id"], {})
            stored_ratio = rmeta.get("aspect_ratio") if rmeta else item.get("aspect_ratio")
            aspect_bonus = 0.0
            if query_aspect and isinstance(stored_ratio, (int, float)) and stored_ratio > 0:
                diff = abs(math.log(max(query_aspect, 1e-3) / max(float(stored_ratio), 1e-3)))
                aspect_bonus = max(0.0, 0.04 * (1.0 - min(1.0, diff / 0.7)))
            item["score"] = float(max(0.0, min(1.0, item["vector_sim"] + aspect_bonus)))
            item["path"] = rmeta.get("canonical_path") or item["path"]
            item["ocr_text"] = rmeta.get("ocr_text") if rmeta else item.get("ocr_text", "")
            item["year"] = rmeta.get("year", "") if rmeta else item.get("year", "")

        cands.sort(key=lambda x: x["score"], reverse=True)
        do_rerank = getattr(self, "default_rerank", False) if rerank is None else bool(rerank)
        if do_rerank:
            cands = self._rerank_candidates(cands, query_vec=query_vec, query_aspect=query_aspect, limit=40)

        return [
            {
                "path": item["path"],
                "score": item["score"],
                "ocr_text": item.get("ocr_text", ""),
                "year": item.get("year", ""),
                "match_reasons": ["Visual"],
            }
            for item in cands[:top_k]
        ]
