from collections import Counter
import math
import os
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Tuple

import chromadb
import numpy as np
from PIL import ExifTags, Image, ImageOps
from pillow_heif import register_heif_opener
from sentence_transformers import SentenceTransformer

from ocr_service import OCRService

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


class ImageSearchEngine:
    def __init__(self, model_name: Optional[str] = None, db_path: str = "./chroma_db"):
        resolved_model = model_name or os.getenv("IMAGE_SEARCH_MODEL", "clip-ViT-B-32")
        self.model_name = resolved_model
        self.model = self._load_model(resolved_model)

        # Initialize persistent vector database
        self.chroma_client = chromadb.PersistentClient(path=db_path)
        self.collection = self.chroma_client.get_or_create_collection(
            name="images_collection",
            metadata={"hnsw:space": "cosine"},
        )

        self.ocr_service = OCRService()
        self.indexing_count = 0
        self.indexing_total = 0
        self.indexing_failed = 0

    def _load_model(self, model_name: str) -> SentenceTransformer:
        """Load cached model locally first to avoid network timeouts when offline."""
        try:
            return SentenceTransformer(model_name, local_files_only=True)
        except Exception:
            return SentenceTransformer(model_name)

    def _encode_batch(self, items: List[Any]) -> np.ndarray:
        """Encode text or image items into L2-normalized float32 embeddings."""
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

    def _encode_text_query(self, raw_query: str) -> Tuple[np.ndarray, str, List[str], List[str]]:
        """Build a prompt-ensembled (and negation-aware) CLIP query vector."""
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

    def _build_image_views(
        self, img: Image.Image, include_flip: bool = False
    ) -> Tuple[List[Image.Image], List[float]]:
        """Generate aspect-preserving global + smart crop views for stronger CLIP features."""
        w, h = img.size
        max_side = min(max(w, h, 1), 512)
        min_side = min(max(min(w, h), 1), 512)

        global_view = ImageOps.pad(
            img,
            (max_side, max_side),
            method=Image.Resampling.BICUBIC,
            color=(128, 128, 128),
        )
        center_view = ImageOps.fit(
            img,
            (min_side, min_side),
            method=Image.Resampling.BICUBIC,
            centering=(0.5, 0.5),
        )

        views = [global_view, center_view]
        weights = [0.55, 0.30]

        ratio = max(w, h) / max(1, min(w, h))
        if ratio > 1.25:
            if w >= h:
                views.append(
                    ImageOps.fit(img, (min_side, min_side), method=Image.Resampling.BICUBIC, centering=(0.0, 0.5))
                )
                views.append(
                    ImageOps.fit(img, (min_side, min_side), method=Image.Resampling.BICUBIC, centering=(1.0, 0.5))
                )
            else:
                views.append(
                    ImageOps.fit(img, (min_side, min_side), method=Image.Resampling.BICUBIC, centering=(0.5, 0.0))
                )
                views.append(
                    ImageOps.fit(img, (min_side, min_side), method=Image.Resampling.BICUBIC, centering=(0.5, 1.0))
                )
            weights.extend([0.15, 0.15])

        if include_flip:
            views.append(ImageOps.mirror(global_view))
            weights.append(0.25)

        return views, weights

    def _encode_images_multiview(
        self, images: List[Image.Image], include_flip: bool = False
    ) -> np.ndarray:
        """Batch-encode multi-view embeddings and L2-normalize each image representation."""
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
        """Extract the capture year from EXIF metadata, prioritizing DateTimeOriginal."""
        try:
            exif = img.getexif()
            if not exif:
                return ""

            tag_map = {}
            for tag_id, value in exif.items():
                tag = ExifTags.TAGS.get(tag_id, tag_id)
                tag_map[tag] = value

            for key in ("DateTimeOriginal", "DateTimeDigitized", "DateTime"):
                value = tag_map.get(key)
                if isinstance(value, str) and len(value) >= 4 and value[:4].isdigit():
                    return value[:4]
        except Exception:
            pass
        return ""

    def clear_database(self) -> int:
        """Delete and recreate the ChromaDB collection, returning previous record count."""
        previous = self.collection.count()
        self.chroma_client.delete_collection(name="images_collection")
        self.collection = self.chroma_client.get_or_create_collection(
            name="images_collection",
            metadata={"hnsw:space": "cosine"},
        )
        self.indexing_count = 0
        self.indexing_total = 0
        self.indexing_failed = 0
        return previous

    def get_indexed_folders(self) -> List[Dict[str, Any]]:
        """Summarize indexed parent directories and image counts."""
        if self.collection.count() == 0:
            return []
        data = self.collection.get(include=["metadatas"])
        counts: Counter[str] = Counter()
        for meta in data.get("metadatas") or []:
            raw_path = (meta or {}).get("path")
            if raw_path:
                counts[str(Path(raw_path).parent)] += 1
        return [
            {"folder": folder, "count": count}
            for folder, count in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0].lower()))
        ]

    def index_directory(
        self, directory_path: str, skip_ocr: bool = False, replace_existing: bool = False
    ) -> Tuple[int, int]:
        """
        Scan a directory for images, generate multi-view CLIP embeddings, extract EXIF/OCR,
        and upsert into ChromaDB. Returns (processed_count, failed_count).
        """
        if replace_existing:
            self.clear_database()

        raw_paths: List[str] = []

        def _on_walk_error(err):
            print(f"Skipping unreadable path during scan: {err}")

        for root, _, files in os.walk(directory_path, onerror=_on_walk_error):
            for file in files:
                ext = os.path.splitext(file)[1].lower()
                if ext in SUPPORTED_EXTENSIONS:
                    raw_paths.append(os.path.join(root, file))

        print(f"Found {len(raw_paths)} potential images. Indexing to DB...")

        self.indexing_total = len(raw_paths)
        self.indexing_count = 0
        self.indexing_failed = 0
        batch_size = 32

        for i in range(0, len(raw_paths), batch_size):
            batch_paths = raw_paths[i : i + batch_size]

            valid_images: List[Image.Image] = []
            valid_paths: List[str] = []
            valid_metadatas: List[Dict[str, Any]] = []

            for img_path in batch_paths:
                try:
                    with Image.open(img_path) as raw_img:
                        year = self._extract_exif_year(raw_img)
                        img = ImageOps.exif_transpose(raw_img).convert("RGB")
                        img.load()

                    width, height = img.size
                    text = ""
                    if not skip_ocr:
                        text = self.ocr_service.extract_text(img_path)

                    valid_images.append(img)
                    valid_paths.append(img_path)
                    valid_metadatas.append(
                        {
                            "path": img_path,
                            "ocr_text": text,
                            "year": year,
                            "width": int(width),
                            "height": int(height),
                            "aspect_ratio": round(width / max(1, height), 3),
                        }
                    )
                    self.indexing_count += 1
                except Exception as e:
                    self.indexing_failed += 1
                    print(f"Error loading {img_path}: {e}")

            if valid_images:
                embeddings = self._encode_images_multiview(valid_images)
                self.collection.upsert(
                    ids=valid_paths,
                    embeddings=embeddings.tolist(),
                    metadatas=valid_metadatas,
                )

        processed = self.indexing_count
        failed = self.indexing_failed
        print(f"Indexing complete. Processed {processed} files ({failed} failed).")
        return processed, failed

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

    def _query_collection(
        self,
        query_embedding: np.ndarray,
        top_k: int,
        year_filter: str,
        folder_filter: str = "",
    ) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]], Optional[List[str]]]:
        """Run a ChromaDB vector query safely with n_results clamped to available items."""
        total = self.collection.count()
        if total == 0:
            return {"ids": [[]], "distances": [[]], "metadatas": [[]]}, None, None

        clean_year = year_filter.strip() if year_filter else ""
        where_clause = {"year": clean_year} if clean_year else None
        clean_folder = folder_filter.strip() if folder_filter else ""

        n_results = min(max(1, top_k), total)
        matching_ids = None
        if clean_folder:
            matching_ids = self._matching_ids_for_folder(clean_folder, where_clause)
            if not matching_ids:
                return {"ids": [[]], "distances": [[]], "metadatas": [[]]}, where_clause, []
            n_results = min(n_results, len(matching_ids))
        elif where_clause:
            # Clamp to matching records so HNSW doesn't error when filtered subset < top_k
            matched = self.collection.get(where=where_clause, include=[])
            matched_count = len(matched.get("ids", []))
            if matched_count == 0:
                return {"ids": [[]], "distances": [[]], "metadatas": [[]]}, where_clause, None
            n_results = min(n_results, matched_count)

        query_kwargs: Dict[str, Any] = {
            "query_embeddings": [query_embedding.tolist()],
            "n_results": n_results,
            "where": where_clause,
        }
        if matching_ids is not None:
            query_kwargs["ids"] = matching_ids

        return self.collection.query(**query_kwargs), where_clause, matching_ids

    def _lexical_scores(
        self,
        pos_phrase: str,
        pos_tokens: List[str],
        neg_tokens: List[str],
        meta: Dict[str, Any],
        folder_filter: str = "",
    ) -> Tuple[float, float, float]:
        """Compute normalized OCR match, filename/path match, and negation penalty."""
        ocr_text = meta.get("ocr_text", "") or ""
        path_str = meta.get("path", "") or ""
        phrase_lower = pos_phrase.lower()

        # 1. OCR score
        ocr_score = 0.0
        ocr_lower = ocr_text.lower()
        ocr_token_list = _tokenize(ocr_text, drop_stopwords=False)
        ocr_tokens = set(ocr_token_list)
        ocr_norm_phrase = " ".join(ocr_token_list)
        query_norm_phrase = " ".join(_tokenize(pos_phrase, drop_stopwords=False))
        if pos_phrase and (phrase_lower in ocr_lower or (query_norm_phrase and query_norm_phrase in ocr_norm_phrase)):
            ocr_score = 1.0
        elif pos_tokens and ocr_tokens:
            hits = sum(1 for tok in pos_tokens if tok in ocr_tokens)
            if hits > 0:
                coverage = hits / len(pos_tokens)
                length_damp = 1.0 / (1.0 + 0.15 * max(0.0, math.log1p(len(ocr_tokens)) - 3.0))
                ocr_score = min(0.85, coverage * length_damp)

        # 2. Filename / parent folder score
        path_score = 0.0
        path_obj = Path(path_str) if path_str else None
        stem_token_list = _tokenize(path_obj.stem, drop_stopwords=False) if path_obj else []
        stem_tokens = set(stem_token_list)
        parent_name = path_obj.parent.name if path_obj else ""
        # Don't boost parent folder name if user already filtered to that exact folder
        if folder_filter and Path(folder_filter).name.lower() == parent_name.lower():
            parent_tokens: set[str] = set()
        else:
            parent_tokens = set(_tokenize(parent_name, drop_stopwords=False))

        stem_lower = path_obj.stem.lower() if path_obj else ""
        stem_norm_phrase = " ".join(stem_token_list)
        if pos_phrase and stem_lower and (phrase_lower in stem_lower or (query_norm_phrase and query_norm_phrase in stem_norm_phrase)):
            path_score = 1.0
        elif pos_tokens:
            stem_hits = sum(1 for tok in pos_tokens if tok in stem_tokens)
            parent_hits = sum(1 for tok in pos_tokens if tok in parent_tokens and tok not in stem_tokens)
            weighted_hits = stem_hits + 0.4 * parent_hits
            if weighted_hits > 0:
                path_score = min(0.9, weighted_hits / len(pos_tokens))

        # 3. Negation penalty
        neg_penalty = 0.0
        if neg_tokens:
            combined_tokens = ocr_tokens | stem_tokens | parent_tokens
            if any(tok in combined_tokens for tok in neg_tokens):
                neg_penalty = 0.25

        return ocr_score, path_score, neg_penalty

    def _inject_lexical_candidates(
        self,
        query_vec: np.ndarray,
        pos_phrase: str,
        pos_tokens: List[str],
        neg_tokens: List[str],
        existing_ids: set[str],
        where_clause: Optional[Dict[str, Any]],
        matching_ids: Optional[List[str]],
        folder_filter: str,
        limit: int = 40,
    ) -> List[Tuple[str, float, Dict[str, Any]]]:
        """Surface strong OCR/filename matches even if outside initial vector candidate set."""
        if not pos_tokens and not pos_phrase:
            return []

        get_kwargs: Dict[str, Any] = {"include": ["metadatas"]}
        if matching_ids is not None:
            if not matching_ids:
                return []
            get_kwargs["ids"] = matching_ids
        elif where_clause is not None:
            get_kwargs["where"] = where_clause

        eligible = self.collection.get(**get_kwargs)
        cand_scores: List[Tuple[float, str, Dict[str, Any]]] = []
        for item_id, meta in zip(eligible.get("ids") or [], eligible.get("metadatas") or []):
            if item_id in existing_ids or not meta:
                continue
            ocr_score, path_score, neg_penalty = self._lexical_scores(
                pos_phrase, pos_tokens, neg_tokens, meta, folder_filter
            )
            lex = 0.18 * ocr_score + 0.14 * path_score - neg_penalty
            if lex > 0.02:
                cand_scores.append((lex, item_id, meta))

        if not cand_scores:
            return []

        cand_scores.sort(key=lambda item: item[0], reverse=True)
        top_lexical = cand_scores[:limit]
        fetch_ids = [item_id for _, item_id, _ in top_lexical]
        fetched = self.collection.get(ids=fetch_ids, include=["embeddings", "metadatas"])

        injected: List[Tuple[str, float, Dict[str, Any]]] = []
        fetched_embeddings = fetched.get("embeddings")
        for idx, (item_id, meta) in enumerate(
            zip(fetched.get("ids") or [], fetched.get("metadatas") or [])
        ):
            raw_sim = 0.0
            if fetched_embeddings is not None and idx < len(fetched_embeddings):
                emb = np.asarray(fetched_embeddings[idx], dtype=np.float32)
                if emb.shape == query_vec.shape:
                    raw_sim = float(np.dot(query_vec, _l2_normalize(emb)))
            injected.append((item_id, raw_sim, meta))
        return injected

    def _format_results(
        self,
        results: Dict[str, Any],
        pos_phrase: str = "",
        pos_tokens: Optional[List[str]] = None,
        neg_tokens: Optional[List[str]] = None,
        folder_filter: str = "",
        extra_candidates: Optional[List[Tuple[str, float, Dict[str, Any]]]] = None,
        query_aspect: Optional[float] = None,
        top_k: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        candidates: List[Tuple[str, float, Dict[str, Any]]] = []
        ids = results.get("ids") or []
        if ids and ids[0]:
            for i in range(len(ids[0])):
                # ChromaDB cosine distance is (1 - cosine_similarity).
                raw_sim = 1.0 - float(results["distances"][0][i])
                meta = results["metadatas"][0][i]
                candidates.append((ids[0][i], raw_sim, meta))

        if extra_candidates:
            seen = {cid for cid, _, _ in candidates}
            for cid, raw_sim, meta in extra_candidates:
                if cid not in seen:
                    candidates.append((cid, raw_sim, meta))
                    seen.add(cid)

        pos_tokens = pos_tokens or []
        neg_tokens = neg_tokens or []
        output: List[Dict[str, Any]] = []

        for _, raw_sim, meta in candidates:
            visual_sim = max(0.0, raw_sim)
            ocr_text = meta.get("ocr_text", "") or ""
            reasons = ["Visual"]

            if pos_phrase or pos_tokens or neg_tokens:
                ocr_score, path_score, neg_penalty = self._lexical_scores(
                    pos_phrase, pos_tokens, neg_tokens, meta, folder_filter
                )
                if ocr_score > 0.0:
                    reasons.append("OCR")
                if path_score > 0.0:
                    reasons.append("Filename")
                score = visual_sim + 0.18 * ocr_score + 0.14 * path_score - neg_penalty
            else:
                aspect_bonus = 0.0
                stored_ratio = meta.get("aspect_ratio")
                if query_aspect and isinstance(stored_ratio, (int, float)) and stored_ratio > 0:
                    diff = abs(math.log(max(query_aspect, 1e-3) / max(float(stored_ratio), 1e-3)))
                    aspect_bonus = max(0.0, 0.04 * (1.0 - min(1.0, diff / 0.7)))
                score = visual_sim + aspect_bonus

            output.append(
                {
                    "path": meta["path"],
                    "score": float(max(0.0, min(1.0, score))),
                    "ocr_text": ocr_text,
                    "year": meta.get("year", ""),
                    "match_reasons": reasons,
                }
            )

        output.sort(key=lambda x: x["score"], reverse=True)
        if top_k is not None:
            return output[:top_k]
        return output

    def search(
        self, query: str, top_k: int = 5, year_filter: str = "", folder_filter: str = ""
    ) -> List[Dict[str, Any]]:
        """Search indexed images using prompt-ensembled CLIP + hybrid OCR/filename reranking."""
        clean_query = query.strip()
        if not clean_query or self.collection.count() == 0:
            return []

        query_vec, pos_phrase, pos_tokens, neg_tokens = self._encode_text_query(clean_query)
        candidate_k = max(top_k * 5, 80)
        results, where_clause, matching_ids = self._query_collection(
            query_vec, candidate_k, year_filter, folder_filter
        )

        existing_ids = set(results["ids"][0]) if results.get("ids") and results["ids"][0] else set()
        extra = self._inject_lexical_candidates(
            query_vec=query_vec,
            pos_phrase=pos_phrase,
            pos_tokens=pos_tokens,
            neg_tokens=neg_tokens,
            existing_ids=existing_ids,
            where_clause=where_clause,
            matching_ids=matching_ids,
            folder_filter=folder_filter,
        )

        return self._format_results(
            results,
            pos_phrase=pos_phrase,
            pos_tokens=pos_tokens,
            neg_tokens=neg_tokens,
            folder_filter=folder_filter,
            extra_candidates=extra,
            top_k=top_k,
        )

    def search_by_image(
        self,
        image: Image.Image,
        top_k: int = 5,
        year_filter: str = "",
        folder_filter: str = "",
    ) -> List[Dict[str, Any]]:
        """Search for visually similar images using multi-view + flip TTA embeddings."""
        if self.collection.count() == 0:
            return []

        w, h = image.size
        query_aspect = w / max(1, h)
        query_vec = self._encode_images_multiview([image], include_flip=True)[0]
        candidate_k = max(top_k * 4, 60)
        results, _, _ = self._query_collection(query_vec, candidate_k, year_filter, folder_filter)
        return self._format_results(results, query_aspect=query_aspect, top_k=top_k)
