"""Optimized indexing pipeline: memory-aware batching, bounded prefetch queue, OCR pool, cancellation."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import os
import queue
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from PIL import ExifTags, Image, ImageOps

try:
    import psutil
except ImportError:  # pragma: no cover - optional fallback for minimal deployments
    psutil = None


def choose_batch_size(view_count: int = 2, has_cuda: bool = False, override: Optional[int] = None) -> int:
    """Select an embedding batch size based on available RAM/VRAM and view count."""
    if override is not None and override > 0:
        return int(override)
    views = max(1, int(view_count))
    if has_cuda:
        return max(4, min(64, 64 // views))
    if psutil is not None:
        try:
            avail_gb = psutil.virtual_memory().available / (1024 ** 3)
        except Exception:
            avail_gb = 4.0
    else:
        avail_gb = 4.0
    if avail_gb >= 8.0:
        target_views = 64
    elif avail_gb >= 4.0:
        target_views = 32
    else:
        target_views = 16
    return max(2, target_views // views)


def extract_exif_year(img: Image.Image) -> str:
    """Extract capture year from EXIF metadata, prioritizing DateTimeOriginal."""
    try:
        exif = img.getexif()
        if not exif:
            return ""
        tag_map = {ExifTags.TAGS.get(tag_id, tag_id): value for tag_id, value in exif.items()}
        for key in ("DateTimeOriginal", "DateTimeDigitized", "DateTime"):
            value = tag_map.get(key)
            if isinstance(value, str) and len(value) >= 4 and value[:4].isdigit():
                return value[:4]
    except Exception:
        pass
    return ""


@dataclass
class PreparedItem:
    canonical_path: str
    media_id: str
    file_size: int
    mtime_ns: int
    content_hash: str
    width: int
    height: int
    aspect_ratio: float
    year: str
    views: List[Tuple[str, float, Image.Image]]
    ocr_text: str = ""
    ocr_status: str = "skipped"


@dataclass
class PipelineProgress:
    phase: str = "idle"
    total: int = 0
    processed: int = 0
    skipped: int = 0
    failed: int = 0
    deleted: int = 0
    cancelled: bool = False
    started_at: float = 0.0
    finished_at: float = 0.0
    errors: List[str] = field(default_factory=list)

    @property
    def throughput_img_per_s(self) -> float:
        end = self.finished_at if self.finished_at > 0 else time.perf_counter()
        elapsed = max(1e-6, end - self.started_at) if self.started_at > 0 else 1.0
        return round(self.processed / elapsed, 2)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "phase": self.phase,
            "total": self.total,
            "processed": self.processed,
            "skipped": self.skipped,
            "failed": self.failed,
            "deleted": self.deleted,
            "cancelled": self.cancelled,
            "throughput_img_per_s": self.throughput_img_per_s,
            "error_count": len(self.errors),
        }


_SENTINEL = object()


def run_prefetched_pipeline(
    paths: Sequence[str],
    *,
    batch_size: int,
    queue_size: int,
    decode_workers: int,
    ocr_workers: int,
    skip_ocr: bool,
    prepare_fn: Callable[[str], PreparedItem],
    ocr_fn: Callable[[str, str], Tuple[str, str]],
    embed_and_store_fn: Callable[[List[PreparedItem]], None],
    cancel_event: threading.Event,
    progress: PipelineProgress,
) -> PipelineProgress:
    """
    Overlap CPU image decoding/preprocessing and OCR with embedding generation using a
    bounded prefetch queue. Corrupt files are logged and skipped without aborting batches.
    """
    if not paths:
        return progress

    decode_workers = max(1, min(decode_workers, os.cpu_count() or 2, 4))
    ocr_workers = max(1, min(ocr_workers, os.cpu_count() or 2, 4))
    bounded_q: queue.Queue[Any] = queue.Queue(maxsize=max(1, queue_size))
    progress_lock = threading.Lock()

    def _safe_prepare(path: str) -> Optional[PreparedItem]:
        if cancel_event.is_set():
            return None
        try:
            return prepare_fn(path)
        except Exception as exc:
            msg = f"{path}: {exc}"
            with progress_lock:
                progress.failed += 1
                progress.errors.append(msg)
            print(f"Error loading {path}: {exc}")
            return None

    def _producer() -> None:
        try:
            with ThreadPoolExecutor(max_workers=decode_workers) as decode_pool:
                batch: List[PreparedItem] = []
                for start in range(0, len(paths), batch_size):
                    if cancel_event.is_set():
                        break
                    chunk = paths[start : start + batch_size]
                    prepared_chunk = list(decode_pool.map(_safe_prepare, chunk))
                    for item in prepared_chunk:
                        if item is not None:
                            batch.append(item)
                    if batch:
                        while not cancel_event.is_set():
                            try:
                                bounded_q.put(batch, timeout=0.1)
                                break
                            except queue.Full:
                                continue
                        batch = []
        finally:
            while True:
                try:
                    bounded_q.put(_SENTINEL, timeout=0.1)
                    break
                except queue.Full:
                    if cancel_event.is_set():
                        try:
                            bounded_q.get_nowait()
                        except queue.Empty:
                            pass

    progress.phase = "indexing"
    prod_thread = threading.Thread(target=_producer, daemon=True)
    prod_thread.start()

    ocr_pool = ThreadPoolExecutor(max_workers=ocr_workers) if not skip_ocr else None
    try:
        while True:
            if cancel_event.is_set():
                progress.cancelled = True
                break
            try:
                batch_obj = bounded_q.get(timeout=0.1)
            except queue.Empty:
                continue
            if batch_obj is _SENTINEL:
                break

            batch_items: List[PreparedItem] = batch_obj
            if not batch_items:
                continue

            # Dispatch OCR asynchronously on its own worker pool while embeddings run
            ocr_futures = {}
            if ocr_pool is not None:
                for item in batch_items:
                    ocr_futures[item.media_id] = ocr_pool.submit(
                        ocr_fn, item.canonical_path, item.content_hash
                    )

            def _collect_ocr() -> None:
                if not ocr_futures:
                    return
                for item in batch_items:
                    fut = ocr_futures.get(item.media_id)
                    if fut is None:
                        continue
                    try:
                        text, status = fut.result()
                        item.ocr_text = text
                        item.ocr_status = status
                    except Exception as exc:
                        item.ocr_text = ""
                        item.ocr_status = "failed"
                        progress.errors.append(f"OCR {item.canonical_path}: {exc}")

            embed_and_store_fn(batch_items, _collect_ocr)
            progress.processed += len(batch_items)
    finally:
        if ocr_pool is not None:
            ocr_pool.shutdown(wait=False, cancel_futures=cancel_event.is_set())
        prod_thread.join(timeout=5.0)

    return progress
