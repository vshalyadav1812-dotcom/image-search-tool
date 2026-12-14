from sentence_transformers import SentenceTransformer
from PIL import Image, ExifTags, ImageOps
import os
import chromadb
from typing import List, Dict, Any, Tuple
from ocr_service import OCRService
from pillow_heif import register_heif_opener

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


class ImageSearchEngine:
    def __init__(self, model_name: str = "clip-ViT-B-32", db_path: str = "./chroma_db"):
        self.model = SentenceTransformer(model_name)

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

    def index_directory(self, directory_path: str, skip_ocr: bool = False) -> Tuple[int, int]:
        """
        Scan a directory for images, generate CLIP embeddings, extract EXIF/OCR,
        and upsert into ChromaDB. Returns (processed_count, failed_count).
        """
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

            valid_images = []
            valid_paths = []
            valid_metadatas = []

            for img_path in batch_paths:
                try:
                    with Image.open(img_path) as raw_img:
                        year = self._extract_exif_year(raw_img)
                        img = ImageOps.exif_transpose(raw_img).convert("RGB")
                        img.load()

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
                        }
                    )
                    self.indexing_count += 1
                except Exception as e:
                    self.indexing_failed += 1
                    print(f"Error loading {img_path}: {e}")

            if valid_images:
                embeddings = self.model.encode(valid_images)
                self.collection.upsert(
                    ids=valid_paths,
                    embeddings=embeddings.tolist(),
                    metadatas=valid_metadatas,
                )

        processed = self.indexing_count
        failed = self.indexing_failed
        print(f"Indexing complete. Processed {processed} files ({failed} failed).")
        return processed, failed

    def _query_collection(
        self, query_embedding, top_k: int, year_filter: str
    ) -> Dict[str, Any]:
        """Run a ChromaDB vector query safely with n_results clamped to available items."""
        total = self.collection.count()
        if total == 0:
            return {"ids": [[]], "distances": [[]], "metadatas": [[]]}

        clean_year = year_filter.strip() if year_filter else ""
        where_clause = {"year": clean_year} if clean_year else None

        n_results = min(max(1, top_k), total)
        if where_clause:
            # Clamp to matching records so HNSW doesn't error when filtered subset < top_k
            matched = self.collection.get(where=where_clause, include=[])
            matched_count = len(matched.get("ids", []))
            if matched_count == 0:
                return {"ids": [[]], "distances": [[]], "metadatas": [[]]}
            n_results = min(n_results, matched_count)

        return self.collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=n_results,
            where=where_clause,
        )

    def _format_results(
        self, results: Dict[str, Any], boost_query: str = ""
    ) -> List[Dict[str, Any]]:
        output = []
        ids = results.get("ids") or []
        if not ids or not ids[0]:
            return output

        query_lower = boost_query.strip().lower()
        for i in range(len(ids[0])):
            # ChromaDB cosine distance is (1 - cosine_similarity).
            score = 1.0 - results["distances"][0][i]
            meta = results["metadatas"][0][i]
            ocr_text = meta.get("ocr_text", "")

            if query_lower and query_lower in ocr_text.lower():
                score += 0.05

            output.append(
                {
                    "path": meta["path"],
                    "score": float(score),
                    "ocr_text": ocr_text,
                    "year": meta.get("year", ""),
                }
            )

        output.sort(key=lambda x: x["score"], reverse=True)
        return output

    def search(self, query: str, top_k: int = 5, year_filter: str = "") -> List[Dict[str, Any]]:
        """Search indexed images using semantic text similarity and OCR boost."""
        clean_query = query.strip()
        if not clean_query or self.collection.count() == 0:
            return []

        query_embedding = self.model.encode(clean_query)
        results = self._query_collection(query_embedding, top_k, year_filter)
        return self._format_results(results, boost_query=clean_query)

    def search_by_image(
        self, image: Image.Image, top_k: int = 5, year_filter: str = ""
    ) -> List[Dict[str, Any]]:
        """Search for visually similar images using a query image."""
        if self.collection.count() == 0:
            return []

        query_embedding = self.model.encode(image)
        results = self._query_collection(query_embedding, top_k, year_filter)
        return self._format_results(results)
