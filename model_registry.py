"""Embedding model abstraction, versioned collection naming, and compatibility checks."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
import re
from typing import Any, Dict, List, Optional

import numpy as np
from PIL import Image

LEGACY_COLLECTION_NAME = "images_collection"


class IncompatibleModelError(ValueError):
    """Raised when attempting to mix or compare embeddings from incompatible models."""


@dataclass(frozen=True)
class EmbeddingModelSpec:
    model_id: str
    backend: str
    revision: str
    preprocessing_version: str
    dimension: int
    experimental: bool = False
    multimodal_visual: bool = True
    notes: str = ""
    resource_hints: str = ""

    @property
    def collection_name(self) -> str:
        slug = re.sub(r"[^a-z0-9]+", "_", self.model_id.lower()).strip("_")
        # Chroma collection names must be 3..512 chars and alphanumeric/_/-/.
        name = f"img_{slug}_p{self.preprocessing_version}_d{self.dimension}"
        return name[:120].strip("_")

    def to_metadata(self) -> Dict[str, Any]:
        return {
            "hnsw:space": "cosine",
            "model_id": self.model_id,
            "model_backend": self.backend,
            "model_revision": self.revision,
            "preprocessing_version": self.preprocessing_version,
            "embedding_dim": int(self.dimension),
        }

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["collection_name"] = self.collection_name
        return data


KNOWN_MODELS: Dict[str, EmbeddingModelSpec] = {
    "clip-ViT-B-32": EmbeddingModelSpec(
        model_id="clip-ViT-B-32",
        backend="sentence_transformers_clip",
        revision="st-clip-vit-b-32-v1",
        preprocessing_version="2",
        dimension=512,
        experimental=False,
        multimodal_visual=True,
        notes="Default fast baseline model; already cached locally.",
        resource_hints="CPU ~1.0 GB RAM; GPU ~0.8 GB VRAM; fast (~15-30 img/s on CPU batches).",
    ),
    "google/siglip2-so400m-patch14-384": EmbeddingModelSpec(
        model_id="google/siglip2-so400m-patch14-384",
        backend="transformers_siglip2",
        revision="main",
        preprocessing_version="2",
        dimension=1152,
        experimental=True,
        multimodal_visual=True,
        notes="Experimental higher-resolution vision-language encoder. Stored in a separate 1152-dim collection.",
        resource_hints="Recommended GPU (4-6 GB VRAM fp16) or 8+ GB RAM on CPU (slow on CPU).",
    ),
    "google/embeddinggemma-2": EmbeddingModelSpec(
        model_id="google/embeddinggemma-2",
        backend="embeddinggemma_eval",
        revision="eval",
        preprocessing_version="1",
        dimension=768,
        experimental=True,
        multimodal_visual=False,
        notes="Evaluation-only text/caption embedding model. Kept separate from visual CLIP/SigLIP collections.",
        resource_hints="Evaluate separately for OCR/caption retrieval; requires network download if not cached.",
    ),
}


def get_model_spec(model_id: str) -> EmbeddingModelSpec:
    if model_id in KNOWN_MODELS:
        return KNOWN_MODELS[model_id]
    # Generic SentenceTransformers fallback spec (dimension confirmed after load)
    return EmbeddingModelSpec(
        model_id=model_id,
        backend="sentence_transformers_clip",
        revision="custom",
        preprocessing_version="2",
        dimension=0,
        experimental=True,
        multimodal_visual=True,
        notes="Custom SentenceTransformers model.",
        resource_hints="Depends on model size.",
    )


def list_supported_models() -> List[Dict[str, Any]]:
    return [spec.to_dict() for spec in KNOWN_MODELS.values()]


def _l2_normalize_matrix(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[np.newaxis, :]
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    return arr / norms


class EmbeddingBackend(ABC):
    """Abstract interface for text/image embedding backends."""

    def __init__(self, spec: EmbeddingModelSpec):
        self.spec = spec

    @property
    def dimension(self) -> int:
        return self.spec.dimension

    @abstractmethod
    def encode_texts(self, texts: List[str]) -> np.ndarray:
        raise NotImplementedError

    @abstractmethod
    def encode_images(self, images: List[Image.Image]) -> np.ndarray:
        raise NotImplementedError


class SentenceTransformerCLIPBackend(EmbeddingBackend):
    """SentenceTransformers CLIP backend (offline-first local cache loading)."""

    def __init__(self, spec: EmbeddingModelSpec):
        from sentence_transformers import SentenceTransformer

        try:
            self.model = SentenceTransformer(spec.model_id, local_files_only=True)
        except Exception:
            self.model = SentenceTransformer(spec.model_id)

        if spec.dimension == 0:
            probe = self.model.encode(["dimension probe"], normalize_embeddings=True)
            dim = int(np.asarray(probe).shape[-1])
            spec = EmbeddingModelSpec(
                model_id=spec.model_id,
                backend=spec.backend,
                revision=spec.revision,
                preprocessing_version=spec.preprocessing_version,
                dimension=dim,
                experimental=spec.experimental,
                multimodal_visual=spec.multimodal_visual,
                notes=spec.notes,
                resource_hints=spec.resource_hints,
            )
        super().__init__(spec)

    def _encode(self, items: List[Any]) -> np.ndarray:
        try:
            vecs = self.model.encode(items, normalize_embeddings=True)
        except TypeError:
            vecs = self.model.encode(items)
        return _l2_normalize_matrix(vecs)

    def encode_texts(self, texts: List[str]) -> np.ndarray:
        return self._encode(texts)

    def encode_images(self, images: List[Image.Image]) -> np.ndarray:
        return self._encode(images)


class SigLIP2Backend(EmbeddingBackend):
    """Experimental Transformers backend for SigLIP 2 SO400M (lazy-loaded)."""

    def __init__(self, spec: EmbeddingModelSpec):
        import torch
        from transformers import AutoModel, AutoProcessor

        self._torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        try:
            self.processor = AutoProcessor.from_pretrained(spec.model_id, local_files_only=True)
            self.model = AutoModel.from_pretrained(
                spec.model_id, torch_dtype=dtype, local_files_only=True
            ).to(self.device)
        except Exception as exc:
            try:
                self.processor = AutoProcessor.from_pretrained(spec.model_id)
                self.model = AutoModel.from_pretrained(spec.model_id, torch_dtype=dtype).to(self.device)
            except Exception as inner:
                raise RuntimeError(
                    f"SigLIP 2 model '{spec.model_id}' is not cached locally and could not be downloaded. "
                    f"Use IMAGE_SEARCH_MODEL=clip-ViT-B-32 or download it while online. Detail: {inner}"
                ) from exc
        self.model.eval()
        super().__init__(spec)

    def encode_texts(self, texts: List[str]) -> np.ndarray:
        inputs = self.processor(text=texts, padding="max_length", truncation=True, return_tensors="pt").to(
            self.device
        )
        with self._torch.no_grad():
            features = self.model.get_text_features(**inputs)
        return _l2_normalize_matrix(features.detach().cpu().float().numpy())

    def encode_images(self, images: List[Image.Image]) -> np.ndarray:
        inputs = self.processor(images=images, return_tensors="pt").to(self.device)
        with self._torch.no_grad():
            features = self.model.get_image_features(**inputs)
        return _l2_normalize_matrix(features.detach().cpu().float().numpy())


def create_backend(model_id: str) -> EmbeddingBackend:
    """Instantiate the configured embedding backend safely."""
    spec = get_model_spec(model_id)
    if spec.backend == "sentence_transformers_clip":
        return SentenceTransformerCLIPBackend(spec)
    if spec.backend == "transformers_siglip2":
        return SigLIP2Backend(spec)
    if spec.backend == "embeddinggemma_eval":
        raise IncompatibleModelError(
            f"'{model_id}' is marked evaluation-only for text/caption retrieval and cannot be used "
            "as a drop-in visual image embedding backend. Evaluate it separately."
        )
    raise ValueError(f"Unsupported embedding backend: {spec.backend}")


def validate_collection_compatibility(
    collection_metadata: Optional[Dict[str, Any]], expected: EmbeddingModelSpec
) -> None:
    """Ensure a Chroma collection's stored model metadata matches the active model spec."""
    if not collection_metadata:
        return
    stored_model = collection_metadata.get("model_id")
    stored_dim = collection_metadata.get("embedding_dim")
    stored_preproc = collection_metadata.get("preprocessing_version")

    if stored_model and stored_model != expected.model_id:
        raise IncompatibleModelError(
            f"Collection model mismatch: collection uses '{stored_model}', active model is '{expected.model_id}'."
        )
    if stored_dim and expected.dimension and int(stored_dim) != int(expected.dimension):
        raise IncompatibleModelError(
            f"Collection dimension mismatch: collection uses {stored_dim}, active model produces {expected.dimension}."
        )
    if stored_preproc and str(stored_preproc) != str(expected.preprocessing_version):
        raise IncompatibleModelError(
            f"Collection preprocessing version mismatch: collection uses v{stored_preproc}, "
            f"active pipeline uses v{expected.preprocessing_version}."
        )
